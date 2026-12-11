"""Event-driven walking skeleton: day stages and one-at-a-time event drain.

``EventDrivenBacktest`` wires cash, portfolio, actors, and the scheduler, then
returns a plain ``SimulationResult`` via the simulator ``ResultBuilder``.
Optional ``PipelineSpec`` supplies already-built role instances (callables are
resolved when the spec is constructed).

Comment density: orchestration

Core Classes:
    EventDrivenBacktest: Builds pieces, runs stages, returns SimulationResult.
    ActorPipeline: Frozen stage order plus event-type listener map.

Processing Flow:
    1. Normalize input through ``as_book`` and ``build`` children.
    2. Load strategy bars and build the calendar (same trim as Simulator).
    3. Seed one flat business day before the first trade date.
    4. Build the actor crew (``PipelineSpec`` overrides or stock defaults).
    5. Create ``SignalDelayBag`` once; stock ``BookSignalSource`` schedules tplusn there.
    6. Each day: REVALUE → SIGNALS (drain) → END_OF_DAY snapshot.
    7. Finalize: close leftovers, replace last row, build result.
"""

from __future__ import annotations

from types import MappingProxyType
from typing import Dict, Iterator, List, Mapping, NamedTuple, Optional, Sequence, Tuple, Type

import pandas as pd

from trade.backtester_._multi_asset_strategy import MultiAssetStrategy
from trade.backtester_._strategy import StrategyBase
from trade.backtester_.event_driven.adapters import BookSource, as_book
from trade.backtester_.event_driven.actors.base import Actor, RunContext
from trade.backtester_.event_driven.actors.broker import FillBroker
from trade.backtester_.event_driven.actors.guards import WipeoutGuard
from trade.backtester_.event_driven.actors.order_planner import OrderPlanner
from trade.backtester_.event_driven.actors.portfolio_manager import PortfolioManager
from trade.backtester_.event_driven.actors.signal_source import BookSignalSource, StrategySync
from trade.backtester_.event_driven.cash import SharedCash, build_shared_cash
from trade.backtester_.event_driven.config import EngineConfig
from trade.backtester_.event_driven.delay import SignalDelayBag
from trade.backtester_.event_driven.enums import CloseReason, ErrorPolicy, Stage
from trade.backtester_.event_driven.events import Event, StopEvent
from trade.backtester_.event_driven.ids import StrategyKey
from trade.backtester_.event_driven.journal import Journal
from trade.backtester_.event_driven.market_data import MarketData, StrategyBarsLoader
from trade.backtester_.event_driven.pipeline import PipelineSpec
from trade.backtester_.event_driven.portfolio import Portfolio, PortfolioView, TradeLedger
from trade.backtester_.event_driven.recorder import ViewDayRecorder
from trade.backtester_.event_driven.result import EventDrivenResult
from trade.backtester_.event_driven.routing import BookRouting, DirectRouting
from trade.backtester_.event_driven.scheduler import EventScheduler
from trade.backtester_.simulator.result_builder import ResultBuilder
from trade.backtester_.systematic import SystematicMultiAsset
from trade.helpers.Logging import setup_logger
from trade.helpers.helper import to_datetime

logger = setup_logger(__name__)

_STAGES: Tuple[Stage, ...] = (Stage.REVALUE, Stage.SIGNALS, Stage.SAFETY, Stage.END_OF_DAY)


def _fixed_children_from(source: BookSource) -> Optional[Dict[str, StrategyBase]]:
    """Return live children for list/single inputs; None means ``book.build()``.

    Args:
        source: Same object passed to ``EventDrivenBacktest``.

    Returns:
        Keyed live strategies, or None when the book should rebuild children.
    """
    if isinstance(source, (SystematicMultiAsset, MultiAssetStrategy)):
        return None
    if isinstance(source, StrategyBase):
        return {f"{type(source).__name__}:{source.ticker}": source}
    if isinstance(source, Sequence) and not isinstance(source, (str, bytes)):
        out: Dict[str, StrategyBase] = {}
        for strategy in source:
            key = f"{type(strategy).__name__}:{strategy.ticker}"
            if key in out:
                raise ValueError(f"duplicate strategy key {key!r} in EventDrivenBacktest source")
            out[key] = strategy
        return out
    return None


class ActorPipeline(NamedTuple):
    """Fixed worker order for one run.

    ``actors`` is the stage walk order (revalue before signals). ``listeners``
    maps each event type to the workers that handle it, in the same fixed
    order. Both are immutable so a caller cannot reshuffle the pipeline after
    it is built (swap workers via ``PipelineSpec`` before ``run``).
    """

    actors: Tuple[Actor, ...]
    listeners: Mapping[Type[Event], Tuple[Actor, ...]]


class EventDrivenBacktest:
    """Day-staged event engine driven by a ``SystematicMultiAsset`` book."""

    def __init__(
        self,
        source: BookSource,
        config: EngineConfig,
        pipeline: Optional[PipelineSpec] = None,
    ) -> None:
        """Store book (or convertible source), config, and optional actor overrides.

        Heavy wiring happens in ``run``. Lists and single strategies are adapted
        through ``as_book`` so ``BookSignalSource`` always asks a book. Pass
        ``pipeline`` with initialized role instances (or zero-arg callables
        resolved in ``PipelineSpec`` ``__post_init__``). Omitted slots keep the
        stock defaults.

        Args:
            source: ``SystematicMultiAsset``, ``MultiAssetStrategy``, one
                ``StrategyBase``, or a sequence of strategies.
            config: Capital and run settings.
            pipeline: Optional ready actors; None uses the default four workers.
        """
        self._book: SystematicMultiAsset = as_book(source)
        ## List / single StrategyBase keep live instances (params, tplusn, scripts).
        ## Books and MultiAsset rebuild via ``build`` so each run is fresh.
        self._fixed_children: Optional[Dict[str, StrategyBase]] = _fixed_children_from(source)
        self.config = config
        self.pipeline_spec = pipeline

    def run(self) -> EventDrivenResult:
        """Walk the calendar through stages and return an EventDrivenResult.

        Returns:
            Simulator-compatible ``EventDrivenResult`` for the run.
        """
        if self._fixed_children is not None:
            children = self._fixed_children
        else:
            ## Fresh children every book run so rules and position state never stack.
            children = self._book.build()
        strategies: Dict[StrategyKey, StrategyBase] = {
            StrategyKey(key): child for key, child in children.items()
        }
        keys = list(strategies)
        start: Optional[pd.Timestamp] = None
        if self.config.start_date is not None:
            start = pd.Timestamp(to_datetime(self.config.start_date))
        else:
            ## Match Simulator: earliest strategy start_trading_date when set.
            starts = [s.start_date for s in strategies.values() if s.start_date is not None]
            start = min(starts) if starts else None

        market = StrategyBarsLoader.load(strategies, start_date=start)
        cash = build_shared_cash(
            initial_cash=self.config.initial_cash,
            trade_size=self.config.trade_size,
            percent_of_capital=self.config.percent_of_capital,
            min_cash=self.config.min_cash,
            buying_power_policy=self.config.buying_power_policy,
            commission_pct=self.config.commission_pct,
            slippage_pct=self.config.slippage_pct,
        )
        ledger = TradeLedger()
        portfolio = Portfolio(cash, ledger, initial_capital=self.config.initial_cash, strategy_keys=keys)
        view = PortfolioView(portfolio)
        scheduler = EventScheduler(validate_events=self.config.validate_events)
        daily = ViewDayRecorder(keys, track_exposure=True)
        journal = Journal(daily)
        sync = StrategySync(strategies)
        ## Engine owns the tplusn bag (Simulator OrderManager equivalent).
        delays = SignalDelayBag()
        pipeline = self._freeze_pipeline(
            self._compose_actors(self._book, strategies, market, portfolio, view, cash, sync, delays)
        )

        ctx = RunContext(today=market.calendar[0], scheduler=scheduler)
        logger.info(
            "EventDrivenBacktest.run start days=%s capital=%s trade_size=%s children=%s",
            len(market.calendar),
            self.config.initial_cash,
            self.config.trade_size,
            len(strategies),
        )

        ## Flat seed before any fills so day-1 opens do not rewrite starting equity.
        seed_ts = pd.Timestamp(market.calendar[0] - pd.tseries.offsets.BDay(1))
        journal.record_day(seed_ts, view)

        stopped = False
        for ts in market.calendar:
            ctx.today = ts
            for stage in _STAGES:
                if self._run_stage(stage, ctx, pipeline, journal):
                    stopped = True
            journal.record_day(ts, view)
            if stopped:
                logger.info("EventDrivenBacktest.run stopped early date=%s", ts.date())
                break

        ## Only finalize when the loop ran to the end (not after a wipeout stop).
        if not stopped:
            last = market.calendar[-1]
            ctx.today = last
            open_keys = list(portfolio.positions)
            if open_keys:
                index_by_key = {k: portfolio.positions[k].last_index for k in open_keys}
                portfolio.close_all_prices(last, reason=CloseReason.FINALIZE)
                for key in open_keys:
                    sync.close_action(key, index=index_by_key[key])
                journal.replace_last_day(last, view)

        for strategy in strategies.values():
            strategy.reset_strategy_state()

        skipped = list(journal.skipped) + list(cash.account.skipped)
        base_result = ResultBuilder(
            strategies,
            daily,
            portfolio.trades,
            skipped,
            stats_level="full",
            track_exposure=True,
        ).build()
        result = EventDrivenResult.from_simulation_result(
            base_result,
            errors=tuple(journal.errors),
        )
        logger.info(
            "EventDrivenBacktest.run done trades=%s equity_end=%s",
            result.num_trades,
            float(result.eq.iloc[-1]) if len(result.eq) else None,
        )
        return result

    def _compose_actors(
        self,
        book: SystematicMultiAsset,
        strategies: Dict[StrategyKey, StrategyBase],
        market: MarketData,
        portfolio: Portfolio,
        view: PortfolioView,
        cash: SharedCash,
        sync: StrategySync,
        delays: SignalDelayBag,
    ) -> Tuple[Actor, ...]:
        """Merge ``PipelineSpec`` overrides with stock defaults.

        Only ``PortfolioManager`` receives the writable ``Portfolio``; every
        other actor receives the read-only ``PortfolioView``.
        """
        spec = self.pipeline_spec
        if spec is not None and spec.actors is not None:
            logger.info(
                "pipeline compose path=actors n=%s types=%s",
                len(spec.actors),
                tuple(type(a).__name__ for a in spec.actors),
            )
            return spec.actors

        ## Fixed Stage-1 order: revalue steward → signals → plan → fill → safety guard.
        manager: Actor = (
            spec.portfolio_manager
            if spec is not None and spec.portfolio_manager is not None
            else PortfolioManager(
                portfolio,
                market,
                sync,
                missing_mark_policy=self.config.missing_mark_policy,
            )
        )
        routing = (
            BookRouting(book, strategies, market, view, cash)
            if self._fixed_children is None
            else DirectRouting(market)
        )
        signal_source: Actor = (
            spec.signal_source
            if spec is not None and spec.signal_source is not None
            else BookSignalSource(
                book,
                strategies,
                market,
                view,
                sync,
                delays,
                routing=routing,
            )
        )
        planner: Actor = (
            spec.order_planner
            if spec is not None and spec.order_planner is not None
            else OrderPlanner(cash, view, market)
        )
        broker: Actor = (
            spec.broker
            if spec is not None and spec.broker is not None
            else FillBroker(view, market, cash)
        )
        guard: Actor = WipeoutGuard(view, wipeout_floor=self.config.wipeout_floor)
        extras = spec.extras if spec is not None else ()
        actors = (manager, signal_source, planner, broker, guard) + tuple(extras)
        logger.info(
            "pipeline compose path=slots n=%s types=%s",
            len(actors),
            tuple(type(a).__name__ for a in actors),
        )
        return actors

    @staticmethod
    def _freeze_pipeline(actors: Tuple[Actor, ...]) -> ActorPipeline:
        """Freeze an ordered actor tuple into stage walk plus listener map.

        Listener order follows the actor tuple so stage ask order and event
        handler order stay aligned for the same crew.

        Args:
            actors: Resolved workers for this run.

        Returns:
            Immutable actors tuple and event-type listener map.
        """
        raw: Dict[Type[Event], List[Actor]] = {}
        for actor in actors:
            for event_type in actor.listens_to():
                raw.setdefault(event_type, []).append(actor)
        listeners = MappingProxyType({event_type: tuple(group) for event_type, group in raw.items()})
        return ActorPipeline(actors=actors, listeners=listeners)

    def _handle_actor_error(
        self,
        exc: Exception,
        *,
        actor: Actor,
        ts: pd.Timestamp,
        stage_or_event: str,
        event_id: Optional[int],
        journal: Journal,
    ) -> None:
        """Apply ``EngineConfig.error_policy`` when an actor raises."""
        chain = journal.format_chain(event_id)
        actor_name = type(actor).__name__
        if self.config.error_policy is ErrorPolicy.LOG_AND_CONTINUE:
            logger.error(
                "Actor error ignored (LOG_AND_CONTINUE) actor=%s date=%s context=%s chain=%s error=%s",
                actor_name,
                ts.date(),
                stage_or_event,
                chain,
                exc,
            )
            journal.record_error(
                ts=ts,
                actor=actor_name,
                stage_or_event=stage_or_event,
                chain=chain,
                error=exc,
            )
            return
        raise RuntimeError(
            f"{actor_name} failed on {ts.date()} ({stage_or_event}, chain={chain}): {exc}"
        ) from exc

    def _run_stage(
        self,
        stage: Stage,
        ctx: RunContext,
        pipeline: ActorPipeline,
        journal: Journal,
    ) -> bool:
        """Run one stage with lazy producers and one-at-a-time drain.

        An actor may yield several events lazily. Consequences of the first are
        fully drained before the next yield is requested.

        Returns:
            True if a ``StopEvent`` was emitted during this stage.
        """
        stopped = False

        ## Start walking through ordered actors
        for actor in pipeline.actors:
            try:
                produced = actor.on_stage(stage, ctx)
            except Exception as exc:
                self._handle_actor_error(
                    exc,
                    actor=actor,
                    ts=ctx.today,
                    stage_or_event=f"stage:{stage.value}",
                    event_id=None,
                    journal=journal,
                )
                continue

            ## If the actor doesn't produce any events for this stage, skip it.
            if produced is None:
                continue

            ## Iterate over the produced events.
            iterator: Iterator[Event] = iter(produced)
            while True:
                ## Drain everything due before asking for the next produced event.
                if self._drain_due(ctx, pipeline, journal):
                    stopped = True
                try:
                    event = next(iterator)
                except StopIteration:
                    break
                except Exception as exc:
                    self._handle_actor_error(
                        exc,
                        actor=actor,
                        ts=ctx.today,
                        stage_or_event=f"stage:{stage.value}",
                        event_id=None,
                        journal=journal,
                    )
                    break
                if isinstance(event, StopEvent):
                    stopped = True
                journal.log_event(event)
                ctx.scheduler.push(event)
            if self._drain_due(ctx, pipeline, journal):
                stopped = True
        return stopped

    def _drain_due(
        self,
        ctx: RunContext,
        pipeline: ActorPipeline,
        journal: Journal,
    ) -> bool:
        """Pop and handle every event due today, pushing follow-ons onto the heap."""
        stopped = False
        while ctx.scheduler.has_due(ctx.today):
            event = ctx.scheduler.pop_due(ctx.today)
            if event is None:
                break
            if isinstance(event, StopEvent):
                stopped = True
            for actor in pipeline.listeners.get(type(event), ()):
                try:
                    follow = actor.on_event(event, ctx)
                    children = list(follow) if follow is not None else []
                except Exception as exc:
                    self._handle_actor_error(
                        exc,
                        actor=actor,
                        ts=ctx.today,
                        stage_or_event=f"event:{type(event).__name__}",
                        event_id=event.event_id,
                        journal=journal,
                    )
                    continue
                for child in children:
                    if isinstance(child, StopEvent):
                        stopped = True
                    journal.log_event(child)
                    ctx.scheduler.push(child)
        return stopped
