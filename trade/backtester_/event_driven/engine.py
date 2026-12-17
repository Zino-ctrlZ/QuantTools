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
    6. Each day: CORPORATE (no-op default) → REVALUE → SIGNALS (drain) → END_OF_DAY.
    7. Finalize: close leftovers, replace last row, build result.
"""

from __future__ import annotations

from types import MappingProxyType
from typing import Callable, Dict, Iterator, List, Mapping, NamedTuple, Optional, Sequence, Tuple, Type

import pandas as pd

from trade.backtester_._multi_asset_strategy import MultiAssetStrategy
from trade.backtester_._strategy import StrategyBase
from trade.backtester_.event_driven.adapters import BookSource, as_book
from trade.backtester_.event_driven.actors.base import Actor, RunContext
from trade.backtester_.event_driven.actors.broker import FillBroker
from trade.backtester_.event_driven.actors.corporate import CorporateEventActor
from trade.backtester_.event_driven.actors.guards import WipeoutGuard
from trade.backtester_.event_driven.actors.portfolio_manager import PortfolioManager
from trade.backtester_.event_driven.actors.risk_manager import OrderPicker, RiskManager
from trade.backtester_.event_driven.actors.signal_source import BookSignalSource, StrategySync
from trade.backtester_.event_driven.cash import SharedCash, build_shared_cash
from trade.backtester_.event_driven.config import EngineConfig
from trade.backtester_.event_driven.corporate import CorporateEventSource, NoCorporateEvents
from trade.backtester_.event_driven.data import BacktestMarketData, EquityMarketDataSource
from trade.backtester_.event_driven.delay import SignalDelayBag
from trade.backtester_.event_driven.enums import CloseReason, ErrorPolicy, Product, Stage
from trade.backtester_.event_driven.events import Event, StopEvent
from trade.backtester_.event_driven.ids import StrategyKey
from trade.backtester_.event_driven.journal import Journal
from trade.backtester_.event_driven.market_data import MarketData, load_strategy_bars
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

_STAGES: Tuple[Stage, ...] = (
    Stage.CORPORATE,
    Stage.REVALUE,
    Stage.SIGNALS,
    Stage.SAFETY,
    Stage.END_OF_DAY,
)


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
        *,
        market_data_source: Optional[EquityMarketDataSource] = None,
        market_data_factory: Optional[Callable[[Mapping[StrategyKey, StrategyBase]], EquityMarketDataSource]] = None,
        corporate_event_source: Optional[CorporateEventSource] = None,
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
            pipeline: Optional ready actors; None uses the default stock crew.
            market_data_source: Optional concrete equity data source for the run.
            market_data_factory: Optional factory called after strategies are
                built (harness tests use this to copy strategy closes). When
                both source and factory are None, ``BacktestMarketData`` builds
                default ``EquityTimeseriesSource`` and
                ``OptionTimeseriesSource``. Injected equity still gets the
                default option source unless the caller replaces it on BMD.
            corporate_event_source: Optional corporate source. None →
                ``NoCorporateEvents`` (empty; comprehensive handlers deferred).
        """
        if market_data_source is not None and market_data_factory is not None:
            raise ValueError("Pass only one of market_data_source or market_data_factory")
        self._book: SystematicMultiAsset = as_book(source)
        ## List / single StrategyBase keep live instances (params, tplusn, scripts).
        ## Books and MultiAsset rebuild via ``build`` so each run is fresh.
        self._fixed_children: Optional[Dict[str, StrategyBase]] = _fixed_children_from(source)
        self.config = config
        self.pipeline_spec = pipeline
        self._market_data_source = market_data_source
        self._market_data_factory = market_data_factory
        self._corporate_event_source: CorporateEventSource = (
            corporate_event_source if corporate_event_source is not None else NoCorporateEvents()
        )

    def run(self) -> EventDrivenResult:
        """Walk the calendar through stages and return an EventDrivenResult.

        Returns:
            Simulator-compatible ``EventDrivenResult`` for the run.
        """
        strategies = self._build_strategies()
        keys = list(strategies)
        start = self._resolve_start(strategies)
        bars = load_strategy_bars(strategies, start_date=start)
        market_data = self._build_market_data(strategies, bars, start)
        ## Series/source stay mutable until begin_run; unlock again when the walk ends.
        market_data.begin_run()
        try:
            cash, portfolio, view, journal, sync, delays = self._build_portfolio_stack(keys, strategies)
            pipeline = self._freeze_pipeline(
                self._compose_actors(self._book, strategies, bars, market_data, portfolio, view, cash, sync, delays)
            )

            scheduler = EventScheduler(validate_events=self.config.validate_events)
            ctx = RunContext(today=bars.calendar[0], scheduler=scheduler)
            logger.info(
                "EventDrivenBacktest.run start days=%s capital=%s trade_size=%s children=%s price_series=%s",
                len(bars.calendar),
                self.config.initial_cash,
                self.config.trade_size,
                len(strategies),
                self.config.equity_price_series.value,
            )

            stopped = self._run_calendar(bars, ctx, pipeline, journal, view)
            self._finalize_open_positions(stopped, bars, ctx, portfolio, sync, journal, view)

            for strategy in strategies.values():
                strategy.reset_strategy_state()

            skipped = list(journal.skipped) + list(cash.account.skipped)
            base_result = ResultBuilder(
                strategies,
                journal.daily,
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
        finally:
            market_data.end_run()

    def _build_strategies(self) -> Dict[StrategyKey, StrategyBase]:
        """Resolve live strategy children for this run."""
        if self._fixed_children is not None:
            children = self._fixed_children
        else:
            ## Fresh children every book run so rules and position state never stack.
            children = self._book.build()
        return {StrategyKey(key): child for key, child in children.items()}

    def _resolve_start(self, strategies: Mapping[StrategyKey, StrategyBase]) -> Optional[pd.Timestamp]:
        """Pick the first trade date from config or the earliest strategy start."""
        if self.config.start_date is not None:
            return pd.Timestamp(to_datetime(self.config.start_date))
        ## Match Simulator: earliest strategy start_trading_date when set.
        starts = [s.start_date for s in strategies.values() if s.start_date is not None]
        return min(starts) if starts else None

    def _build_market_data(
        self,
        strategies: Mapping[StrategyKey, StrategyBase],
        bars: MarketData,
        start: Optional[pd.Timestamp],
    ) -> BacktestMarketData:
        """Build run-owned market data (default equity source, or an injected one)."""
        end_str = bars.calendar[-1].strftime("%Y-%m-%d") if len(bars.calendar) else None
        start_str = (
            start.strftime("%Y-%m-%d")
            if start is not None
            else (bars.calendar[0].strftime("%Y-%m-%d") if len(bars.calendar) else None)
        )
        ## Window + option_use_price always flow to BMD so the default
        ## OptionTimeseriesSource can load packages even when equity is injected.
        if self._market_data_factory is not None:
            equity_source = self._market_data_factory(strategies)
            return BacktestMarketData(
                equity_source,
                price_series=self.config.equity_price_series,
                start=start_str,
                end=end_str,
                option_use_price=self.config.option_use_price,
            )
        if self._market_data_source is not None:
            return BacktestMarketData(
                self._market_data_source,
                price_series=self.config.equity_price_series,
                start=start_str,
                end=end_str,
                option_use_price=self.config.option_use_price,
            )
        ## BMD builds EquityTimeseriesSource + OptionTimeseriesSource when omitted.
        return BacktestMarketData(
            price_series=self.config.equity_price_series,
            start=start_str,
            end=end_str,
            option_use_price=self.config.option_use_price,
        )

    def _build_portfolio_stack(
        self,
        keys: List[StrategyKey],
        strategies: Mapping[StrategyKey, StrategyBase],
    ) -> Tuple[SharedCash, Portfolio, PortfolioView, Journal, StrategySync, SignalDelayBag]:
        """Create cash, portfolio, journal, strategy sync, and delay bag."""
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
        daily = ViewDayRecorder(keys, track_exposure=True)
        journal = Journal(daily)
        sync = StrategySync(strategies)
        delays = SignalDelayBag()
        return cash, portfolio, view, journal, sync, delays

    def _run_calendar(
        self,
        bars: MarketData,
        ctx: RunContext,
        pipeline: ActorPipeline,
        journal: Journal,
        view: PortfolioView,
    ) -> bool:
        """Seed the day recorder, walk each session, and return whether a stop fired."""
        ## Flat seed before any fills so day-1 opens do not rewrite starting equity.
        seed_ts = pd.Timestamp(bars.calendar[0] - pd.tseries.offsets.BDay(1))
        journal.record_day(seed_ts, view)
        stopped = False
        for ts in bars.calendar:
            ctx.today = ts
            for stage in _STAGES:
                if self._run_stage(stage, ctx, pipeline, journal):
                    stopped = True
            journal.record_day(ts, view)
            if stopped:
                logger.info("EventDrivenBacktest.run stopped early date=%s", ts.date())
                break
        return stopped

    def _finalize_open_positions(
        self,
        stopped: bool,
        bars: MarketData,
        ctx: RunContext,
        portfolio: Portfolio,
        sync: StrategySync,
        journal: Journal,
        view: PortfolioView,
    ) -> None:
        """Close leftovers at the last session when the loop was not stopped early."""
        if stopped:
            return
        last = bars.calendar[-1]
        ctx.today = last
        open_keys = list(portfolio.positions)
        if not open_keys:
            return
        index_by_key = {k: portfolio.positions[k].last_index for k in open_keys}
        portfolio.close_all_prices(last, reason=CloseReason.FINALIZE)
        for key in open_keys:
            sync.close_action(key, index=index_by_key[key])
        journal.replace_last_day(last, view)

    def _default_order_picker(self, bars: MarketData) -> OrderPicker:
        """Build the default ``OrderPicker`` from ``EngineConfig`` + calendar.

        ``product=STOCK`` keeps a stock-only picker. ``product=OPTIONS`` turns
        on scoring over the strategy calendar and passes ``config.scoring``.

        Args:
            bars: Loaded strategy bars (calendar bounds for scoring).

        Returns:
            Configured product-aware picker for the default ``RiskManager``.

        Raises:
            ValueError: Options product with an empty strategy calendar.
        """
        if self.config.product is Product.OPTIONS:
            if len(bars.calendar) == 0:
                raise ValueError("product=OPTIONS requires a non-empty strategy calendar")
            picker = OrderPicker(
                start_date=bars.calendar[0],
                end_date=bars.calendar[-1],
                scoring=self.config.scoring,
            )
            logger.info(
                "default OrderPicker options_mode=scoring start=%s end=%s strategy=%s",
                bars.calendar[0],
                bars.calendar[-1],
                self.config.scoring.strategy,
            )
            return picker
        return OrderPicker()

    def _compose_actors(
        self,
        book: SystematicMultiAsset,
        strategies: Dict[StrategyKey, StrategyBase],
        bars: MarketData,
        market_data: BacktestMarketData,
        portfolio: Portfolio,
        view: PortfolioView,
        cash: SharedCash,
        sync: StrategySync,
        delays: SignalDelayBag,
    ) -> Tuple[Actor, ...]:
        """Merge ``PipelineSpec`` overrides with stock defaults.

        Only ``PortfolioManager`` receives the writable ``Portfolio``; every
        other actor receives the read-only ``PortfolioView``. Signals still use
        ``bars``; fills and marks use ``market_data``. Default ``RiskManager``
        takes ``product`` / ``scoring`` / ``fallback_to_stock`` from
        ``EngineConfig``.
        """
        spec = self.pipeline_spec
        if spec is not None and spec.actors is not None:
            logger.info(
                "pipeline compose path=actors n=%s types=%s",
                len(spec.actors),
                tuple(type(a).__name__ for a in spec.actors),
            )
            return spec.actors

        ## Corporate (no-op default) → revalue → signals → plan → fill → safety.
        corporate: Actor = CorporateEventActor(self._corporate_event_source)
        manager: Actor = (
            spec.portfolio_manager
            if spec is not None and spec.portfolio_manager is not None
            else PortfolioManager(
                portfolio,
                bars,
                market_data,
                sync,
                missing_mark_policy=self.config.missing_mark_policy,
            )
        )
        routing = (
            BookRouting(book, strategies, bars, view, cash) if self._fixed_children is None else DirectRouting(bars)
        )
        signal_source: Actor = (
            spec.signal_source
            if spec is not None and spec.signal_source is not None
            else BookSignalSource(
                book,
                strategies,
                bars,
                view,
                sync,
                delays,
                routing=routing,
            )
        )
        risk: Actor = (
            spec.risk_manager
            if spec is not None and spec.risk_manager is not None
            else RiskManager(
                cash,
                view,
                bars,
                market_data,
                product=self.config.product,
                picker=self._default_order_picker(bars),
                option_commission_per_leg=self.config.option_commission_per_leg,
                error_policy=self.config.error_policy,
                fallback_to_stock=self.config.fallback_to_stock,
            )
        )
        broker: Actor = (
            spec.broker
            if spec is not None and spec.broker is not None
            else FillBroker(
                view,
                bars,
                market_data,
                cash,
                error_policy=self.config.error_policy,
                option_commission_per_leg=self.config.option_commission_per_leg,
            )
        )
        guard: Actor = WipeoutGuard(view, wipeout_floor=self.config.wipeout_floor)
        extras = spec.extras if spec is not None else ()
        actors = (corporate, manager, signal_source, risk, broker, guard) + tuple(extras)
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
        raise RuntimeError(f"{actor_name} failed on {ts.date()} ({stage_or_event}, chain={chain}): {exc}") from exc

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
