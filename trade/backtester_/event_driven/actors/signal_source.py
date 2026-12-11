"""Book decisions → SignalEvent; ``tplusn`` delay lives on ``SignalDelayBag``.

``BookSignalSource`` asks ``SystematicMultiAsset.generate_signals_on_date`` for
same-day opens/closes, then either emits immediately or schedules on the
engine-owned delay bag. It does not call ``should_open`` / ``should_close``
itself and does not keep a private pending list.

Comment density: orchestration

Core Classes:
    StrategySync: Calls strategy open_action / close_action after fills.
    BookSignalSource: Emits signals; schedules delayed ones on ``SignalDelayBag``.

Processing Flow:
    1. On SIGNALS, release delayed signals due today (closes before opens).
    2. Ask the book for today's decisions; emit when tplusn=0, else schedule.
    3. Open beats close per key; emit closes before opens within each pass.
"""

from __future__ import annotations

from typing import Dict, Iterator, List, Mapping, Optional, Type

import pandas as pd

from trade.backtester_._strategy import StrategyBase, TradeDecision
from trade.backtester_.event_driven.actors.base import RunContext, SignalSourceBase
from trade.backtester_.event_driven.delay import PendingSignal, SignalDelayBag
from trade.backtester_.event_driven.enums import PositionEffect, Stage
from trade.backtester_.event_driven.events import Event, SignalEvent
from trade.backtester_.event_driven.ids import SignalID, StrategyKey
from trade.backtester_.event_driven.market_data import MarketData
from trade.backtester_.event_driven.portfolio import Portfolio
from trade.backtester_.systematic import SystematicMultiAsset
from trade.helpers.Logging import setup_logger

logger = setup_logger(__name__)


def _package_signal_id(raw) -> object:
    """Map a strategy SignalID (or N/A) into this package's SignalID / str."""
    if raw is None or raw == "N/A":
        return raw
    return SignalID(str(raw))


class StrategySync:
    """Keeps strategy position state in sync with fills."""

    def __init__(self, strategies: Mapping[StrategyKey, StrategyBase]) -> None:
        """Store strategy handles.

        Args:
            strategies: Keyed strategy instances for this run.
        """
        self._strategies = dict(strategies)

    def open_action(
        self,
        key: StrategyKey,
        *,
        index: int,
        side: int,
        signal_id,
        entry_price: float,
    ) -> Dict:
        """Call ``open_action`` and return entry extras.

        Args:
            key: Strategy key.
            index: Fill bar index.
            side: Position side.
            signal_id: Opening signal id.
            entry_price: Fill price.

        Returns:
            ``additional_on_entry_info`` dict.
        """
        strategy = self._strategies[StrategyKey(key)]
        strategy.open_action(index=index, side=side, signal_id=signal_id, entry_price=entry_price)
        return dict(strategy.additional_on_entry_info(index=index))

    def close_action(self, key: StrategyKey, *, index: int) -> Dict:
        """Call ``close_action`` and return exit extras.

        Args:
            key: Strategy key.
            index: Close bar index.

        Returns:
            ``additional_on_exit_info`` dict.
        """
        strategy = self._strategies[StrategyKey(key)]
        strategy.close_action(index=index)
        return dict(strategy.additional_on_exit_info(index=index))


class BookSignalSource(SignalSourceBase):
    """Ask the book what to do today; park delayed fills on ``SignalDelayBag``."""

    def __init__(
        self,
        book: SystematicMultiAsset,
        strategies: Mapping[StrategyKey, StrategyBase],
        market: MarketData,
        portfolio: Portfolio,
        sync: StrategySync,
        delays: SignalDelayBag,
    ) -> None:
        """Wire the book, live children, market data, sync helper, and delay bag.

        Args:
            book: Signal authority (``generate_signals_on_date``).
            strategies: Keyed children for this run (ticker / ``tplusn`` / sync).
            market: Read-only bars.
            portfolio: Live portfolio (to know what is open).
            sync: Strategy sync helper (owned here; shared with the manager).
            delays: Engine-owned ``tplusn`` queue (created once per run).
        """
        self._book = book
        self._strategies = dict(strategies)
        self._market = market
        self._portfolio = portfolio
        self.sync = sync
        self._delays = delays

    def listens_to(self) -> List[Type[Event]]:
        """Signal source reacts to stages only."""
        return []

    def reset(self) -> None:
        """Clear delayed signals for a fresh run."""
        self._delays.reset()

    def on_stage(self, stage: Stage, ctx: RunContext) -> Optional[Iterator[Event]]:
        """On SIGNALS: release due delayed first, then today's new decisions."""
        if stage is not Stage.SIGNALS:
            return None
        return self._signals_stage(ctx)

    def _signals_stage(self, ctx: RunContext) -> Iterator[Event]:
        """Two-pass generator: due delayed, then new (closes before opens each pass)."""
        ## Pass 1: delayed signals whose fill date is today.
        yield from self._emit_batch(self._delays.due(ctx.today), ctx)
        ## Pass 2: new decisions from the book for today's bars.
        yield from self._emit_batch(self._collect_new(ctx), ctx)

    def _collect_new(self, ctx: RunContext) -> List[PendingSignal]:
        """Ask the book for today's signals; schedule delayed ones and return immediates."""
        signals = self._book.generate_signals_on_date(
            ctx.today,
            self._strategies,
            filter_actionable=True,
        )
        immediate: List[PendingSignal] = []
        ## Walk children in map order so same-day priority matches Simulator / book build.
        for key, strategy in self._strategies.items():
            sk = str(key)
            if sk not in signals.open_signals and sk not in signals.close_signals:
                continue
            i = self._market.bar_index(key, ctx.today)
            if i is None:
                continue
            open_decision = signals.open_signals.get(sk, TradeDecision(ok=False, side=0))
            close_decision = signals.close_signals.get(sk, TradeDecision(ok=False, side=0))
            decision = self._pick(open_decision, close_decision)
            if decision is None:
                continue
            pos_effect = PositionEffect(decision.pos_effect.value)
            tn = int(strategy.tplusn) if strategy.tplusn is not None else 0
            if tn <= 0:
                immediate.append(
                    PendingSignal(
                        due=ctx.today,
                        key=StrategyKey(key),
                        ticker=strategy.ticker,
                        pos_effect=pos_effect,
                        side=int(decision.side),
                        signal_id=_package_signal_id(decision.signal_id),
                        multiplier=float(
                            decision.multiplier if decision.multiplier is not None else 1.0
                        ),
                        signal_bar_index=int(i),
                    )
                )
                continue
            ## Delay counted in this strategy's bars, clamped to its last bar.
            exec_i = min(i + tn, int(strategy._n) - 1)
            exec_ts = pd.Timestamp(strategy._index[exec_i])
            self._delays.schedule(
                PendingSignal(
                    due=exec_ts,
                    key=StrategyKey(key),
                    ticker=strategy.ticker,
                    pos_effect=pos_effect,
                    side=int(decision.side),
                    signal_id=_package_signal_id(decision.signal_id),
                    multiplier=float(
                        decision.multiplier if decision.multiplier is not None else 1.0
                    ),
                    signal_bar_index=int(i),
                ),
                exec_ts,
            )
        return immediate

    def _emit_batch(
        self,
        items: List[PendingSignal],
        ctx: RunContext,
    ) -> Iterator[Event]:
        """Yield SignalEvents for a batch; closes before opens."""
        closes = [item for item in items if item.pos_effect is PositionEffect.CLOSE]
        opens = [item for item in items if item.pos_effect is PositionEffect.OPEN]
        for item in closes + opens:
            fill_i = self._market.bar_index(item.key, ctx.today)
            if fill_i is None:
                logger.info("BookSignalSource drop no bar key=%s date=%s", item.key, ctx.today.date())
                continue
            yield SignalEvent(
                event_id=ctx.alloc_id(),
                parent_event_id=None,
                datetime=ctx.today,
                strategy_key=str(item.key),
                ticker=item.ticker,
                pos_effect=item.pos_effect,
                side=item.side,
                signal_id=item.signal_id,
                multiplier=item.multiplier,
                bar_index=int(fill_i),
            )

    @staticmethod
    def _pick(open_decision: TradeDecision, close_decision: TradeDecision) -> Optional[TradeDecision]:
        """Open wins over close for one strategy on one bar."""
        if open_decision.ok:
            return open_decision
        if close_decision.ok:
            return close_decision
        return None
