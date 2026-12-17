"""Only writer of the portfolio: fills, marks, and end-of-day checks.

Core Classes:
    PortfolioManager: Stock-path steward; subclasses ``PortfolioManagerBase``.
"""

from __future__ import annotations

from typing import Dict, List, Type

from trade.backtester_.event_driven.actors.base import PortfolioManagerBase, RunContext
from trade.backtester_.event_driven.actors.signal_source import StrategySync
from trade.backtester_.event_driven.data import BacktestMarketData
from trade.backtester_.event_driven.enums import (
    CloseReason,
    FillDirection,
    MissingMarkPolicy,
    Stage,
)
from trade.backtester_.event_driven.events import Event, FillEvent, StopEvent
from trade.backtester_.event_driven.market_data import MarketData
from trade.backtester_.event_driven.portfolio import Portfolio
from trade.backtester_.event_driven.ids import StrategyKey
from trade.helpers.Logging import setup_logger

logger = setup_logger(__name__)


class PortfolioManager(PortfolioManagerBase):
    """Apply fills, sync strategy state, mark positions, check books."""

    def __init__(
        self,
        portfolio: Portfolio,
        bars: MarketData,
        market_data: BacktestMarketData,
        sync: StrategySync,
        *,
        missing_mark_policy: MissingMarkPolicy = MissingMarkPolicy.CARRY_FORWARD,
    ) -> None:
        """Wire the writable portfolio and helpers.

        Args:
            portfolio: Only portfolio this manager mutates.
            bars: Strategy bar view for bar indices on marks.
            market_data: Run-owned closes for mark prices by TradeID.
            sync: Strategy open/close sync (from the signal source).
            missing_mark_policy: Carry last price forward with warning, or raise.
        """
        self._portfolio = portfolio
        self._bars = bars
        self._market_data = market_data
        self._sync = sync
        self._missing_mark_policy = missing_mark_policy

    def listens_to(self) -> List[Type[Event]]:
        """Handle fill events and wipeout stop events."""
        return [FillEvent, StopEvent]

    def on_stage(self, stage: Stage, ctx: RunContext) -> None:
        """REVALUE marks; END_OF_DAY checks books. Never emits events."""
        if stage is Stage.REVALUE:
            marks: Dict[StrategyKey, tuple[float, int]] = {}
            for key in list(self._portfolio.positions):
                pos = self._portfolio.positions[key]
                ## Section 3: look up by TradeID (ticker stays on the lot for display).
                price = self._market_data.close(pos.trade_id, ctx.today)
                index = self._bars.bar_index(key, ctx.today)
                if price is None or index is None:
                    if self._missing_mark_policy is MissingMarkPolicy.RAISE:
                        raise KeyError(
                            f"Missing mark for held key {key!r} on {ctx.today.date()}"
                        )
                    logger.warning(
                        "PortfolioManager missing mark; carrying forward key=%s date=%s",
                        key,
                        ctx.today.date(),
                    )
                    continue
                marks[key] = (float(price), int(index))
            if marks:
                self._portfolio.mark(ctx.today, marks)
            return
        if stage is Stage.END_OF_DAY:
            self._portfolio.check_books()
            return
        return

    def on_event(self, event: Event, ctx: RunContext) -> None:
        """Apply a fill or flatten the book on a wipeout ``StopEvent``. Never emits."""
        if isinstance(event, StopEvent):
            open_keys = list(self._portfolio.positions)
            if open_keys:
                index_by_key = {k: self._portfolio.positions[k].last_index for k in open_keys}
                self._portfolio.close_all_prices(ctx.today, reason=CloseReason.WIPEOUT)
                for key in open_keys:
                    self._sync.close_action(key, index=index_by_key[key])
            return
        if not isinstance(event, FillEvent):
            return
        key = StrategyKey(event.strategy_key)
        if event.direction is FillDirection.BUY:
            ## Strategy state first so entry_info sees the open; then books + trade row.
            entry_info = self._sync.open_action(
                key,
                index=event.bar_index,
                side=1,
                signal_id=event.signal_id,
                entry_price=event.price,
            )
            self._portfolio.apply_fill(event, entry_info=entry_info)
        else:
            ## Book the close, then clear strategy state (matches ExecutionEngine).
            self._portfolio.apply_fill(event)
            self._sync.close_action(key, index=event.bar_index)
        return
