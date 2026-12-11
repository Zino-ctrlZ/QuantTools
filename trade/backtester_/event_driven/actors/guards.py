"""Safety-stage circuit breakers for ``EventDrivenBacktest``.

Core Classes:
    WipeoutGuard: Closes all open positions and emits ``StopEvent`` when equity
        falls to ``wipeout_floor`` or below.
"""

from __future__ import annotations

from typing import Iterator, List, Optional, Type

from trade.backtester_.event_driven.actors.base import Actor, RunContext
from trade.backtester_.event_driven.actors.signal_source import StrategySync
from trade.backtester_.event_driven.enums import CloseReason, Stage
from trade.backtester_.event_driven.events import Event, StopEvent
from trade.backtester_.event_driven.portfolio import Portfolio
from trade.helpers.Logging import setup_logger

logger = setup_logger(__name__)


class WipeoutGuard(Actor):
    """Circuit breaker that flattens the book and stops the run on wipeout."""

    def __init__(
        self,
        portfolio: Portfolio,
        sync: StrategySync,
        *,
        wipeout_floor: float = 0.0,
    ) -> None:
        """Wire portfolio, strategy sync, and equity floor.

        Args:
            portfolio: Writable portfolio to check and flatten on wipeout.
            sync: Strategy sync so ``close_action`` runs on each forced close.
            wipeout_floor: Equity threshold at or below which wipeout triggers.
        """
        self._portfolio = portfolio
        self._sync = sync
        self._wipeout_floor = float(wipeout_floor)

    def listens_to(self) -> List[Type[Event]]:
        """WipeoutGuard reacts to ``Stage.SAFETY`` only."""
        return []

    def on_stage(self, stage: Stage, ctx: RunContext) -> Optional[Iterator[Event]]:
        """Check equity on ``Stage.SAFETY`` and emit ``StopEvent`` on breach."""
        if stage is not Stage.SAFETY:
            return None
        if self._portfolio.equity > self._wipeout_floor:
            return None
        return self._trigger_wipeout(ctx)

    def _trigger_wipeout(self, ctx: RunContext) -> Iterator[Event]:
        """Close all open positions at today's mark and yield ``StopEvent``."""
        logger.warning(
            "WipeoutGuard triggered equity=%s floor=%s date=%s",
            self._portfolio.equity,
            self._wipeout_floor,
            ctx.today.date(),
        )
        open_keys = list(self._portfolio.positions)
        if open_keys:
            index_by_key = {k: self._portfolio.positions[k].last_index for k in open_keys}
            self._portfolio.close_all_prices(ctx.today, reason=CloseReason.WIPEOUT)
            for key in open_keys:
                self._sync.close_action(key, index=index_by_key[key])
        yield StopEvent(
            event_id=ctx.alloc_id(),
            parent_event_id=None,
            datetime=ctx.today,
            reason="wipeout",
        )
