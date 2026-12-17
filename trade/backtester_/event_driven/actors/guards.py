"""Safety-stage circuit breakers for ``EventDrivenBacktest``.

Core Classes:
    WipeoutGuard: Emits ``StopEvent`` when equity falls to ``wipeout_floor`` or
        below; ``PortfolioManager`` handles the forced close so it remains the
        sole writer of ``Portfolio``.
"""

from __future__ import annotations

from typing import Iterator, List, Optional, Type

from trade.backtester_.event_driven.actors.base import Actor, RunContext
from trade.backtester_.event_driven.enums import Stage
from trade.backtester_.event_driven.events import Event, StopEvent
from trade.backtester_.event_driven.portfolio import PortfolioView
from trade.helpers.Logging import setup_logger

logger = setup_logger(__name__)


class WipeoutGuard(Actor):
    """Circuit breaker that emits ``StopEvent`` on wipeout."""

    def __init__(
        self,
        portfolio: PortfolioView,
        *,
        wipeout_floor: float = 0.0,
    ) -> None:
        """Wire read-only portfolio view and equity floor.

        Args:
            portfolio: Read-only portfolio view checked on ``Stage.SAFETY``.
            wipeout_floor: Equity threshold at or below which wipeout triggers.
        """
        self._portfolio = portfolio
        self._wipeout_floor = float(wipeout_floor)

    def listens_to(self) -> List[Type[Event]]:
        """WipeoutGuard reacts to ``Stage.SAFETY`` only."""
        return []

    def on_stage(self, stage: Stage, ctx: RunContext) -> Optional[Iterator[StopEvent]]:
        """Check equity on ``Stage.SAFETY`` and emit ``StopEvent`` on breach."""
        if stage is not Stage.SAFETY:
            return None
        if self._portfolio.equity > self._wipeout_floor:
            return None
        return self._trigger_wipeout(ctx)

    def _trigger_wipeout(self, ctx: RunContext) -> Iterator[StopEvent]:
        """Log the wipeout and yield ``StopEvent`` for ``PortfolioManager`` and the engine."""
        logger.warning(
            "WipeoutGuard triggered equity=%s floor=%s date=%s",
            self._portfolio.equity,
            self._wipeout_floor,
            ctx.today.date(),
        )
        yield StopEvent(
            event_id=ctx.alloc_id(),
            parent_event_id=None,
            datetime=ctx.today,
            reason="wipeout",
        )
