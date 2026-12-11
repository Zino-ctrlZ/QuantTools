"""Pass-through signal routing (closes before opens, no book hooks).

Core Classes:
    DirectRouting: Emits every pending signal with a valid bar today.
"""

from __future__ import annotations

from typing import Iterator, List

from trade.backtester_.event_driven.actors.base import RunContext
from trade.backtester_.event_driven.delay import PendingSignal
from trade.backtester_.event_driven.enums import PositionEffect
from trade.backtester_.event_driven.events import Event, SignalEvent
from trade.backtester_.event_driven.market_data import MarketData
from trade.backtester_.event_driven.routing.base import SignalRouting
from trade.helpers.Logging import setup_logger

logger = setup_logger(__name__)


class DirectRouting(SignalRouting):
    """Emit closes first, then opens, with no portfolio-book gating."""

    def __init__(self, market: MarketData) -> None:
        """Store market data used to resolve today's bar index.

        Args:
            market: Read-only bars for all strategies.
        """
        self._market = market

    def route_batch(
        self,
        items: List[PendingSignal],
        ctx: RunContext,
    ) -> Iterator[Event]:
        """Yield ``SignalEvent``s for closes first, then opens.

        Args:
            items: Pending signals due today.
            ctx: Live run context.

        Yields:
            ``SignalEvent`` for each item that has a bar on ``ctx.today``.
        """
        closes = [item for item in items if item.pos_effect is PositionEffect.CLOSE]
        opens = [item for item in items if item.pos_effect is PositionEffect.OPEN]
        for item in closes + opens:
            fill_i = self._market.bar_index(item.key, ctx.today)
            if fill_i is None:
                logger.info("DirectRouting drop no bar key=%s date=%s", item.key, ctx.today.date())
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
