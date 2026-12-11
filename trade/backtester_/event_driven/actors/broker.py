"""OrderEvent → FillEvent at close, with Account commission/slippage costs.

Named ``FillBroker`` so imports stay distinct from simulator ``Broker``.

Core Classes:
    FillBroker: Stock-path close-fill broker; subclasses ``BrokerBase``.
"""

from __future__ import annotations

from typing import Iterator, List, Optional, Type

from trade.backtester_.event_driven.enums import CloseReason, Direction, PositionEffect
from trade.backtester_.event_driven.actors.base import BrokerBase, RunContext
from trade.backtester_.event_driven.cash import SharedCash
from trade.backtester_.event_driven.events import Event, FillEvent, OrderEvent
from trade.backtester_.event_driven.market_data import MarketData
from trade.backtester_.event_driven.portfolio import Portfolio
from trade.backtester_.event_driven.ids import StrategyKey
from trade.helpers.Logging import setup_logger

logger = setup_logger(__name__)


class FillBroker(BrokerBase):
    """Fill opens at today's close and closes at the last mark."""

    def __init__(self, portfolio: Portfolio, market: MarketData, cash: SharedCash) -> None:
        """Wire portfolio, market data, and cash for cost quotes.

        Args:
            portfolio: Live portfolio (for close quantity and last mark).
            market: Read-only bars for open fill prices.
            cash: Shared cash door (commission / slippage percents).
        """
        self._portfolio = portfolio
        self._market = market
        self._cash = cash

    def listens_to(self) -> List[Type[Event]]:
        """Handle order events."""
        return [OrderEvent]

    def on_event(self, event: Event, ctx: RunContext) -> Optional[Iterator[Event]]:
        """Emit a FillEvent for a sized order."""
        if not isinstance(event, OrderEvent):
            return None
        return self._fill(event, ctx)

    def _fill(self, order: OrderEvent, ctx: RunContext) -> Iterator[Event]:
        """Yield one FillEvent when the order can execute."""
        key = StrategyKey(order.strategy_key)
        if order.pos_effect is PositionEffect.OPEN:
            price = self._market.close(key, ctx.today)
            fill_i = self._market.bar_index(key, ctx.today)
            if price is None or fill_i is None or price <= 0 or order.notional <= 0:
                return
            quantity = float(order.notional) / float(price)
            commission, slippage = self._cash.transaction_costs(float(order.notional))
            yield FillEvent(
                event_id=ctx.alloc_id(),
                parent_event_id=order.event_id,
                datetime=ctx.today,
                strategy_key=str(key),
                ticker=order.ticker,
                direction=Direction.BUY,
                quantity=quantity,
                price=float(price),
                commission=float(commission),
                slippage=float(slippage),
                signal_id=order.signal_id,
                multiplier=order.multiplier,
                bar_index=int(fill_i),
            )
            return

        pos = self._portfolio.positions.get(key)
        if pos is None:
            return
        ## Sells fill at the last mark (already revalued earlier today when possible).
        price = float(pos.last_price)
        notional = float(pos.units) * price
        commission, slippage = self._cash.transaction_costs(notional)
        yield FillEvent(
            event_id=ctx.alloc_id(),
            parent_event_id=order.event_id,
            datetime=ctx.today,
            strategy_key=str(key),
            ticker=order.ticker,
            direction=Direction.SELL,
            quantity=float(pos.units),
            price=price,
            commission=float(commission),
            slippage=float(slippage),
            signal_id=order.signal_id,
            multiplier=order.multiplier,
            bar_index=int(pos.last_index),
            close_reason=order.close_reason or CloseReason.SIGNAL,
        )
