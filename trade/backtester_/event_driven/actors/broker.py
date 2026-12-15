"""OrderEvent → FillEvent at close, with Account commission/slippage costs.

Named ``FillBroker`` so imports stay distinct from simulator ``Broker``.

Core Classes:
    FillBroker: Stock-path close-fill broker; subclasses ``BrokerBase``.
"""

from __future__ import annotations

from typing import Iterator, List, Optional, Type, Union

from trade.backtester_.event_driven.enums import (
    CloseReason,
    ErrorPolicy,
    FillDirection,
    PositionEffect,
)
from trade.backtester_.event_driven.actors.base import BrokerBase, RunContext
from trade.backtester_.event_driven.cash import SharedCash
from trade.backtester_.event_driven.data import BacktestMarketData
from trade.backtester_.event_driven.events import Event, FillEvent, OrderEvent
from trade.backtester_.event_driven.market_data import MarketData
from trade.backtester_.event_driven.portfolio import Portfolio, PortfolioView
from trade.backtester_.event_driven.ids import StrategyKey
from trade.helpers.Logging import setup_logger

logger = setup_logger(__name__)


class FillBroker(BrokerBase):
    """Fill opens at today's market close and closes at the last mark."""

    def __init__(
        self,
        portfolio: Union[Portfolio, PortfolioView],
        bars: MarketData,
        market_data: BacktestMarketData,
        cash: SharedCash,
        *,
        error_policy: ErrorPolicy = ErrorPolicy.STOP,
    ) -> None:
        """Wire portfolio, strategy bars, market data, and cash.

        Args:
            portfolio: Portfolio or view (close quantity and last mark).
            bars: Strategy bar view for bar indices only.
            market_data: Run-owned closes for open fill prices.
            cash: Shared cash door (commission / slippage / skips).
            error_policy: On a missing market close, ``STOP`` raises and
                ``LOG_AND_CONTINUE`` records a skip.
        """
        self._portfolio = portfolio
        self._bars = bars
        self._market_data = market_data
        self._cash = cash
        self._error_policy = error_policy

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
            price = self._market_data.close(order.ticker, ctx.today)
            fill_i = self._bars.bar_index(key, ctx.today)
            if price is None:
                ## Exact-date miss: never invent a price. Policy chooses raise vs skip.
                message = (
                    f"Missing market close for {order.ticker!r} on {ctx.today.date()} "
                    f"(strategy {key!r})"
                )
                if self._error_policy is ErrorPolicy.STOP:
                    raise KeyError(message)
                self._cash.account.record_skip(
                    ctx.today,
                    key,
                    requested_notional=float(order.notional),
                    filled_notional=0.0,
                    reason="missing market close",
                )
                logger.info(
                    "FillBroker skip open missing market close key=%s ticker=%s date=%s",
                    key,
                    order.ticker,
                    ctx.today.date(),
                )
                return
            if fill_i is None or price <= 0 or order.notional <= 0:
                return
            quantity = float(order.notional) / float(price)
            commission, slippage = self._cash.transaction_costs(float(order.notional))
            yield FillEvent(
                event_id=ctx.alloc_id(),
                parent_event_id=order.event_id,
                datetime=ctx.today,
                strategy_key=str(key),
                ticker=order.ticker,
                direction=FillDirection.BUY,
                quantity=quantity,
                price=float(price),
                commission=float(commission),
                slippage=float(slippage),
                signal_id=order.signal_id,
                multiplier=order.multiplier,
                bar_index=int(fill_i),
                trade_id=order.trade_id,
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
            direction=FillDirection.SELL,
            quantity=float(pos.units),
            price=price,
            commission=float(commission),
            slippage=float(slippage),
            signal_id=order.signal_id,
            multiplier=order.multiplier,
            bar_index=int(pos.last_index),
            trade_id=order.trade_id,
            close_reason=order.close_reason or CloseReason.SIGNAL,
        )
