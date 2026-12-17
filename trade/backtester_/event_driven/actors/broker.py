"""OrderEvent → FillEvent at close, with Account commission/slippage costs.

Named ``FillBroker`` so imports stay distinct from simulator ``Broker``.
Stock opens size from notional/price with percent costs. Option opens use
whole packages, ``market_data.close(trade_id)``, per-leg commission, and
zero slippage (S8.4).

Core Classes:
    FillBroker: Close-fill broker for stock and options; subclasses ``BrokerBase``.
"""

from __future__ import annotations

import math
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
from trade.backtester_.event_driven.ids import StrategyKey, TradeID
from trade.backtester_.event_driven.market_data import MarketData
from trade.backtester_.event_driven.portfolio import Portfolio, PortfolioView
from trade.helpers.Logging import setup_logger

logger = setup_logger(__name__)

## Default matches the Steps 7–9 checklist ($0.65 per contract per leg).
DEFAULT_OPTION_COMMISSION_PER_LEG: float = 0.65


class FillBroker(BrokerBase):
    """Fill opens at today's market close and closes at mark / session close."""

    def __init__(
        self,
        portfolio: Union[Portfolio, PortfolioView],
        bars: MarketData,
        market_data: BacktestMarketData,
        cash: SharedCash,
        *,
        error_policy: ErrorPolicy = ErrorPolicy.STOP,
        option_commission_per_leg: float = DEFAULT_OPTION_COMMISSION_PER_LEG,
    ) -> None:
        """Wire portfolio, strategy bars, market data, and cash.

        Args:
            portfolio: Portfolio or view (close quantity and last mark).
            bars: Strategy bar view for bar indices only.
            market_data: Run-owned closes for open fill prices.
            cash: Shared cash door (commission / slippage / skips).
            error_policy: On a missing market close, ``STOP`` raises and
                ``LOG_AND_CONTINUE`` records a skip.
            option_commission_per_leg: Flat dollars per contract per option leg
                (options only; stock still uses Account percent costs).
        """
        if option_commission_per_leg < 0:
            raise ValueError("option_commission_per_leg must be >= 0")
        self._portfolio = portfolio
        self._bars = bars
        self._market_data = market_data
        self._cash = cash
        self._error_policy = error_policy
        self._option_commission_per_leg = float(option_commission_per_leg)
        logger.info(
            "FillBroker ready error_policy=%s option_commission_per_leg=%s",
            error_policy.value,
            self._option_commission_per_leg,
        )

    def listens_to(self) -> List[Type[Event]]:
        """Handle order events."""
        return [OrderEvent]

    def on_event(self, event: Event, ctx: RunContext) -> Optional[Iterator[FillEvent]]:
        """Emit a FillEvent for a sized order."""
        if not isinstance(event, OrderEvent):
            return None
        return self._fill(event, ctx)

    def _fill_costs(
        self,
        trade_id: TradeID,
        *,
        notional: float,
        quantity: float,
    ) -> tuple[float, float]:
        """Commission and slippage for one fill.

        Stock uses Account percent-of-notional costs. Options use flat
        per-leg commission and zero slippage (S8.4 / Step 11 for models).

        Args:
            trade_id: Instrument being filled.
            notional: Absolute dollar size (stock path).
            quantity: Absolute packages or shares filled.

        Returns:
            ``(commission, slippage)`` dollars (not yet debited).
        """
        if trade_id.is_equity:
            return self._cash.transaction_costs(float(notional))
        legs = int(trade_id.option_leg_count)
        commission = self._option_commission_per_leg * float(legs) * float(quantity)
        return float(commission), 0.0

    def _open_quantity(self, order: OrderEvent, price: float) -> float:
        """Resolve open units: whole packages for options, fractional for stock.

        Args:
            order: Sized open order (``quantity`` and/or ``notional``).
            price: Session fill price (> 0).

        Returns:
            Positive fill quantity, or 0 when nothing fits.
        """
        if order.trade_id.is_equity:
            if order.notional <= 0 or price <= 0:
                return 0.0
            return float(order.notional) / float(price)
        ## Options: prefer planner whole qty; else floor budget into packages.
        if float(order.quantity) > 0:
            return float(math.floor(float(order.quantity)))
        if order.notional <= 0 or price <= 0:
            return 0.0
        return float(math.floor(float(order.notional) / float(price)))

    def _fill(self, order: OrderEvent, ctx: RunContext) -> Iterator[FillEvent]:
        """Yield one FillEvent when the order can execute."""
        key = StrategyKey(order.strategy_key)
        if order.pos_effect is PositionEffect.OPEN:
            ## Look up by TradeID (ticker stays on the event for display).
            price = self._market_data.close(order.trade_id, ctx.today)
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
            if fill_i is None or price <= 0:
                return
            quantity = self._open_quantity(order, float(price))
            if quantity <= 0:
                logger.info(
                    "FillBroker skip open zero qty key=%s trade_id=%s notional=%s price=%s",
                    key,
                    order.trade_id,
                    order.notional,
                    price,
                )
                return
            fill_notional = float(quantity) * float(price)
            commission, slippage = self._fill_costs(
                order.trade_id,
                notional=fill_notional,
                quantity=quantity,
            )
            logger.info(
                "FillBroker open fill key=%s trade_id=%s qty=%s price=%s "
                "commission=%s slippage=%s",
                key,
                order.trade_id,
                quantity,
                price,
                commission,
                slippage,
            )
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
        ## Stock closes keep last mark. Options prefer today's session close.
        if order.trade_id.is_equity:
            price = float(pos.last_price)
        else:
            session_close = self._market_data.close(order.trade_id, ctx.today)
            price = float(session_close) if session_close is not None else float(pos.last_price)
        if price <= 0:
            return
        quantity = float(pos.units)
        notional = quantity * price
        commission, slippage = self._fill_costs(
            order.trade_id,
            notional=notional,
            quantity=quantity,
        )
        logger.info(
            "FillBroker close fill key=%s trade_id=%s qty=%s price=%s "
            "commission=%s slippage=%s",
            key,
            order.trade_id,
            quantity,
            price,
            commission,
            slippage,
        )
        yield FillEvent(
            event_id=ctx.alloc_id(),
            parent_event_id=order.event_id,
            datetime=ctx.today,
            strategy_key=str(key),
            ticker=order.ticker,
            direction=FillDirection.SELL,
            quantity=quantity,
            price=price,
            commission=float(commission),
            slippage=float(slippage),
            signal_id=order.signal_id,
            multiplier=order.multiplier,
            bar_index=int(pos.last_index),
            trade_id=order.trade_id,
            close_reason=order.close_reason or CloseReason.SIGNAL,
        )
