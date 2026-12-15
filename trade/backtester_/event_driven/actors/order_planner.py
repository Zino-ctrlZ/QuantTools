"""SignalEvent → OrderEvent with sizing through SharedCash.

Core Classes:
    OrderPlanner: Stock-path planner; subclasses ``OrderPlannerBase``.
"""

from __future__ import annotations

from typing import Iterator, List, Optional, Type

from trade.backtester_.event_driven.enums import FillDirection, PositionEffect
from trade.backtester_.event_driven.actors.base import OrderPlannerBase, RunContext
from trade.backtester_.event_driven.cash import SharedCash
from trade.backtester_.event_driven.events import Event, OrderEvent, SignalEvent
from trade.backtester_.event_driven.market_data import MarketData
from trade.backtester_.event_driven.portfolio import Portfolio
from trade.backtester_.event_driven.ids import StrategyKey, TradeID
from trade.backtester_.simulator.core import PendingOrder
from trade.helpers.Logging import setup_logger

logger = setup_logger(__name__)


class OrderPlanner(OrderPlannerBase):
    """Turn signals into sized orders. Skips shorts, held opens, and no-cash opens."""

    def __init__(self, cash: SharedCash, portfolio: Portfolio, market: MarketData) -> None:
        """Wire cash, portfolio occupancy, and market data.

        Args:
            cash: Shared cash door for sizing.
            portfolio: Live portfolio.
            market: Read-only bars.
        """
        self._cash = cash
        self._portfolio = portfolio
        self._market = market

    def listens_to(self) -> List[Type[Event]]:
        """Handle signal events."""
        return [SignalEvent]

    def on_event(self, event: Event, ctx: RunContext) -> Optional[Iterator[Event]]:
        """Size an open or pass a close through as an order."""
        if not isinstance(event, SignalEvent):
            return None
        return self._plan(event, ctx)

    def _plan(self, signal: SignalEvent, ctx: RunContext) -> Iterator[Event]:
        """Yield zero or one OrderEvent for ``signal``."""
        key = StrategyKey(signal.strategy_key)
        if signal.pos_effect is PositionEffect.OPEN:
            ## Long-only stock path: short opens are skipped with a reason.
            if int(signal.side) < 0:
                self._cash.account.record_skip(
                    ctx.today,
                    key,
                    requested_notional=float("nan"),
                    filled_notional=0.0,
                    reason="short not supported",
                )
                logger.info("OrderPlanner skip short open key=%s", key)
                return
            if key in self._portfolio.positions:
                logger.info("OrderPlanner skip open already held key=%s", key)
                return
            if self._market.bar_index(key, ctx.today) is None:
                logger.info("OrderPlanner skip open no bar key=%s", key)
                return
            pending = PendingOrder(
                strategy_key=key,
                pos_effect=PositionEffect.OPEN,
                signal_date=ctx.today,
                side=signal.side,
                signal_id=signal.signal_id if signal.signal_id != "N/A" else None,
                multiplier=signal.multiplier,
            )
            requested = self._cash.resolve_notional(self._portfolio.equity, signal.multiplier)
            notional = self._cash.apply_buying_power(
                pending,
                ctx.today,
                requested,
                equity=self._portfolio.equity,
                gross_exposure=self._portfolio.gross_exposure,
            )
            if notional <= 0:
                logger.info("OrderPlanner skip open no buying power key=%s", key)
                return
            yield OrderEvent(
                event_id=ctx.alloc_id(),
                parent_event_id=signal.event_id,
                datetime=ctx.today,
                strategy_key=str(key),
                ticker=signal.ticker,
                direction=FillDirection.BUY,
                quantity=0.0,
                notional=float(notional),
                pos_effect=PositionEffect.OPEN,
                side=signal.side,
                signal_id=signal.signal_id,
                multiplier=signal.multiplier,
                bar_index=signal.bar_index,
                trade_id=TradeID.for_equity(signal.ticker),
            )
            return

        ## Close: full exit; quantity filled by broker from the live position.
        pos = self._portfolio.positions.get(key)
        if pos is None:
            return
        yield OrderEvent(
            event_id=ctx.alloc_id(),
            parent_event_id=signal.event_id,
            datetime=ctx.today,
            strategy_key=str(key),
            ticker=signal.ticker,
            direction=FillDirection.SELL,
            quantity=0.0,
            notional=0.0,
            pos_effect=PositionEffect.CLOSE,
            side=signal.side,
            signal_id=signal.signal_id,
            multiplier=signal.multiplier,
            bar_index=signal.bar_index,
            trade_id=pos.trade_id,
        )
