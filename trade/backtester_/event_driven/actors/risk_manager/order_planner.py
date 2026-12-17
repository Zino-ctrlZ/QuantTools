"""Stock-path helper: admit + build ``OrderRequest``, or close ``OrderEvent``.

``RiskManager`` owns the bus seat and the open shell. This helper only builds
the cash-approved request (opens) or a full-exit order (closes).

Core Classes:
    OrderPlanner: Admit opens into ``OrderRequest``; emit close ``OrderEvent``s.
"""

from __future__ import annotations

from typing import Iterator, Optional, Union

from trade.backtester_.event_driven.cash import SharedCash
from trade.backtester_.event_driven.dataclasses.context import RunContext
from trade.backtester_.event_driven.dataclasses.order_request import OrderRequest
from trade.backtester_.event_driven.enums import FillDirection, PositionEffect
from trade.backtester_.event_driven.events import OrderEvent, SignalEvent
from trade.backtester_.event_driven.ids import StrategyKey
from trade.backtester_.event_driven.market_data import MarketData
from trade.backtester_.event_driven.portfolio import Portfolio, PortfolioView
from trade.backtester_.simulator.core import PendingOrder
from trade.helpers.Logging import setup_logger

logger = setup_logger(__name__)


class OrderPlanner:
    """Admit stock opens into an ``OrderRequest``; plan held-lot closes.

    Not an ``Actor``. ``RiskManager`` calls :meth:`build_request` on opens and
    :meth:`plan_close` on closes.
    """

    def __init__(
        self,
        cash: SharedCash,
        portfolio: Union[Portfolio, PortfolioView],
        market: MarketData,
    ) -> None:
        """Wire cash, portfolio occupancy, and market data.

        Args:
            cash: Shared cash door for sizing.
            portfolio: Live portfolio or read-only view (occupancy + equity).
            market: Read-only bars.
        """
        self._cash = cash
        self._portfolio = portfolio
        self._market = market
        ## Always expose a view on the request so cogs never see a writable Portfolio.
        self._view = portfolio if isinstance(portfolio, PortfolioView) else PortfolioView(portfolio)

    def build_request(self, signal: SignalEvent, ctx: RunContext) -> Optional[OrderRequest]:
        """Admit an OPEN signal and return a cash-approved ``OrderRequest``.

        Skips shorts, already-held keys, missing bars, and zero buying power.

        Args:
            signal: Due open intent (caller must ensure ``pos_effect`` is OPEN).
            ctx: Run context for today (ids, date).

        Returns:
            Mutable ``OrderRequest``, or None when the open is skipped.
        """
        key = StrategyKey(signal.strategy_key)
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
            return None
        if key in self._portfolio.positions:
            logger.info("OrderPlanner skip open already held key=%s", key)
            return None
        if self._market.bar_index(key, ctx.today) is None:
            logger.info("OrderPlanner skip open no bar key=%s", key)
            return None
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
            return None
        return OrderRequest(
            date=ctx.today,
            symbol=signal.ticker,
            strategy_key=str(key),
            side=int(signal.side),
            budget=float(notional),
            signal_id=signal.signal_id,
            multiplier=float(signal.multiplier),
            bar_index=int(signal.bar_index),
            parent_event_id=signal.event_id,
            portfolio=self._view,
        )

    def plan_close(self, signal: SignalEvent, ctx: RunContext) -> Iterator[OrderEvent]:
        """Yield a full-exit ``OrderEvent`` for a held lot.

        Args:
            signal: Due close intent.
            ctx: Run context for today.

        Yields:
            At most one close ``OrderEvent``, or nothing when no lot is held.
        """
        key = StrategyKey(signal.strategy_key)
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
