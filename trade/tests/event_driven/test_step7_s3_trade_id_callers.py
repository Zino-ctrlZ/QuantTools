"""Step 7 section 3: fill and mark callers look up by TradeID."""

from __future__ import annotations

from typing import List, Optional
from unittest.mock import MagicMock

import pandas as pd

from trade.backtester_.event_driven.actors.broker import FillBroker
from trade.backtester_.event_driven.actors.portfolio_manager import PortfolioManager
from trade.backtester_.event_driven.enums import FillDirection, PositionEffect, Stage
from trade.backtester_.event_driven.events import Event, FillEvent, OrderEvent
from trade.backtester_.event_driven.ids import TradeID


class _StubBars:
    """Minimal bar index for open fills and marks."""

    def bar_index(self, key: object, date: object) -> Optional[int]:
        """Return a fixed bar index."""
        return 0


def test_s3_broker_open_close_uses_order_trade_id() -> None:
    """FillBroker asks market data with the order TradeID, not the ticker string."""
    market = MagicMock()
    market.close.return_value = 50.0
    cash = MagicMock()
    cash.transaction_costs.return_value = (0.0, 0.0)
    cash.account = MagicMock()
    portfolio = MagicMock()
    portfolio.positions = {}
    broker = FillBroker(portfolio, _StubBars(), market, cash)
    tid = TradeID.for_equity("AAA")
    order = OrderEvent(
        event_id=1,
        parent_event_id=None,
        datetime=pd.Timestamp("2020-01-02"),
        strategy_key="S:AAA",
        ticker="AAA",
        direction=FillDirection.BUY,
        quantity=0.0,
        notional=100.0,
        pos_effect=PositionEffect.OPEN,
        side=1,
        signal_id="sig",
        multiplier=1.0,
        bar_index=0,
        trade_id=tid,
    )
    ctx = MagicMock()
    ctx.today = pd.Timestamp("2020-01-02")
    ctx.alloc_id.return_value = 2

    fills: List[Event] = list(broker._fill(order, ctx))
    assert len(fills) == 1
    assert isinstance(fills[0], FillEvent)
    market.close.assert_called_once_with(tid, ctx.today)


def test_s3_portfolio_manager_mark_uses_position_trade_id() -> None:
    """PortfolioManager marks with the lot TradeID, not the ticker string."""
    market = MagicMock()
    market.close.return_value = 55.0
    tid = TradeID.for_equity("AAA")
    pos = MagicMock()
    pos.ticker = "AAA"
    pos.trade_id = tid
    portfolio = MagicMock()
    portfolio.positions = {"S:AAA": pos}
    pm = PortfolioManager(
        portfolio,
        _StubBars(),
        market,
        sync=MagicMock(),
    )
    ctx = MagicMock()
    ctx.today = pd.Timestamp("2020-01-03")

    pm.on_stage(Stage.REVALUE, ctx)
    market.close.assert_called_once_with(tid, ctx.today)
