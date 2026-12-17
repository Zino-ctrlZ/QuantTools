"""S8.2: open path walks PositionAnalyzer hooks; stock stays green."""

from __future__ import annotations

from typing import List

import pandas as pd

from trade.backtester_.event_driven import EngineConfig, EventDrivenBacktest
from trade.backtester_.event_driven.actors.risk_manager import (
    BaseCog,
    PositionAnalyzer,
    RiskManager,
)
from trade.backtester_.event_driven.cash import build_shared_cash
from trade.backtester_.event_driven.dataclasses.context import RunContext
from trade.backtester_.event_driven.dataclasses.new_position import NewPositionState
from trade.backtester_.event_driven.dataclasses.order_request import OrderRequest
from trade.backtester_.event_driven.enums import PositionEffect
from trade.backtester_.event_driven.events import OrderEvent, SignalEvent
from trade.backtester_.event_driven.ids import TradeID
from trade.backtester_.event_driven.market_data import load_strategy_bars
from trade.backtester_.event_driven.portfolio import Portfolio, PortfolioView, TradeLedger
from trade.backtester_.event_driven.scheduler import EventScheduler
from trade.tests.event_driven.cases import case_a
from trade.tests.event_driven.fixtures import SCRIPT_ACCOUNTING_FACTORY, ScriptedStrategy, make_dataset


class _ScaleBudgetCog(BaseCog):
    """Test cog that halves ``budget`` on the request hook."""

    def __init__(self) -> None:
        """Name this cog for the analyzer registry."""
        super().__init__("scale_budget")
        self.request_calls = 0
        self.position_calls = 0

    def on_new_order_request(self, request: OrderRequest) -> None:
        """Halve approved cash; confirm portfolio view is present."""
        self.request_calls += 1
        assert request.portfolio is not None
        request.budget = float(request.budget) * 0.5

    def on_new_position(self, state: NewPositionState) -> None:
        """Count position-hook visits; portfolio view is shared with the request."""
        self.position_calls += 1
        assert state.portfolio is state.request.portfolio


class _SetQuantityCog(BaseCog):
    """Test cog that sets an explicit share quantity on the position hook."""

    def __init__(self, quantity: float) -> None:
        """Store the quantity to write onto ``NewPositionState``."""
        super().__init__("set_quantity")
        self._quantity = float(quantity)

    def on_new_position(self, state: NewPositionState) -> None:
        """Force quantity; RiskManager derives notional from quantity × close."""
        state.quantity = self._quantity
        state.notional = 0.0


def test_open_path_calls_both_analyzer_hooks() -> None:
    """Stock open always hits on_new_order_request then on_new_position."""
    prices = [100.0, 110.0, 99.0, 120.0, 60.0, 90.0]
    strategies = [
        ScriptedStrategy(make_dataset(prices), opens=[0, 3], closes=[2, 5], tplusn=0)
    ]
    config = EngineConfig(initial_cash=100_000.0, trade_size=1_000.0)
    engine = EventDrivenBacktest(
        strategies, config, market_data_factory=SCRIPT_ACCOUNTING_FACTORY
    )
    cog = _ScaleBudgetCog()
    strategies_map = engine._build_strategies()  # noqa: SLF001
    start = engine._resolve_start(strategies_map)  # noqa: SLF001
    bars = load_strategy_bars(strategies_map, start_date=start)
    market_data = engine._build_market_data(strategies_map, bars, start)  # noqa: SLF001
    market_data.begin_run()
    try:
        keys = list(strategies_map)
        cash, _portfolio, view, _journal, _sync, _delays = engine._build_portfolio_stack(  # noqa: SLF001
            keys, strategies_map
        )
        risk = RiskManager(
            cash, view, bars, market_data, analyzer=PositionAnalyzer(cogs=[cog])
        )
        key = keys[0]
        strategy = strategies_map[key]
        today = bars.calendar[0]
        ctx = RunContext(today=today, scheduler=EventScheduler())
        signal = SignalEvent(
            event_id=ctx.alloc_id(),
            parent_event_id=None,
            datetime=today,
            strategy_key=str(key),
            ticker=strategy.ticker,
            pos_effect=PositionEffect.OPEN,
            side=1,
            signal_id="sig-1",
            multiplier=1.0,
            bar_index=0,
        )
        orders: List[OrderEvent] = list(risk.analyze_signal(signal, ctx))
        assert cog.request_calls == 1
        assert cog.position_calls == 1
        assert len(orders) == 1
        ## trade_size 1000, cog halved budget → notional 500
        assert orders[0].notional == 500.0
    finally:
        market_data.end_run()


def test_position_cog_can_set_quantity() -> None:
    """A position cog can force quantity; notional becomes quantity × close."""
    prices = [100.0, 110.0, 99.0, 120.0, 60.0, 90.0]
    strategies = [
        ScriptedStrategy(make_dataset(prices), opens=[0], closes=[1], tplusn=0)
    ]
    config = EngineConfig(initial_cash=100_000.0, trade_size=1_000.0)
    engine = EventDrivenBacktest(
        strategies, config, market_data_factory=SCRIPT_ACCOUNTING_FACTORY
    )
    strategies_map = engine._build_strategies()  # noqa: SLF001
    start = engine._resolve_start(strategies_map)  # noqa: SLF001
    bars = load_strategy_bars(strategies_map, start_date=start)
    market_data = engine._build_market_data(strategies_map, bars, start)  # noqa: SLF001
    market_data.begin_run()
    try:
        keys = list(strategies_map)
        cash, _portfolio, view, _journal, _sync, _delays = engine._build_portfolio_stack(  # noqa: SLF001
            keys, strategies_map
        )
        risk = RiskManager(
            cash,
            view,
            bars,
            market_data,
            analyzer=PositionAnalyzer(cogs=[_SetQuantityCog(7.0)]),
        )
        key = keys[0]
        strategy = strategies_map[key]
        today = bars.calendar[0]
        ctx = RunContext(today=today, scheduler=EventScheduler())
        signal = SignalEvent(
            event_id=ctx.alloc_id(),
            parent_event_id=None,
            datetime=today,
            strategy_key=str(key),
            ticker=strategy.ticker,
            pos_effect=PositionEffect.OPEN,
            side=1,
            signal_id="sig-q",
            multiplier=1.0,
            bar_index=0,
        )
        orders = list(risk.analyze_signal(signal, ctx))
        assert len(orders) == 1
        assert orders[0].quantity == 7.0
        assert orders[0].notional == 700.0  ## 7 × close 100
    finally:
        market_data.end_run()


def test_empty_analyzer_still_calls_hooks_and_keeps_case_a() -> None:
    """Empty analyzer still runs the hook methods; case A stays green."""
    analyzer = PositionAnalyzer()
    assert analyzer.cogs == []
    cash = build_shared_cash(initial_cash=100_000.0, trade_size=1_000.0)
    portfolio = Portfolio(
        cash, TradeLedger(), initial_capital=100_000.0, strategy_keys=[]
    )
    view = PortfolioView(portfolio)
    req = OrderRequest(
        date=pd.Timestamp("2020-01-01"),
        symbol="TEST",
        strategy_key="k",
        side=1,
        budget=1_000.0,
        signal_id="s",
        multiplier=1.0,
        bar_index=0,
        parent_event_id=1,
        portfolio=view,
    )
    assert analyzer.on_new_order_request(req) is req
    state = NewPositionState(
        trade_id=TradeID.for_equity("TEST"),
        request=req,
        close=100.0,
        portfolio=view,
    )
    assert analyzer.on_new_position(state) is state

    bundle = case_a()
    strategies = [
        ScriptedStrategy(
            make_dataset([100.0, 110.0, 99.0, 120.0, 60.0, 90.0]),
            opens=[0, 3],
            closes=[2, 5],
            tplusn=0,
        )
    ]
    config = EngineConfig(
        initial_cash=float(bundle.sim_kwargs["capital"]),
        trade_size=float(bundle.sim_kwargs["trade_size"]),
    )
    result = EventDrivenBacktest(
        strategies, config, market_data_factory=SCRIPT_ACCOUNTING_FACTORY
    ).run()
    assert result.num_trades == 2
    assert list(result.trades_df["close_reason"]) == ["signal", "signal"]
