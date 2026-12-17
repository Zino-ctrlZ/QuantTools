"""S8.5: OrderPicker adapter, on_failed_order, true stock/options settle."""

from __future__ import annotations

from typing import List, Optional

import pandas as pd
import pytest

from trade.backtester_.event_driven import EngineConfig, EventDrivenBacktest
from trade.backtester_.event_driven.actors.broker import FillBroker
from trade.backtester_.event_driven.actors.portfolio_manager import PortfolioManager
from trade.backtester_.event_driven.actors.risk_manager import (
    BaseCog,
    OrderPicker,
    PositionAnalyzer,
    RiskManager,
)
from trade.backtester_.event_driven.actors.signal_source import StrategySync
from trade.backtester_.event_driven.data import BacktestMarketData, ScriptedEquityMarketDataSource
from trade.backtester_.event_driven.data.cache import MemoryCache
from trade.backtester_.event_driven.data.option_source import OptionTimeseriesSource
from trade.backtester_.event_driven.dataclasses.context import RunContext
from trade.backtester_.event_driven.dataclasses.order import Order
from trade.backtester_.event_driven.dataclasses.order_request import OrderRequest
from trade.backtester_.event_driven.enums import PositionEffect, Product, ResultsEnum
from trade.backtester_.event_driven.events import FillEvent, SignalEvent
from trade.backtester_.event_driven.ids import SignalID, TradeID
from trade.backtester_.event_driven.market_data import load_strategy_bars
from trade.backtester_.event_driven.scheduler import EventScheduler
from trade.tests.event_driven.cases import case_a
from trade.tests.event_driven.fixtures import SCRIPT_ACCOUNTING_FACTORY, ScriptedStrategy, make_dataset

PACKAGE_ID = TradeID("&L:AAA20200619C100&S:AAA20200619C110")
VENDOR_MID = 2.50
CONTRACT_MID = 250.0


class _FailedOrderProbe(BaseCog):
    """Records ``on_failed_order`` calls for assertions."""

    def __init__(self) -> None:
        """Init probe with an empty call log."""
        super().__init__("failed_probe")
        self.calls: List[tuple[OrderRequest, Order]] = []

    def on_failed_order(self, request: OrderRequest, order: Order) -> None:
        """Append the failed pair."""
        self.calls.append((request, order))


def _option_frame(sessions: List[pd.Timestamp], midpoint: float = VENDOR_MID) -> pd.DataFrame:
    """Net package rows for each session."""
    return pd.DataFrame(
        {
            "Midpoint": [midpoint] * len(sessions),
            "Closebid": [midpoint - 0.10] * len(sessions),
            "Closeask": [midpoint + 0.10] * len(sessions),
            "Delta": [0.30] * len(sessions),
            "S": [100.0] * len(sessions),
        },
        index=sessions,
    )


def _option_bmd(sessions: List[pd.Timestamp], ticker: str = "TEST") -> BacktestMarketData:
    """BMD with equity bars covering ``sessions`` and a multi-session package frame."""
    idx = pd.DatetimeIndex(sorted(set(sessions)))
    n = len(idx)
    equity = ScriptedEquityMarketDataSource(
        {
            ticker: pd.DataFrame(
                {
                    "spot": [100.0] * n,
                    "chain_spot": [100.0] * n,
                    "split_factor": [1.0] * n,
                },
                index=idx,
            )
        }
    )
    frame = _option_frame(sessions)

    def loader(_tid: TradeID) -> Optional[pd.DataFrame]:
        """Return the fixed multi-session package frame."""
        return frame

    option_source = OptionTimeseriesSource(
        start="2020-01-01",
        end="2020-01-31",
        frame_loader=loader,
        options_cache=MemoryCache(name="options"),
        position_cache=MemoryCache(name="position"),
    )
    return BacktestMarketData(equity, option_source=option_source)


def test_scoring_picker_preset_returns_cleaned_order() -> None:
    """OrderPicker preset path maps EVD Order → cleaned Order."""
    session = pd.Timestamp("2020-01-02")
    signal_id = str(SignalID.generate("TEST", session, "LONG"))
    picker = OrderPicker(start_date="2020-01-01", end_date="2020-01-31")
    picker.register_preset_order(
        signal_id=signal_id,
        trade_id=PACKAGE_ID,
        date=session,
        close_price=VENDOR_MID,
    )

    from trade.backtester_.event_driven.cash import build_shared_cash
    from trade.backtester_.event_driven.portfolio import Portfolio, PortfolioView, TradeLedger

    cash = build_shared_cash(initial_cash=100_000.0, trade_size=1_000.0)
    view = PortfolioView(
        Portfolio(cash, TradeLedger(), initial_capital=100_000.0, strategy_keys=[])
    )
    req = OrderRequest(
        date=session,
        symbol="TEST",
        strategy_key="k",
        side=1,
        budget=1_000.0,
        signal_id=signal_id,
        multiplier=1.0,
        bar_index=0,
        parent_event_id=1,
        portfolio=view,
        product=Product.OPTIONS,
        option_type="c",
        spot=100.0,
        chain_spot=100.0,
    )
    order = picker.pick(req)
    assert order.ok
    assert order.result is ResultsEnum.SUCCESSFUL
    assert order.data.trade_id == PACKAGE_ID
    assert order.data.quantity == 1  ## placeholder; RM discards
    assert "AAA20200619C100" in order.data.long
    assert "AAA20200619C110" in order.data.short


def test_on_failed_order_runs_before_skip_journal() -> None:
    """Picker miss → on_failed_order cogs → journal; no OrderEvent."""
    prices = [100.0, 110.0, 99.0, 120.0, 60.0, 90.0]
    strategies = [
        ScriptedStrategy(make_dataset(prices), opens=[0], closes=[1], tplusn=0)
    ]
    config = EngineConfig(initial_cash=100_000.0, trade_size=1_000.0)
    engine = EventDrivenBacktest(strategies, config)
    strategies_map = engine._build_strategies()  # noqa: SLF001
    start = engine._resolve_start(strategies_map)  # noqa: SLF001
    bars = load_strategy_bars(strategies_map, start_date=start)
    today = bars.calendar[0]
    market_data = _option_bmd([today])
    market_data.begin_run()
    try:
        keys = list(strategies_map)
        cash, _portfolio, view, _journal, _sync, _delays = engine._build_portfolio_stack(  # noqa: SLF001
            keys, strategies_map
        )
        probe = _FailedOrderProbe()
        risk = RiskManager(
            cash,
            view,
            bars,
            market_data,
            analyzer=PositionAnalyzer([probe]),
            product=Product.OPTIONS,
            picker=OrderPicker(fail=True),
        )
        key = keys[0]
        strategy = strategies_map[key]
        ctx = RunContext(today=today, scheduler=EventScheduler())
        signal = SignalEvent(
            event_id=ctx.alloc_id(),
            parent_event_id=None,
            datetime=today,
            strategy_key=str(key),
            ticker=strategy.ticker,
            pos_effect=PositionEffect.OPEN,
            side=1,
            signal_id=SignalID.generate(strategy.ticker, today, "LONG"),
            multiplier=1.0,
            bar_index=0,
        )
        orders = list(risk.analyze_signal(signal, ctx))
        assert orders == []
        assert len(probe.calls) == 1
        _req, failed = probe.calls[0]
        assert not failed.ok
        assert failed.result is ResultsEnum.NO_CONTRACTS_FOUND
        skips = list(cash.account.skipped)
        assert len(skips) >= 1
        assert any(
            ResultsEnum.NO_CONTRACTS_FOUND.value in str(getattr(row, "reason", row))
            for row in skips
        )
    finally:
        market_data.end_run()


def test_scoring_preset_options_round_trip_settles_cash() -> None:
    """True options path: OrderPicker preset → fill → cash/qty settle."""
    prices = [100.0, 110.0, 99.0, 120.0, 60.0, 90.0]
    strategies = [
        ScriptedStrategy(make_dataset(prices), opens=[0], closes=[1], tplusn=0)
    ]
    config = EngineConfig(
        initial_cash=100_000.0,
        trade_size=1_000.0,
        option_commission_per_leg=0.65,
    )
    engine = EventDrivenBacktest(strategies, config)
    strategies_map = engine._build_strategies()  # noqa: SLF001
    start = engine._resolve_start(strategies_map)  # noqa: SLF001
    bars = load_strategy_bars(strategies_map, start_date=start)
    open_day = bars.calendar[0]
    close_day = bars.calendar[1]
    market_data = _option_bmd([open_day, close_day], ticker="TEST")
    market_data.begin_run()
    try:
        keys = list(strategies_map)
        cash, portfolio, view, _journal, _sync, _delays = engine._build_portfolio_stack(  # noqa: SLF001
            keys, strategies_map
        )
        sync = StrategySync(strategies_map)
        key = keys[0]
        strategy = strategies_map[key]
        open_signal_id = SignalID.generate(strategy.ticker, open_day, "LONG")

        picker = OrderPicker(start_date="2020-01-01", end_date="2020-01-31")
        picker.register_preset_order(
            signal_id=str(open_signal_id),
            trade_id=PACKAGE_ID,
            date=open_day,
            close_price=VENDOR_MID,
        )
        risk = RiskManager(
            cash,
            view,
            bars,
            market_data,
            product=Product.OPTIONS,
            picker=picker,
            option_commission_per_leg=config.option_commission_per_leg,
        )
        broker = FillBroker(
            view,
            bars,
            market_data,
            cash,
            option_commission_per_leg=config.option_commission_per_leg,
        )
        pm = PortfolioManager(portfolio, bars, market_data, sync)
        sched = EventScheduler()
        open_ctx = RunContext(today=open_day, scheduler=sched)

        open_signal = SignalEvent(
            event_id=open_ctx.alloc_id(),
            parent_event_id=None,
            datetime=open_day,
            strategy_key=str(key),
            ticker=strategy.ticker,
            pos_effect=PositionEffect.OPEN,
            side=1,
            signal_id=open_signal_id,
            multiplier=1.0,
            bar_index=0,
        )
        orders = list(risk.analyze_signal(open_signal, open_ctx))
        assert len(orders) == 1
        assert orders[0].trade_id == PACKAGE_ID
        assert orders[0].quantity == pytest.approx(3.0)

        fills = list(broker.on_event(orders[0], open_ctx) or [])
        assert len(fills) == 1
        fill = fills[0]
        assert isinstance(fill, FillEvent)
        assert fill.price == pytest.approx(CONTRACT_MID)
        assert fill.slippage == pytest.approx(0.0)

        cash_before = cash.total_cash
        pm.on_event(fill, open_ctx)
        assert portfolio.positions[key].units == pytest.approx(3.0)
        assert cash.total_cash == pytest.approx(cash_before - 750.0 - 3.9)

        close_ctx = RunContext(today=close_day, scheduler=sched)
        close_signal = SignalEvent(
            event_id=close_ctx.alloc_id(),
            parent_event_id=None,
            datetime=close_day,
            strategy_key=str(key),
            ticker=strategy.ticker,
            pos_effect=PositionEffect.CLOSE,
            side=1,
            signal_id=SignalID.generate(strategy.ticker, close_day, "LONG"),
            multiplier=1.0,
            bar_index=1,
        )
        close_orders = list(risk.analyze_signal(close_signal, close_ctx))
        close_fills = list(broker.on_event(close_orders[0], close_ctx) or [])
        cash_mid = cash.total_cash
        pm.on_event(close_fills[0], close_ctx)
        assert key not in portfolio.positions
        assert cash.total_cash == pytest.approx(cash_mid + 750.0 - 3.9)
        assert cash.total_cash == pytest.approx(100_000.0 - 7.8)
    finally:
        market_data.end_run()


def test_case_a_stock_true_order_unchanged() -> None:
    """True stock open/close path stays green (S8.5 done-when)."""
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


def test_stock_open_goes_through_order_picker() -> None:
    """Stock sleeve: one OrderPicker routes product=STOCK → equity OrderData."""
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
        picker = OrderPicker()
        risk = RiskManager(cash, view, bars, market_data, picker=picker)
        assert isinstance(risk.picker, OrderPicker)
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
            signal_id=SignalID.generate(strategy.ticker, today, "LONG"),
            multiplier=1.0,
            bar_index=0,
        )
        orders = list(risk.analyze_signal(signal, ctx))
        assert len(orders) == 1
        assert len(picker.calls) == 1
        assert picker.calls[0].product is Product.STOCK
        assert picker.last_order is not None
        assert picker.last_order.ok
        assert picker.last_order.data.close is None
        assert picker.last_order.data.quantity == 0
        assert orders[0].trade_id == TradeID.for_equity(strategy.ticker)
    finally:
        market_data.end_run()


class _FlipToStockCog(BaseCog):
    """Failed-order cog that asks RiskManager to retry as stock."""

    def __init__(self) -> None:
        """Init with empty call log."""
        super().__init__("flip_to_stock")
        self.calls: List[tuple[OrderRequest, Order]] = []

    def on_failed_order(self, request: OrderRequest, order: Order) -> None:
        """Record the miss and flip the sleeve to stock."""
        self.calls.append((request, order))
        request.product = Product.STOCK


def test_fallback_to_stock_flag_retries_equity_after_options_miss() -> None:
    """``fallback_to_stock=True`` opens equity when the options picker misses."""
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
            product=Product.OPTIONS,
            picker=OrderPicker(fail=True),
            fallback_to_stock=True,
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
            signal_id=SignalID.generate(strategy.ticker, today, "LONG"),
            multiplier=1.0,
            bar_index=0,
        )
        orders = list(risk.analyze_signal(signal, ctx))
        assert len(orders) == 1
        assert orders[0].trade_id == TradeID.for_equity(strategy.ticker)
        assert orders[0].notional == pytest.approx(1_000.0)
    finally:
        market_data.end_run()


def test_failed_order_cog_can_flip_product_to_stock() -> None:
    """Cog sets ``request.product=STOCK`` after miss → equity retry without flag."""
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
        flip = _FlipToStockCog()
        risk = RiskManager(
            cash,
            view,
            bars,
            market_data,
            analyzer=PositionAnalyzer([flip]),
            product=Product.OPTIONS,
            picker=OrderPicker(fail=True),
            fallback_to_stock=False,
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
            signal_id=SignalID.generate(strategy.ticker, today, "LONG"),
            multiplier=1.0,
            bar_index=0,
        )
        orders = list(risk.analyze_signal(signal, ctx))
        assert len(flip.calls) == 1
        assert len(orders) == 1
        assert orders[0].trade_id == TradeID.for_equity(strategy.ticker)
    finally:
        market_data.end_run()
