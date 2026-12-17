"""S8.3: scripted picker resolve fork — success, miss, and stock unchanged."""

from __future__ import annotations

from typing import Optional

import pandas as pd
import pytest

from trade.backtester_.event_driven import EngineConfig, EventDrivenBacktest
from trade.backtester_.event_driven.actors.risk_manager import RiskManager, OrderPicker
from trade.backtester_.event_driven.data import BacktestMarketData, ScriptedEquityMarketDataSource
from trade.backtester_.event_driven.data.cache import MemoryCache
from trade.backtester_.event_driven.data.option_source import OptionTimeseriesSource
from trade.backtester_.event_driven.dataclasses.context import RunContext
from trade.backtester_.event_driven.enums import PositionEffect, Product, ResultsEnum
from trade.backtester_.event_driven.events import SignalEvent
from trade.backtester_.event_driven.ids import TradeID
from trade.backtester_.event_driven.market_data import load_strategy_bars
from trade.backtester_.event_driven.scheduler import EventScheduler
from trade.tests.event_driven.cases import case_a
from trade.tests.event_driven.fixtures import SCRIPT_ACCOUNTING_FACTORY, ScriptedStrategy, make_dataset

PACKAGE_ID = TradeID("&L:AAA20200619C100&S:AAA20200619C110")


def _option_frame(session: pd.Timestamp, midpoint: float = 2.50) -> pd.DataFrame:
    """Net package row for the scripted option source."""
    return pd.DataFrame(
        {
            "Midpoint": [midpoint],
            "Closebid": [midpoint - 0.10],
            "Closeask": [midpoint + 0.10],
            "Delta": [0.30],
            "S": [100.0],
        },
        index=[session],
    )


def _option_bmd(session: pd.Timestamp, ticker: str = "TEST") -> BacktestMarketData:
    """BMD with equity bars for ``ticker`` and a fixed package close frame."""
    idx = pd.to_datetime(["2020-01-02", "2020-01-03", "2020-01-06", "2020-01-07", "2020-01-08", "2020-01-09"])
    equity = ScriptedEquityMarketDataSource(
        {
            ticker: pd.DataFrame(
                {
                    "spot": [100.0, 110.0, 99.0, 120.0, 60.0, 90.0],
                    "chain_spot": [100.0, 110.0, 99.0, 120.0, 60.0, 90.0],
                    "split_factor": [1.0] * 6,
                },
                index=idx,
            )
        }
    )

    def loader(_tid: TradeID) -> Optional[pd.DataFrame]:
        """Return the same net package frame for any package id."""
        return _option_frame(session, midpoint=2.50)

    option_source = OptionTimeseriesSource(
        start="2020-01-01",
        end="2020-01-31",
        frame_loader=loader,
        options_cache=MemoryCache(name="options"),
        position_cache=MemoryCache(name="position"),
    )
    return BacktestMarketData(equity, option_source=option_source)


def test_scripted_picker_maps_symbol_to_package() -> None:
    """OrderPicker returns the wired package id for a symbol hit."""
    picker = OrderPicker(mapping={"TEST": PACKAGE_ID})
    from trade.backtester_.event_driven.cash import build_shared_cash
    from trade.backtester_.event_driven.dataclasses.order_request import OrderRequest
    from trade.backtester_.event_driven.portfolio import Portfolio, PortfolioView, TradeLedger

    cash = build_shared_cash(initial_cash=100_000.0, trade_size=1_000.0)
    view = PortfolioView(
        Portfolio(cash, TradeLedger(), initial_capital=100_000.0, strategy_keys=[])
    )
    req = OrderRequest(
        date=pd.Timestamp("2020-01-02"),
        symbol="TEST",
        strategy_key="k",
        side=1,
        budget=1_000.0,
        signal_id="s",
        multiplier=1.0,
        bar_index=0,
        parent_event_id=1,
        portfolio=view,
        product=Product.OPTIONS,
    )
    hit = picker.pick(req)
    assert hit.ok
    assert hit.data.trade_id == PACKAGE_ID
    assert len(picker.calls) == 1
    miss = picker.pick(
        OrderRequest(
            date=pd.Timestamp("2020-01-02"),
            symbol="OTHER",
            strategy_key="k",
            side=1,
            budget=1_000.0,
            signal_id="s",
            multiplier=1.0,
            bar_index=0,
            parent_event_id=1,
            portfolio=view,
            product=Product.OPTIONS,
        )
    )
    assert not miss.ok
    assert miss.data.trade_id is None


def test_options_open_emits_order_with_package_trade_id() -> None:
    """product=OPTIONS + OrderPicker → OrderEvent carries the package id."""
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
    market_data = _option_bmd(today, ticker="TEST")
    market_data.begin_run()
    try:
        keys = list(strategies_map)
        cash, _portfolio, view, _journal, _sync, _delays = engine._build_portfolio_stack(  # noqa: SLF001
            keys, strategies_map
        )
        picker = OrderPicker(mapping={"TEST": PACKAGE_ID})
        risk = RiskManager(
            cash,
            view,
            bars,
            market_data,
            product=Product.OPTIONS,
            picker=picker,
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
            signal_id="opt-1",
            multiplier=1.0,
            bar_index=0,
        )
        orders = list(risk.analyze_signal(signal, ctx))
        assert len(picker.calls) == 1
        assert picker.calls[0].option_type == "c"  ## stamped for long thesis
        assert len(orders) == 1
        assert orders[0].trade_id == PACKAGE_ID
        ## Whole packages: floor(1000 / (250 + 0.65*2)) → 3; notional 750.
        assert orders[0].quantity == pytest.approx(3.0)
        assert orders[0].notional == pytest.approx(750.0)
        ## Close is per-contract (vendor mid 2.50 × 100), not equity 100.
        assert market_data.close(PACKAGE_ID, today) == pytest.approx(250.0)
    finally:
        market_data.end_run()


def test_scripted_picker_miss_emits_nothing_and_journals() -> None:
    """Picker miss → no OrderEvent; skip row on the cash account."""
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
    market_data = _option_bmd(today)
    market_data.begin_run()
    try:
        keys = list(strategies_map)
        cash, _portfolio, view, _journal, _sync, _delays = engine._build_portfolio_stack(  # noqa: SLF001
            keys, strategies_map
        )
        picker = OrderPicker(fail=True)
        risk = RiskManager(
            cash,
            view,
            bars,
            market_data,
            product=Product.OPTIONS,
            picker=picker,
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
            signal_id="opt-miss",
            multiplier=1.0,
            bar_index=0,
        )
        orders = list(risk.analyze_signal(signal, ctx))
        assert orders == []
        assert len(picker.calls) == 1
        skips = list(cash.account.skipped)
        assert len(skips) >= 1
        assert any(
            ResultsEnum.NO_CONTRACTS_FOUND.value in str(getattr(row, "reason", row))
            for row in skips
        )
    finally:
        market_data.end_run()


def test_options_product_requires_options_capable_picker() -> None:
    """Constructing OPTIONS with a stock-only OrderPicker raises."""
    prices = [100.0, 110.0]
    strategies = [ScriptedStrategy(make_dataset(prices), opens=[0], closes=[1], tplusn=0)]
    config = EngineConfig(initial_cash=100_000.0, trade_size=1_000.0)
    engine = EventDrivenBacktest(
        strategies, config, market_data_factory=SCRIPT_ACCOUNTING_FACTORY
    )
    strategies_map = engine._build_strategies()  # noqa: SLF001
    start = engine._resolve_start(strategies_map)  # noqa: SLF001
    bars = load_strategy_bars(strategies_map, start_date=start)
    market_data = engine._build_market_data(strategies_map, bars, start)  # noqa: SLF001
    keys = list(strategies_map)
    cash, _portfolio, view, _journal, _sync, _delays = engine._build_portfolio_stack(  # noqa: SLF001
        keys, strategies_map
    )
    with pytest.raises(ValueError, match="configured for options"):
        RiskManager(cash, view, bars, market_data, product=Product.OPTIONS)


def test_case_a_stock_default_unchanged() -> None:
    """Default product=STOCK path stays green (OrderPicker auto-wired)."""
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
