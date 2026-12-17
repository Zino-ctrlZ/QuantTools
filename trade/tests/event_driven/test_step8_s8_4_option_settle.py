"""S8.4: scripted option open/close updates cash and qty; stock path unchanged."""

from __future__ import annotations

from typing import List, Optional

import pandas as pd
import pytest

from trade.backtester_.event_driven import EngineConfig, EventDrivenBacktest
from trade.backtester_.event_driven.actors.broker import FillBroker
from trade.backtester_.event_driven.actors.portfolio_manager import PortfolioManager
from trade.backtester_.event_driven.actors.risk_manager import RiskManager, OrderPicker
from trade.backtester_.event_driven.actors.signal_source import StrategySync
from trade.backtester_.event_driven.data import BacktestMarketData, ScriptedEquityMarketDataSource
from trade.backtester_.event_driven.data.cache import MemoryCache
from trade.backtester_.event_driven.data.option_source import OptionTimeseriesSource
from trade.backtester_.event_driven.dataclasses.context import RunContext
from trade.backtester_.event_driven.enums import PositionEffect, Product
from trade.backtester_.event_driven.events import FillEvent, OrderEvent, SignalEvent
from trade.backtester_.event_driven.ids import SignalID, TradeID
from trade.backtester_.event_driven.market_data import load_strategy_bars
from trade.backtester_.event_driven.scheduler import EventScheduler
from trade.tests.event_driven.cases import case_a
from trade.tests.event_driven.fixtures import SCRIPT_ACCOUNTING_FACTORY, ScriptedStrategy, make_dataset

PACKAGE_ID = TradeID("&L:AAA20200619C100&S:AAA20200619C110")
## Vendor mid 2.50 → per-contract 250 after OptionTimeseriesSource scaling.
VENDOR_MID = 2.50
CONTRACT_MID = 250.0


def _option_frame(sessions: List[pd.Timestamp], midpoint: float = VENDOR_MID) -> pd.DataFrame:
    """Net package rows for each session (same mid for open and close)."""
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
    """BMD with equity bars and a multi-session package frame."""
    idx = pd.to_datetime(
        ["2020-01-02", "2020-01-03", "2020-01-06", "2020-01-07", "2020-01-08", "2020-01-09"]
    )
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


def test_option_open_close_updates_cash_and_qty() -> None:
    """Scripted options open then close: cash and lot qty settle correctly."""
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
        cash, portfolio, view, _journal, sync, _delays = engine._build_portfolio_stack(  # noqa: SLF001
            keys, strategies_map
        )
        ## Replace default sync with one wired to these strategies.
        sync = StrategySync(strategies_map)
        picker = OrderPicker(mapping={"TEST": PACKAGE_ID})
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

        key = keys[0]
        strategy = strategies_map[key]
        sched = EventScheduler()
        open_ctx = RunContext(today=open_day, scheduler=sched)

        ## --- open ---
        open_signal = SignalEvent(
            event_id=open_ctx.alloc_id(),
            parent_event_id=None,
            datetime=open_day,
            strategy_key=str(key),
            ticker=strategy.ticker,
            pos_effect=PositionEffect.OPEN,
            side=1,
            signal_id=SignalID.generate(strategy.ticker, open_day, "LONG"),
            multiplier=1.0,
            bar_index=0,
        )
        orders = list(risk.analyze_signal(open_signal, open_ctx))
        assert len(orders) == 1
        order = orders[0]
        assert isinstance(order, OrderEvent)
        assert order.trade_id == PACKAGE_ID
        ## budget 1000 / (250 + 0.65*2) → 3 packages; notional 750.
        assert order.quantity == pytest.approx(3.0)
        assert order.notional == pytest.approx(750.0)

        fills = list(broker.on_event(order, open_ctx) or [])
        assert len(fills) == 1
        fill = fills[0]
        assert isinstance(fill, FillEvent)
        assert fill.quantity == pytest.approx(3.0)
        assert fill.price == pytest.approx(CONTRACT_MID)
        assert fill.slippage == pytest.approx(0.0)
        ## 0.65 × 2 legs × 3 packages
        assert fill.commission == pytest.approx(3.9)

        cash_before = cash.total_cash
        pm.on_event(fill, open_ctx)
        pos = portfolio.positions[key]
        assert pos.units == pytest.approx(3.0)
        assert pos.trade_id == PACKAGE_ID
        ## Premium debit 750 + commission 3.9
        assert cash.total_cash == pytest.approx(cash_before - 750.0 - 3.9)

        ## --- close ---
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
        assert len(close_orders) == 1
        close_fills = list(broker.on_event(close_orders[0], close_ctx) or [])
        assert len(close_fills) == 1
        close_fill = close_fills[0]
        assert close_fill.quantity == pytest.approx(3.0)
        assert close_fill.price == pytest.approx(CONTRACT_MID)
        assert close_fill.slippage == pytest.approx(0.0)
        assert close_fill.commission == pytest.approx(3.9)

        cash_mid = cash.total_cash
        pm.on_event(close_fill, close_ctx)
        assert key not in portfolio.positions
        ## Credit 750 − exit commission 3.9
        assert cash.total_cash == pytest.approx(cash_mid + 750.0 - 3.9)
        ## Round-trip: two commissions only (3.9 × 2)
        assert cash.total_cash == pytest.approx(100_000.0 - 7.8)
    finally:
        market_data.end_run()


def test_case_a_stock_path_unchanged() -> None:
    """Stock A harness still greens after S8.4 broker/portfolio changes."""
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
