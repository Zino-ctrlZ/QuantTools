"""Step 7 section 7.6: engine passes window + option_use_price into BMD."""

from __future__ import annotations

from trade.backtester_.event_driven.config import EngineConfig
from trade.backtester_.event_driven.data import (
    OptionTimeseriesSource,
    ScriptedEquityMarketDataSource,
)
from trade.backtester_.event_driven.engine import EventDrivenBacktest
from trade.backtester_.event_driven.enums import EquityPriceSeries, OptionUsePrice
from trade.backtester_.event_driven.market_data import load_strategy_bars
from trade.tests.event_driven.cases import case_a
from trade.tests.event_driven.fixtures import SCRIPT_ACCOUNTING_FACTORY


def _expected_window(engine: EventDrivenBacktest):
    """Build strategies/bars and return (strategies, start, bars, start_str, end_str)."""
    strategies = engine._build_strategies()
    start = engine._resolve_start(strategies)
    bars = load_strategy_bars(strategies, start_date=start)
    end_str = bars.calendar[-1].strftime("%Y-%m-%d")
    start_str = (
        start.strftime("%Y-%m-%d")
        if start is not None
        else bars.calendar[0].strftime("%Y-%m-%d")
    )
    return strategies, start, bars, start_str, end_str


def test_engine_default_path_wires_option_timeseries_window_and_use_price() -> None:
    """Default _build_market_data stamps start/end/option_use_price on the option source."""
    bundle = case_a()
    cfg = EngineConfig(
        initial_cash=10_000.0,
        trade_size=1_000.0,
        equity_price_series=EquityPriceSeries.SPOT,
        option_use_price=OptionUsePrice.ASK,
    )
    engine = EventDrivenBacktest(bundle.source, cfg)
    strategies, start, bars, start_str, end_str = _expected_window(engine)
    bmd = engine._build_market_data(strategies, bars, start)

    source = bmd.option_source
    assert isinstance(source, OptionTimeseriesSource)
    assert source._use_price is OptionUsePrice.ASK
    assert source._start == start_str
    assert source._end == end_str
    assert source.load_count == 0


def test_engine_factory_path_still_builds_default_option_source() -> None:
    """Injected equity factory still gets BMD's default OptionTimeseriesSource + window."""
    bundle = case_a()
    cfg = EngineConfig(
        initial_cash=10_000.0,
        trade_size=1_000.0,
        option_use_price=OptionUsePrice.BID,
    )
    engine = EventDrivenBacktest(
        bundle.source,
        cfg,
        market_data_factory=SCRIPT_ACCOUNTING_FACTORY,
    )
    strategies, start, bars, start_str, end_str = _expected_window(engine)
    bmd = engine._build_market_data(strategies, bars, start)

    assert isinstance(bmd.equity_source, ScriptedEquityMarketDataSource)
    source = bmd.option_source
    assert isinstance(source, OptionTimeseriesSource)
    assert source._use_price is OptionUsePrice.BID
    assert source._start == start_str
    assert source._end == end_str
