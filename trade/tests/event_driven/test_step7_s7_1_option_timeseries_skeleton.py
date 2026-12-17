"""Step 7 section 7.1: OptionTimeseriesSource constructs and attaches."""

from __future__ import annotations

import pandas as pd

from trade.backtester_.event_driven.data import (
    BacktestMarketData,
    MemoryCache,
    OptionTimeseriesSource,
    ScriptedEquityMarketDataSource,
)
from trade.backtester_.event_driven.enums import EquityPriceSeries
from trade.backtester_.event_driven.ids import TradeID


def _equity_source() -> ScriptedEquityMarketDataSource:
    """Minimal equity frames so BMD can construct without a live vendor."""
    idx = pd.to_datetime(["2020-01-02"])
    return ScriptedEquityMarketDataSource(
        {
            "AAA": pd.DataFrame(
                {
                    "spot": [100.0],
                    "chain_spot": [100.0],
                    "split_factor": [1.0],
                },
                index=idx,
            )
        }
    )


def test_option_timeseries_source_constructs_and_attaches() -> None:
    """Source constructs, attaches to BMD, and leaves equity path intact."""
    option = OptionTimeseriesSource(
        options_cache=MemoryCache(name="options"),
        position_cache=MemoryCache(name="position"),
    )
    bmd = BacktestMarketData(
        _equity_source(),
        price_series=EquityPriceSeries.SPOT,
        option_source=option,
    )
    session = pd.Timestamp("2020-01-02")
    trade_id = TradeID("&L:AAA20200619C100")

    assert bmd.option_source is option
    assert bmd.close(TradeID.for_equity("AAA"), session) == 100.0
    ## No start/end → real builder fails; load_count only counts successes.
    assert option.load(trade_id) is False
    assert option.load_count == 0
    assert str(trade_id) in option.touched_ids
    assert option.load(trade_id) is False
    assert bmd.get_at_time(trade_id, session) is None
    assert bmd.close(trade_id, session) is None
