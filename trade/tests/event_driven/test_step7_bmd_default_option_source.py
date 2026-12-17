"""BMD builds OptionTimeseriesSource when option_source is omitted."""

from __future__ import annotations

import pandas as pd

from trade.backtester_.event_driven.data import (
    BacktestMarketData,
    OptionTimeseriesSource,
    ScriptedEquityMarketDataSource,
)
from trade.backtester_.event_driven.enums import EquityPriceSeries, OptionUsePrice


def _equity_source() -> ScriptedEquityMarketDataSource:
    """Minimal equity frames for BMD construction."""
    idx = pd.to_datetime(["2020-01-02", "2020-01-03"])
    return ScriptedEquityMarketDataSource(
        {
            "AAA": pd.DataFrame(
                {
                    "spot": [100.0, 101.0],
                    "chain_spot": [100.0, 101.0],
                    "split_factor": [1.0, 1.0],
                },
                index=idx,
            )
        }
    )


def test_bmd_default_builds_option_timeseries_source() -> None:
    """Omitting option_source wires OptionTimeseriesSource with window + use_price."""
    bmd = BacktestMarketData(
        _equity_source(),
        price_series=EquityPriceSeries.SPOT,
        start="2020-01-01",
        end="2020-01-31",
        option_use_price=OptionUsePrice.BID,
    )
    source = bmd.option_source
    assert isinstance(source, OptionTimeseriesSource)
    assert source._start == "2020-01-01"
    assert source._end == "2020-01-31"
    assert source._use_price is OptionUsePrice.BID
    assert source.load_count == 0
