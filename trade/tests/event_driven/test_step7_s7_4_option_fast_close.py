"""Step 7 section 7.4: OptionTimeseriesSource fast close + BMD smoke."""

from __future__ import annotations

from typing import Optional

import pandas as pd
import pytest

from trade.backtester_.event_driven.data import (
    BacktestMarketData,
    ScriptedEquityMarketDataSource,
)
from trade.backtester_.event_driven.data.cache import MemoryCache
from trade.backtester_.event_driven.data.option_source import OptionTimeseriesSource
from trade.backtester_.event_driven.dataclasses.timeseries import AtTimePosition
from trade.backtester_.event_driven.enums import EquityPriceSeries
from trade.backtester_.event_driven.ids import TradeID


def _memory_pair() -> tuple[MemoryCache, MemoryCache]:
    """Isolated in-memory options + position caches."""
    return MemoryCache(name="options"), MemoryCache(name="position")


def _net_frame(session: pd.Timestamp, midpoint: float = 2.50) -> pd.DataFrame:
    """Net package row shaped like load_position_data_new output."""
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


def _equity_source() -> ScriptedEquityMarketDataSource:
    """Minimal equity frames so BMD can construct without a live vendor."""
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


def _timeseries(
    session: pd.Timestamp,
    *,
    midpoint: float = 2.50,
) -> OptionTimeseriesSource:
    """OptionTimeseriesSource with an injected package frame loader."""
    options, position = _memory_pair()

    def loader(_tid: TradeID) -> Optional[pd.DataFrame]:
        """Return a fixed net package frame."""
        return _net_frame(session, midpoint=midpoint)

    return OptionTimeseriesSource(
        start="2020-01-01",
        end="2020-01-31",
        frame_loader=loader,
        options_cache=options,
        position_cache=position,
    )


def test_source_close_reads_midpoint_without_at_time() -> None:
    """Source close returns Midpoint and does not bump at_time_count."""
    trade_id = TradeID("&L:AAA20200619C100&S:AAA20200619C110")
    session = pd.Timestamp("2020-01-02")
    source = _timeseries(session, midpoint=2.50)

    assert source.close(trade_id, session) == pytest.approx(250.0)
    assert source.close_count == 1
    assert source.load_count == 1
    assert source.at_time_count == 0
    assert source.close(trade_id, pd.Timestamp("2020-01-03")) is None
    assert source.close_count == 2
    assert source.load_count == 1
    assert source.at_time_count == 0


def test_bmd_smoke_close_and_at_time_cache() -> None:
    """BMD close/get_at_time use OptionTimeseriesSource; second close is cached."""
    trade_id = TradeID("&L:AAA20200619C100&S:AAA20200619C110")
    session = pd.Timestamp("2020-01-02")
    source = _timeseries(session, midpoint=2.50)
    bmd = BacktestMarketData(
        _equity_source(),
        price_series=EquityPriceSeries.SPOT,
        option_source=source,
    )

    assert bmd.close(trade_id, session) == pytest.approx(250.0)
    assert source.close_count == 1
    assert source.load_count == 1
    assert source.at_time_count == 0

    ## BMD option-close cache answers; source close is not called again.
    assert bmd.close(trade_id, session) == pytest.approx(250.0)
    assert source.close_count == 1
    assert source.load_count == 1

    snap = bmd.get_at_time(trade_id, session)
    assert isinstance(snap, AtTimePosition)
    assert snap.close == pytest.approx(250.0)
    assert source.at_time_count == 1
    assert source.load_count == 1

    assert bmd.close(trade_id, pd.Timestamp("2020-01-03")) is None
