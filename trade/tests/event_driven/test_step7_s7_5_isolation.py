"""Step 7 section 7.5: OptionTimeseriesSource / BMD isolation (real-adapter path)."""

from __future__ import annotations

from typing import Optional

import pandas as pd
import pytest

from trade.backtester_.event_driven.data import (
    BacktestMarketData,
    OptionTimeseriesSource,
    ScriptedEquityMarketDataSource,
)
from trade.backtester_.event_driven.data.cache import MemoryCache
from trade.backtester_.event_driven.dataclasses.timeseries import AtTimePosition
from trade.backtester_.event_driven.enums import EquityPriceSeries
from trade.backtester_.event_driven.ids import TradeID


def _equity() -> ScriptedEquityMarketDataSource:
    """Minimal equity frames for BMD construction."""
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


def _frame(session: pd.Timestamp, midpoint: float, delta: float) -> pd.DataFrame:
    """Net package row with distinct mid/delta for isolation fixtures."""
    return pd.DataFrame(
        {
            "Midpoint": [midpoint],
            "Closebid": [midpoint - 0.05],
            "Closeask": [midpoint + 0.05],
            "Delta": [delta],
            "S": [100.0],
        },
        index=[session],
    )


def _timeseries(
    session: pd.Timestamp,
    *,
    midpoint: float,
    delta: float,
) -> OptionTimeseriesSource:
    """Isolated OptionTimeseriesSource with its own memory caches + stub frame."""
    options = MemoryCache(name=f"options_{midpoint}")
    position = MemoryCache(name=f"position_{midpoint}")

    def loader(_tid: TradeID) -> Optional[pd.DataFrame]:
        """Return this run's stubbed package frame."""
        return _frame(session, midpoint=midpoint, delta=delta)

    return OptionTimeseriesSource(
        start="2020-01-01",
        end="2020-01-31",
        frame_loader=loader,
        options_cache=options,
        position_cache=position,
    )


def test_7_5_overlapping_timeseries_runs_are_isolated() -> None:
    """Same TradeID/date, different stubbed frames — BMD/sources do not mix."""
    trade_id = TradeID("&L:AAA20200619C100")
    session = pd.Timestamp("2020-01-02")
    source_a = _timeseries(session, midpoint=1.25, delta=0.40)
    source_b = _timeseries(session, midpoint=9.75, delta=0.10)
    run_a = BacktestMarketData(
        _equity(),
        price_series=EquityPriceSeries.SPOT,
        option_source=source_a,
    )
    run_b = BacktestMarketData(
        _equity(),
        price_series=EquityPriceSeries.SPOT,
        option_source=source_b,
    )

    snap_a = run_a.get_at_time(trade_id, session)
    snap_b = run_b.get_at_time(trade_id, session)
    assert isinstance(snap_a, AtTimePosition)
    assert isinstance(snap_b, AtTimePosition)
    ## Vendor per-share mid/delta scaled ×100 at OptionTimeseriesSource.
    assert snap_a.close == pytest.approx(125.0)
    assert snap_b.close == pytest.approx(975.0)
    assert snap_a.delta == pytest.approx(40.0)
    assert snap_b.delta == pytest.approx(10.0)
    assert run_a.close(trade_id, session) == pytest.approx(125.0)
    assert run_b.close(trade_id, session) == pytest.approx(975.0)

    again = run_a.get_at_time(trade_id, session)
    assert again is snap_a
    assert again.close == pytest.approx(125.0)
    assert source_a.load_count == 1
    assert source_b.load_count == 1
    assert source_a.at_time_count == 1
    assert source_b.at_time_count == 1


def test_7_5_shared_position_cache_would_collide() -> None:
    """Document hazard: one shared position MemoryCache lets the first write win.

    Isolation requires per-run position caches (or accepting shared disk as a
    deliberate cross-run store). BMD AtTime caches alone cannot fix a shared
    source-level position map.
    """
    trade_id = TradeID("&L:AAA20200619C100")
    session = pd.Timestamp("2020-01-02")
    shared_position = MemoryCache(name="shared_position")

    def loader_a(_tid: TradeID) -> Optional[pd.DataFrame]:
        """Run A stub frame."""
        return _frame(session, midpoint=1.25, delta=0.40)

    def loader_b(_tid: TradeID) -> Optional[pd.DataFrame]:
        """Run B stub frame — never used if A already filled shared cache."""
        return _frame(session, midpoint=9.75, delta=0.10)

    source_a = OptionTimeseriesSource(
        start="2020-01-01",
        end="2020-01-31",
        frame_loader=loader_a,
        options_cache=MemoryCache(name="opt_a"),
        position_cache=shared_position,
    )
    source_b = OptionTimeseriesSource(
        start="2020-01-01",
        end="2020-01-31",
        frame_loader=loader_b,
        options_cache=MemoryCache(name="opt_b"),
        position_cache=shared_position,
    )
    assert source_a.load(trade_id) is True
    assert source_b.load(trade_id) is True
    ## B hits the shared key; loader_b never runs (load_count stays 0).
    assert source_a.load_count == 1
    assert source_b.load_count == 0
    snap_b = source_b.get_at_time(trade_id, session)
    assert snap_b is not None
    assert snap_b.close == pytest.approx(125.0)
