"""Step 7 section 7.3: OptionTimeseriesSource maps package frames to AtTime."""

from __future__ import annotations

from typing import Optional

import pandas as pd
import pytest

from trade.backtester_.event_driven.data.cache import MemoryCache
from trade.backtester_.event_driven.data.option_source import OptionTimeseriesSource
from trade.backtester_.event_driven.ids import TradeID


def _memory_pair() -> tuple[MemoryCache, MemoryCache]:
    """Isolated in-memory options + position caches."""
    return MemoryCache(name="options"), MemoryCache(name="position")


def _net_frame(session: pd.Timestamp) -> pd.DataFrame:
    """Net package row shaped like load_position_data_new output."""
    return pd.DataFrame(
        {
            "Midpoint": [2.50],
            "Closebid": [2.40],
            "Closeask": [2.60],
            "Delta": [0.30],
            "Gamma": [0.01],
            "Vega": [0.05],
            "Theta": [-0.02],
            "S": [100.0],
        },
        index=[session],
    )


def test_get_at_time_maps_package_row() -> None:
    """Exact session maps Midpoint/Greeks/spot and TradeID leg meta."""
    trade_id = TradeID("&L:AAA20200619C100&S:AAA20200619C110")
    session = pd.Timestamp("2020-01-02")
    options, position = _memory_pair()

    def loader(tid: TradeID) -> Optional[pd.DataFrame]:
        """Return a fixed net package frame."""
        assert tid is trade_id or str(tid) == str(trade_id)
        return _net_frame(session)

    source = OptionTimeseriesSource(
        start="2020-01-01",
        end="2020-01-31",
        frame_loader=loader,
        options_cache=options,
        position_cache=position,
    )
    snap = source.get_at_time(trade_id, session)
    assert snap is not None
    ## Vendor row is per-share; source stamps per-contract (×100). Spot unscaled.
    assert snap.close == pytest.approx(250.0)
    assert snap.midpoint == pytest.approx(250.0)
    assert snap.use_price == "midpoint"
    assert snap.get_price() == pytest.approx(250.0)
    assert snap.bid == pytest.approx(240.0)
    assert snap.ask == pytest.approx(260.0)
    assert snap.delta == pytest.approx(30.0)
    assert snap.gamma == pytest.approx(1.0)
    assert snap.vega == pytest.approx(5.0)
    assert snap.theta == pytest.approx(-2.0)
    assert snap.spot == pytest.approx(100.0)
    assert len(snap.legs) == 2
    assert snap.legs[0].opttick == "AAA20200619C100"
    assert snap.legs[0].side == "L"
    assert snap.legs[0].strike == pytest.approx(100.0)
    assert snap.legs[0].expiry == pd.Timestamp("2020-06-19")
    assert snap.legs[1].opttick == "AAA20200619C110"
    assert snap.legs[1].side == "S"
    assert snap.legs[1].strike == pytest.approx(110.0)
    assert source.at_time_count == 1
    assert source.load_count == 1


def test_get_at_time_miss_date_returns_none() -> None:
    """Missing exact session returns None (no carry-forward)."""
    trade_id = TradeID("&L:AAA20200619C100")
    session = pd.Timestamp("2020-01-02")
    options, position = _memory_pair()

    source = OptionTimeseriesSource(
        start="2020-01-01",
        end="2020-01-31",
        frame_loader=lambda _tid: _net_frame(session),
        options_cache=options,
        position_cache=position,
    )
    assert source.get_at_time(trade_id, pd.Timestamp("2020-01-03")) is None


def test_get_at_time_uses_leg_cache_quotes_when_present() -> None:
    """Leg frames in options cache supply per-leg premium and Greeks."""
    trade_id = TradeID("&L:AAA20200619C100")
    session = pd.Timestamp("2020-01-02")
    options, position = _memory_pair()
    options["AAA20200619C100"] = pd.DataFrame(
        {
            "Midpoint": [3.25],
            "Closebid": [3.10],
            "Closeask": [3.40],
            "Delta": [0.55],
        },
        index=[session],
    )

    source = OptionTimeseriesSource(
        start="2020-01-01",
        end="2020-01-31",
        frame_loader=lambda _tid: _net_frame(session),
        options_cache=options,
        position_cache=position,
    )
    snap = source.get_at_time(trade_id, session)
    assert snap is not None
    assert len(snap.legs) == 1
    assert snap.legs[0].close == pytest.approx(325.0)
    assert snap.legs[0].delta == pytest.approx(55.0)
    assert snap.legs[0].bid == pytest.approx(310.0)
