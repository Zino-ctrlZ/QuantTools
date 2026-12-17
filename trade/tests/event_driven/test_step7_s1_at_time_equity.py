"""Step 7 section 1: equity AtTime from the existing scripted equity source."""

from __future__ import annotations

import pandas as pd
import pytest

from trade.backtester_.event_driven.data import BacktestMarketData, ScriptedEquityMarketDataSource
from trade.backtester_.event_driven.dataclasses.timeseries import AtTimeBase, AtTimeEquity
from trade.backtester_.event_driven.enums import EquityPriceSeries
from trade.backtester_.event_driven.ids import TradeID


def _equity_frames() -> dict[str, pd.DataFrame]:
    """Scripted AAA with distinct spot and chain_spot prints."""
    idx = pd.to_datetime(["2020-01-02", "2020-01-03"])
    return {
        "AAA": pd.DataFrame(
            {
                "spot": [100.0, 101.0],
                "chain_spot": [200.0, 202.0],
                "split_factor": [1.0, 1.0],
            },
            index=idx,
        )
    }


def test_s1_equity_at_time_from_scripted_source() -> None:
    """Equity AtTime uses the run series close and carries spot / chain_spot."""
    source = ScriptedEquityMarketDataSource(_equity_frames())
    bmd = BacktestMarketData(source, price_series=EquityPriceSeries.SPOT)
    session = pd.Timestamp("2020-01-02")

    snap = bmd.equity_at_time("aaa", session)
    assert snap is not None
    assert isinstance(snap, AtTimeEquity)
    assert isinstance(snap, AtTimeBase)
    assert snap.trade_id == TradeID.for_equity("AAA")
    assert snap.date == session.normalize()
    assert snap.close == 100.0
    assert snap.get_price() == 100.0
    assert snap.price_series is EquityPriceSeries.SPOT
    assert snap.spot == 100.0
    assert snap.chain_spot == 200.0
    assert snap.get_spread() == 0.0


def test_s1_equity_at_time_matches_close_cache() -> None:
    """AtTime close matches ``close(ticker, date)`` for the configured series."""
    source = ScriptedEquityMarketDataSource(_equity_frames())
    bmd = BacktestMarketData(source, price_series=EquityPriceSeries.SPOT)
    session = pd.Timestamp("2020-01-03")

    assert bmd.close("AAA", session) == 101.0
    snap = bmd.equity_at_time("AAA", session)
    assert snap is not None
    assert snap.close == 101.0


def test_s1_equity_at_time_missing_date_returns_none() -> None:
    """Exact-date miss returns None (no carry-forward)."""
    source = ScriptedEquityMarketDataSource(_equity_frames())
    bmd = BacktestMarketData(source, price_series=EquityPriceSeries.SPOT)

    assert bmd.equity_at_time("AAA", pd.Timestamp("2020-01-10")) is None


def test_s1_get_price_rejects_missing_bid() -> None:
    """Equity snapshots without a bid cannot select use_price=bid."""
    snap = AtTimeEquity(
        trade_id=TradeID.for_equity("AAA"),
        date=pd.Timestamp("2020-01-02"),
        close=10.0,
        use_price="bid",
        price_series=EquityPriceSeries.SPOT,
    )
    with pytest.raises(ValueError, match="bid"):
        snap.get_price()
