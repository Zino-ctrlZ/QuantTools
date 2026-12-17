"""Step 7 section 2: TradeID intern, close(TradeID), get_at_time for equity."""

from __future__ import annotations

import pandas as pd

from trade.backtester_.event_driven.data import BacktestMarketData, ScriptedEquityMarketDataSource
from trade.backtester_.event_driven.dataclasses.timeseries import AtTimeEquity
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


def test_s2_close_accepts_trade_id_and_ticker_shim() -> None:
    """Bare ticker and equity TradeID resolve to the same fast close."""
    source = ScriptedEquityMarketDataSource(_equity_frames())
    bmd = BacktestMarketData(source, price_series=EquityPriceSeries.SPOT)
    session = pd.Timestamp("2020-01-02")
    tid = TradeID.for_equity("AAA")

    assert bmd.close("AAA", session) == 100.0
    assert bmd.close(tid, session) == 100.0
    assert bmd.close(str(tid), session) == 100.0


def test_s2_get_at_time_equity_and_matches_close() -> None:
    """get_at_time builds AtTimeEquity; close stays the fast path value."""
    source = ScriptedEquityMarketDataSource(_equity_frames())
    bmd = BacktestMarketData(source, price_series=EquityPriceSeries.SPOT)
    session = pd.Timestamp("2020-01-03")
    tid = TradeID.for_equity("AAA")

    snap = bmd.get_at_time(tid, session)
    assert isinstance(snap, AtTimeEquity)
    assert snap.close == 101.0
    assert bmd.close(tid, session) == snap.close
    assert snap.chain_spot == 202.0


def test_s2_trade_id_strings_are_interned() -> None:
    """Same id string yields one TradeID instance process-wide."""
    raw = str(TradeID.for_equity("AAA"))
    first = TradeID(raw)
    second = TradeID(raw)
    from_ticker = TradeID.for_equity("AAA")
    via_bmd = BacktestMarketData(
        ScriptedEquityMarketDataSource(_equity_frames()),
        price_series=EquityPriceSeries.SPOT,
    ).resolve_trade_id("AAA")
    assert first is second
    assert from_ticker is first
    assert via_bmd is first
    assert first.is_equity is True
    assert first.equity_ticker == "AAA"


def test_s2_get_at_time_is_cached() -> None:
    """Second get_at_time returns the same snapshot object."""
    source = ScriptedEquityMarketDataSource(_equity_frames())
    bmd = BacktestMarketData(source, price_series=EquityPriceSeries.SPOT)
    session = pd.Timestamp("2020-01-02")
    tid = TradeID.for_equity("AAA")

    first = bmd.get_at_time(tid, session)
    second = bmd.get_at_time(str(tid), session)
    assert first is second


def test_s2_option_trade_id_close_and_at_time_are_none() -> None:
    """Option packages are unavailable until the option source ships."""
    source = ScriptedEquityMarketDataSource(_equity_frames())
    bmd = BacktestMarketData(source, price_series=EquityPriceSeries.SPOT)
    session = pd.Timestamp("2020-01-02")
    ## Synthetic one-leg option-shaped id (not EQ:).
    option_id = TradeID("&L:AAA20200117C100")

    assert option_id.is_equity is False
    assert option_id.equity_ticker is None
    assert bmd.close(option_id, session) is None
    assert bmd.get_at_time(option_id, session) is None
