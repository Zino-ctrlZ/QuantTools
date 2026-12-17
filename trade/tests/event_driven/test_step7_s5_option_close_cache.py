"""Step 7 section 5: option fast close, AtTime cache, 7B two-leg fixture."""

from __future__ import annotations

import pandas as pd
import pytest

from trade.backtester_.event_driven.data import (
    BacktestMarketData,
    ScriptedEquityMarketDataSource,
    ScriptedOptionMarketDataSource,
)
from trade.backtester_.event_driven.dataclasses.timeseries import (
    AtTimeOption,
    AtTimePosition,
)
from trade.backtester_.event_driven.enums import EquityPriceSeries
from trade.backtester_.event_driven.ids import TradeID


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


def _two_leg_trade_id() -> TradeID:
    """Long 100-strike / short 110-strike call package on AAA."""
    return TradeID("&L:AAA20200619C100&S:AAA20200619C110")


def _two_leg_snapshot(trade_id: TradeID, session: pd.Timestamp) -> AtTimePosition:
    """Hand-built package AtTime matching the 7B shape (net premium + Greeks)."""
    long_leg = AtTimeOption(
        trade_id=trade_id,
        date=session,
        close=3.50,
        bid=3.40,
        ask=3.60,
        midpoint=3.50,
        use_price="close",
        opttick="AAA20200619C100",
        side="L",
        strike=100.0,
        expiry=pd.Timestamp("2020-06-19"),
        delta=0.55,
        gamma=0.02,
        vega=0.10,
        theta=-0.04,
    )
    short_leg = AtTimeOption(
        trade_id=trade_id,
        date=session,
        close=1.50,
        bid=1.40,
        ask=1.60,
        midpoint=1.50,
        use_price="close",
        opttick="AAA20200619C110",
        side="S",
        strike=110.0,
        expiry=pd.Timestamp("2020-06-19"),
        delta=0.25,
        gamma=0.015,
        vega=0.08,
        theta=-0.03,
    )
    return AtTimePosition(
        trade_id=trade_id,
        date=session,
        close=2.00,
        bid=1.90,
        ask=2.10,
        midpoint=2.00,
        use_price="close",
        delta=0.30,
        gamma=0.005,
        vega=0.02,
        theta=-0.01,
        spot=105.0,
        chain_spot=104.5,
        legs=(long_leg, short_leg),
    )


def test_7b_two_leg_snapshot_and_at_time_cache_hit() -> None:
    """7B: net premium/Greeks/legs match; second get_at_time is a cache hit."""
    trade_id = _two_leg_trade_id()
    session = pd.Timestamp("2020-01-02")
    expected = _two_leg_snapshot(trade_id, session)
    option = ScriptedOptionMarketDataSource({str(trade_id): {session: expected}})
    bmd = BacktestMarketData(
        _equity_source(),
        price_series=EquityPriceSeries.SPOT,
        option_source=option,
    )

    first = bmd.get_at_time(trade_id, session)
    assert isinstance(first, AtTimePosition)
    assert first.close == 2.00
    assert first.delta == 0.30
    assert first.spot == 105.0
    assert first.chain_spot == 104.5
    assert first.get_spread() == pytest.approx(0.20)
    assert len(first.legs) == 2
    assert first.legs[0].strike == 100.0
    assert first.legs[1].strike == 110.0
    assert first.legs[0].expiry == pd.Timestamp("2020-06-19")
    assert bmd.close(trade_id, session) == first.close
    assert option.load_count == 1
    assert option.at_time_count == 1
    assert option.close_count == 0

    second = bmd.get_at_time(str(trade_id), session)
    assert second is first
    assert option.load_count == 1
    assert option.at_time_count == 1


def test_7b_fast_close_does_not_require_at_time_load() -> None:
    """7B: close uses source.close / BMD close cache without get_at_time load."""
    trade_id = _two_leg_trade_id()
    session = pd.Timestamp("2020-01-02")
    option = ScriptedOptionMarketDataSource(
        {str(trade_id): {session: _two_leg_snapshot(trade_id, session)}}
    )
    bmd = BacktestMarketData(
        _equity_source(),
        price_series=EquityPriceSeries.SPOT,
        option_source=option,
    )

    assert bmd.close(trade_id, session) == 2.00
    assert option.close_count == 1
    assert option.load_count == 1
    assert option.at_time_count == 0
    assert bmd.close(trade_id, session) == 2.00
    assert option.close_count == 1
    assert option.load_count == 1
    assert option.at_time_count == 0


def test_7b_missing_leg_or_date_is_none() -> None:
    """7B: missing package/date makes executable data unavailable."""
    trade_id = _two_leg_trade_id()
    session = pd.Timestamp("2020-01-02")
    option = ScriptedOptionMarketDataSource(
        {str(trade_id): {session: _two_leg_snapshot(trade_id, session)}}
    )
    bmd = BacktestMarketData(
        _equity_source(),
        price_series=EquityPriceSeries.SPOT,
        option_source=option,
    )

    other = TradeID("&L:AAA20200619C100")
    assert bmd.get_at_time(other, session) is None
    assert bmd.close(trade_id, pd.Timestamp("2020-01-03")) is None
