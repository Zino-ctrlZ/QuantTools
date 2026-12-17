"""Step 7 section 6: overlapping run isolation (7C) plus scripted-path gate."""

from __future__ import annotations

import pandas as pd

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


def _equity() -> ScriptedEquityMarketDataSource:
    """Shared equity fixture for two overlapping BMD runs."""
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


def _package(
    trade_id: TradeID,
    session: pd.Timestamp,
    *,
    close: float,
    delta: float,
) -> AtTimePosition:
    """Build a one-leg package snapshot with distinct close/delta per fixture."""
    leg = AtTimeOption(
        trade_id=trade_id,
        date=session,
        close=close,
        use_price="close",
        opttick="AAA20200619C100",
        side="L",
        strike=100.0,
        expiry=pd.Timestamp("2020-06-19"),
        delta=delta,
    )
    return AtTimePosition(
        trade_id=trade_id,
        date=session,
        close=close,
        use_price="close",
        delta=delta,
        spot=100.0,
        chain_spot=100.0,
        legs=(leg,),
    )


def test_7c_overlapping_runs_are_isolated() -> None:
    """7C: same TradeID/date, different scripted values, no cross-talk."""
    trade_id = TradeID("&L:AAA20200619C100")
    session = pd.Timestamp("2020-01-02")
    option_a = ScriptedOptionMarketDataSource(
        {str(trade_id): {session: _package(trade_id, session, close=1.25, delta=0.40)}}
    )
    option_b = ScriptedOptionMarketDataSource(
        {str(trade_id): {session: _package(trade_id, session, close=9.75, delta=0.10)}}
    )
    run_a = BacktestMarketData(
        _equity(),
        price_series=EquityPriceSeries.SPOT,
        option_source=option_a,
    )
    run_b = BacktestMarketData(
        _equity(),
        price_series=EquityPriceSeries.SPOT,
        option_source=option_b,
    )

    snap_a = run_a.get_at_time(trade_id, session)
    snap_b = run_b.get_at_time(trade_id, session)
    assert snap_a is not None and snap_b is not None
    assert snap_a.close == 1.25
    assert snap_b.close == 9.75
    assert snap_a.delta == 0.40
    assert snap_b.delta == 0.10
    assert run_a.close(trade_id, session) == 1.25
    assert run_b.close(trade_id, session) == 9.75

    ## Repeat first fixture: still the A values (B did not poison A).
    again = run_a.get_at_time(trade_id, session)
    assert again is snap_a
    assert again.close == 1.25
    assert option_a.load_count == 1
    assert option_b.load_count == 1


def test_7c_caches_are_per_backtest_market_data_instance() -> None:
    """7C: AtTime / option-close caches live on each BMD, not on TradeID interning."""
    trade_id = TradeID("&L:AAA20200619C100")
    session = pd.Timestamp("2020-01-02")
    option_a = ScriptedOptionMarketDataSource(
        {str(trade_id): {session: _package(trade_id, session, close=1.25, delta=0.40)}}
    )
    option_b = ScriptedOptionMarketDataSource(
        {str(trade_id): {session: _package(trade_id, session, close=9.75, delta=0.10)}}
    )
    run_a = BacktestMarketData(
        _equity(),
        price_series=EquityPriceSeries.SPOT,
        option_source=option_a,
    )
    run_b = BacktestMarketData(
        _equity(),
        price_series=EquityPriceSeries.SPOT,
        option_source=option_b,
    )

    assert run_a.get_at_time(trade_id, session) is not run_b.get_at_time(trade_id, session)
    ## Same interned TradeID string identity across runs is fine; caches must differ.
    assert run_a.resolve_trade_id(trade_id) is run_b.resolve_trade_id(trade_id)
