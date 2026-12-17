"""Step 7 section 4: option AtTime types, scripted source, lazy attach (7A)."""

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


def _option_trade_id() -> TradeID:
    """One-leg long call package on AAA."""
    return TradeID("&L:AAA20200619C100")


def _option_snapshot(trade_id: TradeID, session: pd.Timestamp) -> AtTimePosition:
    """Hand-built package AtTime for the scripted source."""
    leg = AtTimeOption(
        trade_id=trade_id,
        date=session,
        close=2.50,
        bid=2.40,
        ask=2.60,
        midpoint=2.50,
        use_price="close",
        opttick="AAA20200619C100",
        side="L",
        strike=100.0,
        expiry=pd.Timestamp("2020-06-19"),
        delta=0.45,
    )
    return AtTimePosition(
        trade_id=trade_id,
        date=session,
        close=2.50,
        bid=2.40,
        ask=2.60,
        midpoint=2.50,
        use_price="close",
        delta=0.45,
        spot=100.0,
        chain_spot=100.0,
        legs=(leg,),
    )


def test_7a_stock_only_option_id_is_none() -> None:
    """7A: default option source is lazy; unknown package stays None."""
    from trade.backtester_.event_driven.data.option_source import OptionTimeseriesSource

    bmd = BacktestMarketData(_equity_source(), price_series=EquityPriceSeries.SPOT)
    session = pd.Timestamp("2020-01-02")
    opt = _option_trade_id()

    assert isinstance(bmd.option_source, OptionTimeseriesSource)
    assert bmd.option_source.load_count == 0
    assert bmd.close(TradeID.for_equity("AAA"), session) == 100.0
    ## No start/end → real load fails softly; prices stay None (still lazy until ask).
    assert bmd.close(opt, session) is None
    assert bmd.get_at_time(opt, session) is None
    assert bmd.option_source.close_count >= 1
    assert bmd.option_source.at_time_count >= 1
    assert str(opt) in bmd.option_source.touched_ids


def test_7a_option_source_lazy_until_first_ask() -> None:
    """7A: attached scripted source is not touched until first option ask."""
    trade_id = _option_trade_id()
    session = pd.Timestamp("2020-01-02")
    option = ScriptedOptionMarketDataSource(
        {str(trade_id): {session: _option_snapshot(trade_id, session)}}
    )
    bmd = BacktestMarketData(
        _equity_source(),
        price_series=EquityPriceSeries.SPOT,
        option_source=option,
    )

    assert option.load_count == 0
    assert option.at_time_count == 0
    assert bmd.close(TradeID.for_equity("AAA"), session) == 100.0
    assert option.load_count == 0
    assert option.at_time_count == 0

    snap = bmd.get_at_time(trade_id, session)
    assert isinstance(snap, AtTimePosition)
    assert snap.close == 2.50
    assert option.load_count == 1
    assert option.at_time_count == 1
    assert bmd.close(trade_id, session) == 2.50
    ## Close reuses warm AtTime / option close cache; no extra dataset or AtTime load.
    assert option.load_count == 1
    assert option.at_time_count == 1
    assert option.close_count == 0
