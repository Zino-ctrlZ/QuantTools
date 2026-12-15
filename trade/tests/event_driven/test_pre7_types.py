"""Pre-7 shared-type ownership and equity TradeID smoke checks."""

from __future__ import annotations

from EventDriven import types as ed_types
from trade.backtester_.event_driven import enums as ed_enums
from trade.backtester_.event_driven import ids as ed_ids


def test_eventdriven_reexports_canonical_types() -> None:
    """EventDriven.types aliases must be the event_driven classes."""
    assert ed_types.SignalID is ed_ids.SignalID
    assert ed_types.TradeID is ed_ids.TradeID
    assert ed_types.PositionEffect is ed_enums.PositionEffect
    assert ed_types.FillDirection is ed_enums.FillDirection
    assert ed_types.EventTypes is ed_enums.EventTypes
    assert ed_types.SignalTypes is ed_enums.SignalTypes


def test_trade_id_for_equity_parses() -> None:
    """Stock TradeID uses ``&L:EQ:TICKER`` and exposes equity helpers."""
    trade_id = ed_ids.TradeID.for_equity("aapl")
    assert str(trade_id) == "&L:EQ:AAPL"
    assert trade_id.is_equity is True
    assert trade_id.equity_ticker == "AAPL"
    assert trade_id.meta["L"][0]["asset"] == "equity"

    short_id = ed_ids.TradeID.for_equity("MSFT", short=True)
    assert str(short_id) == "&S:EQ:MSFT"
    assert short_id.is_equity is True


def test_helpers_parse_position_id_equity_leg() -> None:
    """EventDriven.helpers.parse_position_id understands EQ legs."""
    from EventDriven.helpers import parse_position_id

    meta, legs = parse_position_id("&L:EQ:AAPL")
    assert legs == [["L", "EQ:AAPL"]]
    assert meta["L"][0]["ticker"] == "AAPL"
