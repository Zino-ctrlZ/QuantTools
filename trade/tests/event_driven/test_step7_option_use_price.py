"""OptionUsePrice: source close / AtTime.get_price / EngineConfig default."""

from __future__ import annotations

from typing import Optional

import pandas as pd
import pytest

from trade.backtester_.event_driven.config import EngineConfig
from trade.backtester_.event_driven.data.cache import MemoryCache
from trade.backtester_.event_driven.data.option_source import OptionTimeseriesSource
from trade.backtester_.event_driven.enums import OptionUsePrice
from trade.backtester_.event_driven.ids import TradeID


def _memory_pair() -> tuple[MemoryCache, MemoryCache]:
    """Isolated in-memory options + position caches."""
    return MemoryCache(name="options"), MemoryCache(name="position")


def _net_frame(session: pd.Timestamp) -> pd.DataFrame:
    """Net package row with distinct mid / bid / ask."""
    return pd.DataFrame(
        {
            "Midpoint": [2.50],
            "Closebid": [2.40],
            "Closeask": [2.60],
            "Delta": [0.30],
            "S": [100.0],
        },
        index=[session],
    )


def _source(use_price: OptionUsePrice, session: pd.Timestamp) -> OptionTimeseriesSource:
    """OptionTimeseriesSource with injected frame and quote policy."""
    options, position = _memory_pair()

    def loader(_tid: TradeID) -> Optional[pd.DataFrame]:
        """Return a fixed net package frame."""
        return _net_frame(session)

    return OptionTimeseriesSource(
        start="2020-01-01",
        end="2020-01-31",
        use_price=use_price,
        frame_loader=loader,
        options_cache=options,
        position_cache=position,
    )


def test_engine_config_default_option_use_price_is_midpoint() -> None:
    """EngineConfig defaults option_use_price to midpoint (legacy)."""
    cfg = EngineConfig(initial_cash=100_000.0, trade_size=1_000.0)
    assert cfg.option_use_price is OptionUsePrice.MIDPOINT


def test_close_and_get_price_follow_use_price() -> None:
    """Fast close and AtTime.get_price agree for mid / bid / ask."""
    trade_id = TradeID("&L:AAA20200619C100")
    session = pd.Timestamp("2020-01-02")

    ## Vendor premiums ×100 → per-contract dollars.
    mid = _source(OptionUsePrice.MIDPOINT, session)
    assert mid.close(trade_id, session) == pytest.approx(250.0)
    snap_mid = mid.get_at_time(trade_id, session)
    assert snap_mid is not None
    assert snap_mid.close == pytest.approx(250.0)
    assert snap_mid.midpoint == pytest.approx(250.0)
    assert snap_mid.use_price == "midpoint"
    assert snap_mid.get_price() == pytest.approx(250.0)
    assert snap_mid.get_price() == mid.close(trade_id, session)

    bid = _source(OptionUsePrice.BID, session)
    assert bid.close(trade_id, session) == pytest.approx(240.0)
    snap_bid = bid.get_at_time(trade_id, session)
    assert snap_bid is not None
    assert snap_bid.use_price == "bid"
    assert snap_bid.close == pytest.approx(250.0)
    assert snap_bid.get_price() == pytest.approx(240.0)

    ask = _source(OptionUsePrice.ASK, session)
    assert ask.close(trade_id, session) == pytest.approx(260.0)
    snap_ask = ask.get_at_time(trade_id, session)
    assert snap_ask is not None
    assert snap_ask.get_price() == pytest.approx(260.0)
