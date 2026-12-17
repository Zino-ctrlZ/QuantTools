"""Step 7 section 7.2: OptionTimeseriesSource real package-frame load."""

from __future__ import annotations

from typing import Dict, List, Optional

import pandas as pd
import pytest

from trade.backtester_.event_driven.data.cache import MemoryCache
from trade.backtester_.event_driven.data.option_source import OptionTimeseriesSource
from trade.backtester_.event_driven.ids import TradeID


def _memory_pair() -> tuple[MemoryCache, MemoryCache]:
    """Isolated in-memory options + position caches for unit tests."""
    return MemoryCache(name="options"), MemoryCache(name="position")


def _frame() -> pd.DataFrame:
    """Minimal package frame (columns unused until 7.3 mapping)."""
    return pd.DataFrame(
        {"Midpoint": [2.50], "Delta": [0.45]},
        index=pd.to_datetime(["2020-01-02"]),
    )


def test_load_materializes_once_then_cache_hits() -> None:
    """Injected loader still works; first load once, then cache hit."""
    trade_id = TradeID("&L:AAA20200619C100")
    calls: List[str] = []
    options, position = _memory_pair()

    def loader(tid: TradeID) -> Optional[pd.DataFrame]:
        """Record each provider call and return a fixed frame."""
        calls.append(str(tid))
        return _frame()

    source = OptionTimeseriesSource(
        start="2020-01-01",
        end="2020-01-31",
        frame_loader=loader,
        options_cache=options,
        position_cache=position,
    )
    assert source.load(trade_id) is True
    assert source.load_count == 1
    assert calls == [str(trade_id)]
    assert source.load(trade_id) is True
    assert source.load_count == 1
    assert calls == [str(trade_id)]
    assert str(trade_id) in source._cache


def test_load_failure_sticks_without_retry() -> None:
    """Empty loader results stay failed; no second provider call."""
    trade_id = TradeID("&L:AAA20200619C100")
    calls: List[str] = []
    options, position = _memory_pair()

    def loader(tid: TradeID) -> Optional[pd.DataFrame]:
        """Always miss; count invocations."""
        calls.append(str(tid))
        return None

    source = OptionTimeseriesSource(
        start="2020-01-01",
        end="2020-01-31",
        frame_loader=loader,
        options_cache=options,
        position_cache=position,
    )
    assert source.load(trade_id) is False
    assert source.load_count == 0
    assert calls == [str(trade_id)]
    assert source.load(trade_id) is False
    assert calls == [str(trade_id)]
    assert str(trade_id) in source._failed


def test_default_builder_nets_legs_via_load_position_data_new(monkeypatch) -> None:
    """Default path calls load_position_data_new per leg and nets long minus short."""
    calls: List[str] = []
    session = pd.Timestamp("2020-01-02")
    options, position = _memory_pair()

    def fake_load(
        opttick: str,
        processed_option_data: Dict[str, pd.DataFrame],
        start: object,
        end: object,
    ) -> pd.DataFrame:
        """Stub real leg loader; store into the options cache like production."""
        calls.append(opttick)
        if opttick in processed_option_data:
            return processed_option_data[opttick]
        if opttick == "AAA20200619C100":
            frame = pd.DataFrame(
                {
                    "Midpoint": [2.0],
                    "Closebid": [1.9],
                    "Closeask": [2.1],
                    "Delta": [0.40],
                    "S": [100.0],
                },
                index=[session],
            )
        elif opttick == "AAA20200619C105":
            frame = pd.DataFrame(
                {
                    "Midpoint": [1.0],
                    "Closebid": [0.9],
                    "Closeask": [1.1],
                    "Delta": [0.20],
                    "S": [100.0],
                },
                index=[session],
            )
        else:
            raise AssertionError(f"unexpected opttick {opttick!r}")
        processed_option_data[opttick] = frame
        return frame

    monkeypatch.setattr(
        "trade.backtester_.event_driven.data.option_source.timeseries.load_position_data_new",
        fake_load,
    )
    trade_id = TradeID("&L:AAA20200619C100&S:AAA20200619C105")
    source = OptionTimeseriesSource(
        start="2020-01-01",
        end="2020-01-31",
        options_cache=options,
        position_cache=position,
    )
    assert source.load(trade_id) is True
    assert source.load_count == 1
    assert calls == ["AAA20200619C100", "AAA20200619C105"]
    net = source._cache[str(trade_id)]
    assert float(net.loc[session, "Midpoint"]) == 1.0
    assert float(net.loc[session, "Delta"]) == 0.20
    ## Long ask/bid 2.1/1.9; short swapped to 0.9/1.1; net spread 1.2 - 0.8 = 0.4.
    assert float(net.loc[session, "spread"]) == pytest.approx(0.4)
    ## Second load does not re-enter leg loader.
    assert source.load(trade_id) is True
    assert calls == ["AAA20200619C100", "AAA20200619C105"]
    assert "AAA20200619C100" in source._leg_cache
    assert "AAA20200619C105" in source._leg_cache


def test_default_builder_requires_window() -> None:
    """Real builder without start/end fails load (does not hang on vendor)."""
    trade_id = TradeID("&L:AAA20200619C100")
    options, position = _memory_pair()
    source = OptionTimeseriesSource(
        options_cache=options,
        position_cache=position,
    )
    assert source.load(trade_id) is False
    assert source.load_count == 0
    assert str(trade_id) in source._failed


def test_injected_caches_are_shared_across_sources() -> None:
    """Two sources given the same cache instances share leg/position stores."""
    options, position = _memory_pair()
    a = OptionTimeseriesSource(
        start="2020-01-01",
        end="2020-01-31",
        options_cache=options,
        position_cache=position,
    )
    b = OptionTimeseriesSource(
        start="2020-01-01",
        end="2020-01-31",
        options_cache=options,
        position_cache=position,
    )
    assert a._cache is b._cache is position
    assert a._leg_cache is b._leg_cache is options
