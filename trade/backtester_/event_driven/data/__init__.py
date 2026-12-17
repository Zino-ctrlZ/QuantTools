"""Run-owned market data for fills, marks, and option package lookups.

``load_strategy_bars`` still owns the calendar and bar indices for signals.
This package owns equity and option prices by instrument id and date. Shared
option/position DataFrames go through ``data.cache`` (disk by default).

Core Classes:
    BaseMarketDataSource: Shared abstract load / get_at_time / close.
    EquityMarketDataSource: Equity key narrowing + split-factor.
    ScriptedEquityMarketDataSource: In-memory equity source for harnesses.
    EquityTimeseriesSource: Adapter over ``MarketTimeseries``.
    OptionMarketDataSource: Abstract option package load + session lookups.
    ScriptedOptionMarketDataSource: In-memory option snapshots for harnesses.
    OptionTimeseriesSource: Real option adapter (registry disk caches).
    CONTRACT_MULTIPLIER: Equity-option size (100); applied on close / AtTime.
    CacheRegistry: Central get/create/describe for named caches.
    BacktestMarketData: Run-owned facade; builds equity + option sources by default.
"""

from trade.backtester_.event_driven.data.backtest_market_data import BacktestMarketData
from trade.backtester_.event_driven.data.base import BaseMarketDataSource
from trade.backtester_.event_driven.data.cache import (
    AT_TIME,
    EQUITY_CLOSE,
    EQUITY_SPLIT,
    EQUITY_TIMESERIES,
    OPTION_CLOSE,
    POSITION_DATA,
    PROCESSED_OPTION_DATA,
    CacheBackend,
    CacheRegistry,
    CacheSpec,
    MemoryCache,
    get_registry,
)
from trade.backtester_.event_driven.data.option_source import (
    CONTRACT_MULTIPLIER,
    OptionMarketDataSource,
    OptionTimeseriesSource,
    ScriptedOptionMarketDataSource,
)
from trade.backtester_.event_driven.data.equity_source import (
    EquityMarketDataSource,
    EquityTimeseriesSource,
    ScriptedEquityMarketDataSource,
)

__all__ = [
    "AT_TIME",
    "BacktestMarketData",
    "BaseMarketDataSource",
    "CONTRACT_MULTIPLIER",
    "CacheBackend",
    "CacheRegistry",
    "CacheSpec",
    "EQUITY_CLOSE",
    "EQUITY_SPLIT",
    "EQUITY_TIMESERIES",
    "EquityMarketDataSource",
    "EquityTimeseriesSource",
    "MemoryCache",
    "OPTION_CLOSE",
    "OptionMarketDataSource",
    "OptionTimeseriesSource",
    "POSITION_DATA",
    "PROCESSED_OPTION_DATA",
    "ScriptedEquityMarketDataSource",
    "ScriptedOptionMarketDataSource",
    "get_registry",
]
