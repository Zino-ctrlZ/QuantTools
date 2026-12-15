"""Run-owned market data for fills, marks, and later corporate/option lookups.

``load_strategy_bars`` still owns the calendar and bar indices for signals.
This package owns equity (and later option) prices by ticker and date.

Core Classes:
    MarketDataSource: Abstract source of closes and split factors.
    ScriptedMarketDataSource: In-memory source for tests and parity harnesses.
    EquityTimeseriesSource: Adapter over ``MarketTimeseries``.
    BacktestMarketData: Run-owned facade; builds the equity source on init by default.
"""

from trade.backtester_.event_driven.data.backtest_market_data import BacktestMarketData
from trade.backtester_.event_driven.data.source import (
    EquityTimeseriesSource,
    MarketDataSource,
    ScriptedMarketDataSource,
)

__all__ = [
    "BacktestMarketData",
    "EquityTimeseriesSource",
    "MarketDataSource",
    "ScriptedMarketDataSource",
]
