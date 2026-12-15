"""Strategy bar view: calendar and bar indices for signals.

Fills and marks read prices from ``BacktestMarketData``. This module only
builds the trading calendar and answers “does this strategy have a bar today?”
It does not supply fill or mark prices.

Core Classes:
    MarketData: Calendar and bar-index lookups keyed by strategy.

Core Functions:
    load_strategy_bars: Build ``MarketData`` from strategy ``_index`` / ``_dates_map``.
"""

from __future__ import annotations

from typing import Mapping, Optional

import pandas as pd

from trade.backtester_._strategy import StrategyBase
from trade.backtester_.event_driven.ids import StrategyKey
from trade.helpers.Logging import setup_logger

logger = setup_logger(__name__)


class MarketData:
    """Read-only calendar and bar indices for the run.

    Strategy closes used to live here for Step 1 fills. Prices now come from
    ``BacktestMarketData``; this object only times signals and syncs bar indices.
    """

    def __init__(
        self,
        indexes: Mapping[StrategyKey, pd.DatetimeIndex],
        dates_maps: Mapping[StrategyKey, Mapping[pd.Timestamp, int]],
        calendar: pd.DatetimeIndex,
    ) -> None:
        """Store strategy bar timing views.

        Args:
            indexes: Strategy key → datetime index.
            dates_maps: Strategy key → timestamp → bar index.
            calendar: Union of all strategy dates (trimmed).
        """
        self._indexes = dict(indexes)
        self._dates_maps = dict(dates_maps)
        self.calendar = pd.DatetimeIndex(calendar)

    def bar_index(self, key: StrategyKey, ts: pd.Timestamp) -> Optional[int]:
        """Return the bar index for ``key`` on ``ts``, or None when missing."""
        key = StrategyKey(key)
        return self._dates_maps[key].get(ts)


def load_strategy_bars(
    strategies: Mapping[StrategyKey, StrategyBase],
    *,
    start_date: Optional[pd.Timestamp] = None,
) -> MarketData:
    """Build ``MarketData`` from strategy ``_index`` / ``_dates_map``.

    Call once at the start of a run. The engine then uses the returned
    ``MarketData`` for the calendar and per-strategy bar indices.

    Args:
        strategies: Keyed strategy instances.
        start_date: Optional trim for the union calendar.

    Returns:
        Read-only bar timing for the run.

    Raises:
        ValueError: If no dates remain after trimming.
    """
    indexes = {}
    dates_maps = {}
    calendar = pd.DatetimeIndex([])
    for key, strategy in strategies.items():
        key = StrategyKey(key)
        indexes[key] = strategy._index
        dates_maps[key] = strategy._dates_map
        calendar = calendar.union(strategy._index)
    if start_date is not None:
        calendar = calendar[calendar >= start_date]
    if calendar.empty:
        raise ValueError(f"No trading dates on or after start date {start_date}")
    logger.info(
        "load_strategy_bars keys=%s days=%s first=%s last=%s",
        len(strategies),
        len(calendar),
        calendar[0].date() if len(calendar) else None,
        calendar[-1].date() if len(calendar) else None,
    )
    return MarketData(indexes, dates_maps, calendar)
