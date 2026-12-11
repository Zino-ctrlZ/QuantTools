"""Read-only market data for the Step 1 stock path.

Step 1 loads closes from the strategies once before the calendar so case A
can fill at the close. That is a temporary stand-in. The long-term design
loads fill/mark data when an order needs it (lazy path closer to
``EventDriven.riskmanager.market_timeseries``), not as a full loop cache up
front. Do not treat ``StrategyBarsLoader`` as the final data architecture.

Core Classes:
    MarketData: Close, bar index, and calendar lookups.
    StrategyBarsLoader: Builds MarketData from strategy numpy views (Step 1 only).
"""

from __future__ import annotations

from typing import Mapping, Optional

import pandas as pd

from trade.backtester_._strategy import StrategyBase
from trade.backtester_.event_driven.ids import StrategyKey
from trade.helpers.Logging import setup_logger

logger = setup_logger(__name__)


class MarketData:
    """Read-only closes and bar indices for the run."""

    def __init__(
        self,
        closes: Mapping[StrategyKey, object],
        indexes: Mapping[StrategyKey, pd.DatetimeIndex],
        dates_maps: Mapping[StrategyKey, Mapping[pd.Timestamp, int]],
        calendar: pd.DatetimeIndex,
    ) -> None:
        """Store strategy bar views.

        Args:
            closes: Strategy key → numpy close array.
            indexes: Strategy key → datetime index.
            dates_maps: Strategy key → timestamp → bar index.
            calendar: Union of all strategy dates (trimmed).
        """
        self._closes = dict(closes)
        self._indexes = dict(indexes)
        self._dates_maps = dict(dates_maps)
        self.calendar = pd.DatetimeIndex(calendar)

    def close(self, key: StrategyKey, ts: pd.Timestamp) -> Optional[float]:
        """Return the close for ``key`` on ``ts``, or None when missing."""
        key = StrategyKey(key)
        i = self.bar_index(key, ts)
        if i is None:
            return None
        return float(self._closes[key][i])

    def bar_index(self, key: StrategyKey, ts: pd.Timestamp) -> Optional[int]:
        """Return the bar index for ``key`` on ``ts``, or None when missing."""
        key = StrategyKey(key)
        return self._dates_maps[key].get(ts)


class StrategyBarsLoader:
    """Load strategy bar views once before the calendar runs."""

    @staticmethod
    def load(
        strategies: Mapping[StrategyKey, StrategyBase],
        *,
        start_date: Optional[pd.Timestamp] = None,
    ) -> MarketData:
        """Build MarketData from strategy ``_close`` / ``_index`` / ``_dates_map``.

        Args:
            strategies: Keyed strategy instances.
            start_date: Optional trim for the union calendar.

        Returns:
            Read-only market data for the run.

        Raises:
            ValueError: If no dates remain after trimming.
        """
        closes = {}
        indexes = {}
        dates_maps = {}
        calendar = pd.DatetimeIndex([])
        for key, strategy in strategies.items():
            key = StrategyKey(key)
            closes[key] = strategy._close
            indexes[key] = strategy._index
            dates_maps[key] = strategy._dates_map
            calendar = calendar.union(strategy._index)
        if start_date is not None:
            calendar = calendar[calendar >= start_date]
        if calendar.empty:
            raise ValueError(f"No trading dates on or after start date {start_date}")
        logger.info(
            "StrategyBarsLoader.load keys=%s days=%s first=%s last=%s",
            len(strategies),
            len(calendar),
            calendar[0].date() if len(calendar) else None,
            calendar[-1].date() if len(calendar) else None,
        )
        return MarketData(closes, indexes, dates_maps, calendar)
