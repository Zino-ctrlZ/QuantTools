"""Shared base for run-owned equity and option market-data sources.

Comment density: domain policy

Every product source (equity ticker frames, option package frames) is a
``BaseMarketDataSource``. Shared session contract: ``load``, ``get_at_time``,
and ``close``. Product ABCs narrow the key type (ticker vs ``TradeID``) and
add product-only methods (e.g. equity ``split_factor``).

Core Classes:
    BaseMarketDataSource: Abstract load / AtTime / close for any product source.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Optional

import pandas as pd

from trade.backtester_.event_driven.dataclasses.timeseries import AtTimeBase


class BaseMarketDataSource(ABC):
    """Run-owned market data provider (equity or option).

    ``key`` is product-specific: equity sources take a ticker string; option
    sources take a ``TradeID``. Subclasses redeclare with the concrete key type.
    """

    @abstractmethod
    def load(self, key: Any) -> bool:
        """Ensure the dataset for ``key`` is available on this source.

        First call materializes the run-owned series/frame/map. Later calls are
        cache hits. Session lookups must call ``load`` before reading.

        Args:
            key: Product key (ticker or ``TradeID``).

        Returns:
            True when data is available (may still miss a given date); False
            when the instrument cannot be loaded.
        """

    @abstractmethod
    def get_at_time(self, key: Any, date: pd.Timestamp) -> Optional[AtTimeBase]:
        """Return the session snapshot for ``key`` on ``date``, or None.

        Args:
            key: Product key (ticker or ``TradeID``).
            date: Exact session date (no carry-forward).

        Returns:
            Frozen AtTime subclass, or None when the instrument/date is missing.
        """

    @abstractmethod
    def close(self, key: Any, date: pd.Timestamp) -> Optional[float]:
        """Return the session close for ``key`` on ``date``, or None.

        Prefer this over ``get_at_time`` when only the price is needed.

        Args:
            key: Product key (ticker or ``TradeID``).
            date: Exact session date (no carry-forward).

        Returns:
            Close price (or package net close), or None when unavailable.
        """
