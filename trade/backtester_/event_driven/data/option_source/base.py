"""Abstract option package market-data source.

``OptionMarketDataSource`` narrows ``BaseMarketDataSource`` to ``TradeID``
keys. Concrete sources implement ``load`` and ``get_at_time``; the default
``close`` reads ``AtTimePosition.close`` after a full snapshot (real
adapters override with a cheaper row path).

Core Classes:
    OptionMarketDataSource: Option key narrowing; default close via AtTime.
"""

from __future__ import annotations

from abc import abstractmethod
from typing import Optional

import pandas as pd

from trade.backtester_.event_driven.data.base import BaseMarketDataSource
from trade.backtester_.event_driven.dataclasses.timeseries import AtTimePosition
from trade.backtester_.event_driven.ids import TradeID


class OptionMarketDataSource(BaseMarketDataSource):
    """Option package source: ``TradeID`` keys on the shared session APIs."""

    @abstractmethod
    def load(self, trade_id: TradeID) -> bool:
        """Ensure the package dataset for ``trade_id`` is available on this source.

        First call for a package materializes the run-owned dataset (frames for a
        real adapter; a session map for the scripted source). Later calls are
        cheap cache hits. Session lookups must call ``load`` before reading.

        Args:
            trade_id: Non-equity instrument id.

        Returns:
            True when package data is available (may still miss a given date);
            False when the package cannot be loaded.
        """

    @abstractmethod
    def get_at_time(
        self,
        trade_id: TradeID,
        date: pd.Timestamp,
    ) -> Optional[AtTimePosition]:
        """Return the package snapshot for ``trade_id`` on ``date``, or None.

        Args:
            trade_id: Non-equity instrument id.
            date: Exact session date (no carry-forward).

        Returns:
            Frozen ``AtTimePosition``, or None when the package/date is missing.
        """

    def close(
        self,
        trade_id: TradeID,
        date: pd.Timestamp,
    ) -> Optional[float]:
        """Return net package close without requiring callers to open AtTime.

        Default implementation loads AtTime and reads ``close``. Concrete
        sources may override with a cheaper row read after ``load``.

        Args:
            trade_id: Non-equity instrument id.
            date: Exact session date.

        Returns:
            Net close in per-contract dollars (after source scaling), or None.
        """
        snap = self.get_at_time(trade_id, date)
        if snap is None:
            return None
        return float(snap.close)
