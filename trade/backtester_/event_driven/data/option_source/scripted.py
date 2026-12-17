"""In-memory option package source for harnesses.

Construction stores the full scripted dataset. ``load`` marks a package
ready (once per id). ``get_at_time`` increments ``at_time_count``; ``close``
increments ``close_count`` and reads the premium without an AtTime count.

Core Classes:
    ScriptedOptionMarketDataSource: Snapshots keyed by trade id and date.
"""

from __future__ import annotations

from typing import Dict, Mapping, Optional, Set, Tuple

import pandas as pd

from trade.backtester_.event_driven.data.option_source.base import OptionMarketDataSource
from trade.backtester_.event_driven.dataclasses.timeseries import AtTimePosition
from trade.backtester_.event_driven.ids import TradeID
from trade.helpers.Logging import setup_logger
from trade.helpers.helper import to_datetime

logger = setup_logger(__name__)


class ScriptedOptionMarketDataSource(OptionMarketDataSource):
    """In-memory option package maps for harnesses. Records load touches."""

    def __init__(
        self,
        snapshots: Mapping[str, Mapping[pd.Timestamp, AtTimePosition]],
    ) -> None:
        """Copy snapshots into a normalized nested map.

        Args:
            snapshots: Trade-id string → (session date → ``AtTimePosition``).
        """
        nested: Dict[str, Dict[pd.Timestamp, AtTimePosition]] = {}
        for raw_id, by_date in snapshots.items():
            key = str(raw_id).strip()
            inner: Dict[pd.Timestamp, AtTimePosition] = {}
            for date, snap in by_date.items():
                ts = pd.Timestamp(to_datetime(date)).normalize()
                inner[ts] = snap
            nested[key] = inner
        self._snapshots = nested
        ## Packages whose dataset has been ensured via ``load``.
        self._loaded: Set[str] = set()
        self.load_count: int = 0
        self.at_time_count: int = 0
        self.close_count: int = 0
        self.touched_ids: Set[str] = set()
        self.touched_keys: Set[Tuple[str, pd.Timestamp]] = set()
        logger.info(
            "ScriptedOptionMarketDataSource init packages=%s sessions=%s",
            len(self._snapshots),
            sum(len(v) for v in self._snapshots.values()),
        )

    def load(self, trade_id: TradeID) -> bool:
        """Mark the package dataset ready; count only the first ensure per id.

        Args:
            trade_id: Non-equity instrument id.

        Returns:
            True when the package has scripted sessions; False otherwise.
        """
        key = str(trade_id)
        self.touched_ids.add(key)
        if key in self._loaded:
            return key in self._snapshots
        self._loaded.add(key)
        self.load_count += 1
        available = key in self._snapshots
        logger.debug(
            "ScriptedOptionMarketDataSource.load trade_id=%s available=%s",
            key,
            available,
        )
        return available

    def _lookup(
        self,
        trade_id: TradeID,
        date: pd.Timestamp,
    ) -> Optional[AtTimePosition]:
        """Return the stored snapshot for ``trade_id``/``date``, or None.

        Args:
            trade_id: Non-equity instrument id.
            date: Session date (normalized by caller).

        Returns:
            Stored ``AtTimePosition``, or None.
        """
        key = str(trade_id)
        session = pd.Timestamp(to_datetime(date)).normalize()
        by_date = self._snapshots.get(key)
        if by_date is None:
            return None
        return by_date.get(session)

    def get_at_time(
        self,
        trade_id: TradeID,
        date: pd.Timestamp,
    ) -> Optional[AtTimePosition]:
        """Load the package dataset, then return a session snapshot or None.

        Args:
            trade_id: Non-equity instrument id.
            date: Exact session date (no carry-forward).

        Returns:
            Frozen ``AtTimePosition``, or None when the package/date is missing.
        """
        key = str(trade_id)
        session = pd.Timestamp(to_datetime(date)).normalize()
        self.at_time_count += 1
        self.touched_keys.add((key, session))
        if not self.load(trade_id):
            logger.debug(
                "ScriptedOptionMarketDataSource get_at_time no package trade_id=%s date=%s",
                key,
                session.date(),
            )
            return None
        snap = self._lookup(trade_id, session)
        if snap is None:
            logger.debug(
                "ScriptedOptionMarketDataSource get_at_time miss date trade_id=%s date=%s",
                key,
                session.date(),
            )
        return snap

    def close(
        self,
        trade_id: TradeID,
        date: pd.Timestamp,
    ) -> Optional[float]:
        """Load the package dataset, then return net close without AtTime count.

        Args:
            trade_id: Non-equity instrument id.
            date: Exact session date.

        Returns:
            Snapshot ``get_price()`` (honors stamped ``use_price``), or None.
        """
        key = str(trade_id)
        session = pd.Timestamp(to_datetime(date)).normalize()
        self.close_count += 1
        self.touched_keys.add((key, session))
        if not self.load(trade_id):
            logger.debug(
                "ScriptedOptionMarketDataSource close no package trade_id=%s date=%s",
                key,
                session.date(),
            )
            return None
        snap = self._lookup(trade_id, session)
        if snap is None:
            logger.debug(
                "ScriptedOptionMarketDataSource close miss date trade_id=%s date=%s",
                key,
                session.date(),
            )
            return None
        ## Honor the snapshot's stamped use_price (same as BMD warm AtTime path).
        return float(snap.get_price())
