"""Run notebook: event log and skip notes for ResultBuilder.

Skip notes convert to simulator ``SkipEvent`` rows. The daily curve lives on
``ViewDayRecorder``; this journal points at it and at the trade/skip books.

Core Classes:
    Journal: Event log, skips, and daily recorder handle.
"""

from __future__ import annotations

from typing import Dict, List, Optional

import pandas as pd

from trade.backtester_.event_driven.events import Event
from trade.backtester_.event_driven.recorder import ViewDayRecorder
from trade.backtester_.simulator.core import SkipEvent
from trade.helpers.Logging import setup_logger

logger = setup_logger(__name__)


class Journal:
    """Event log plus skip notes for one run."""

    def __init__(self, daily: ViewDayRecorder) -> None:
        """Attach the daily recorder.

        Args:
            daily: Portfolio-view day recorder.
        """
        self.daily = daily
        self.events: List[Event] = []
        self.skipped: List[SkipEvent] = []
        self._by_id: Dict[int, Event] = {}

    def reset(self) -> None:
        """Clear events, skips, and daily rows."""
        self.events = []
        self.skipped = []
        self._by_id = {}
        self.daily.reset()

    def log_event(self, event: Event) -> None:
        """Append an event to the run log.

        Args:
            event: Scheduled or processed event.
        """
        self.events.append(event)
        self._by_id[event.event_id] = event

    def record_skip(self, skip: SkipEvent) -> None:
        """Append a capital or planner skip.

        Args:
            skip: Simulator-compatible skip row.
        """
        self.skipped.append(skip)

    def chain(self, event_id: int) -> List[Event]:
        """Walk parent links from a child event back to its root.

        Used when an error or skip needs to say how we got here — for example
        fill ← order ← signal — so the message shows the full cause chain.

        Args:
            event_id: Starting event id.

        Returns:
            Events from root to ``event_id`` (inclusive when found).
        """
        out: List[Event] = []
        current: Optional[int] = event_id
        seen = set()
        while current is not None and current not in seen:
            seen.add(current)
            event = self._by_id.get(current)
            if event is None:
                break
            out.append(event)
            current = event.parent_event_id
        out.reverse()
        return out

    def record_day(self, ts: pd.Timestamp, portfolio) -> None:
        """Append today's portfolio snapshot.

        Args:
            ts: Trading day.
            portfolio: Event-driven portfolio view.
        """
        self.daily.record(ts, portfolio)

    def replace_last_day(self, ts: pd.Timestamp, portfolio) -> None:
        """Rewrite the last daily row after finalize flattens the book.

        Args:
            ts: Date of the row to replace.
            portfolio: Event-driven portfolio view.
        """
        self.daily.replace_last(ts, portfolio)
