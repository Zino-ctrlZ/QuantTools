"""Run notebook: event log and skip notes for ResultBuilder.

Skip notes convert to simulator ``SkipEvent`` rows. The daily curve lives on
``ViewDayRecorder``; this journal points at it and at the trade/skip books.

Core Classes:
    Journal: Event log, skips, and daily recorder handle.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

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
        self.errors: List[Dict[str, Any]] = []
        self._by_id: Dict[int, Event] = {}

    def reset(self) -> None:
        """Clear events, skips, errors, and daily rows."""
        self.events = []
        self.skipped = []
        self.errors = []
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

    def format_chain(self, event_id: Optional[int]) -> str:
        """Format the parent event chain for error messages.

        Args:
            event_id: Triggering event id, or None for stage-level calls.

        Returns:
            Human-readable chain such as ``"SignalEvent#1 -> OrderEvent#2"``.
        """
        if event_id is None:
            return "<stage>"
        events = self.chain(event_id)
        if not events:
            return f"<event#{event_id}>"
        return " -> ".join(f"{type(e).__name__}#{e.event_id}" for e in events)

    def record_error(
        self,
        *,
        ts: pd.Timestamp,
        actor: str,
        stage_or_event: str,
        chain: str,
        error: Exception,
    ) -> None:
        """Record an actor error handled under ``ErrorPolicy.LOG_AND_CONTINUE``."""
        self.errors.append(
            {
                "date": ts,
                "actor": actor,
                "context": stage_or_event,
                "chain": chain,
                "error_type": type(error).__name__,
                "message": str(error),
            }
        )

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
