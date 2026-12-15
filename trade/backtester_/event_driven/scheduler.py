"""Priority heap for due events.

Uses ``heapq`` over a plain list (Python's standard binary heap). That is not
``queue.Queue``: we need date+priority ordering and peeking at the next due
time without a background thread. Keyed by ``(datetime, priority, sequence)``
so same-day ties keep insertion order. Future-dated events stay hidden until
``pop_due`` / ``has_due`` for that day.

Core Classes:
    EventScheduler: Push and pop-due API for the day loop.
    HeapItem: One heap entry (sort key + event).
"""

from __future__ import annotations

import heapq
from typing import List, NamedTuple, Optional

import pandas as pd

from trade.backtester_.event_driven.dataclasses.events import Event, validate_event
from trade.helpers.Logging import setup_logger

logger = setup_logger(__name__)


class HeapItem(NamedTuple):
    """One scheduled event on the heap.

    Attributes:
        due: When the event becomes due.
        priority: Lower runs first within the same day.
        sequence: Insertion counter so equal keys keep push order.
        event: The event payload.
    """

    due: pd.Timestamp
    priority: int
    sequence: int
    event: Event


class EventScheduler:
    """Ordered to-do list of events for one run."""

    def __init__(self, *, validate_events: bool = False) -> None:
        """Start with an empty heap.

        Args:
            validate_events: When True, validate each event's field types on push.
        """
        self._heap: List[HeapItem] = []
        self._seq = 0
        self._validate_events = bool(validate_events)

    def reset(self) -> None:
        """Clear all scheduled events."""
        self._heap = []
        self._seq = 0

    def push(self, event: Event) -> None:
        """Schedule an event.

        Args:
            event: Event already stamped with ``event_id`` and ``datetime``.
        """
        if self._validate_events:
            validate_event(event)
        heapq.heappush(
            self._heap,
            HeapItem(
                due=event.datetime,
                priority=int(event.priority),
                sequence=self._seq,
                event=event,
            ),
        )
        self._seq += 1

    def has_due(self, today: pd.Timestamp) -> bool:
        """Return whether any event is due on or before ``today``."""
        if not self._heap:
            return False
        return self._heap[0].due <= today

    def pop_due(self, today: pd.Timestamp) -> Optional[Event]:
        """Pop the next event due on or before ``today``, or None.

        Args:
            today: Current trading day.

        Returns:
            The next due event, or None when nothing is due yet.
        """
        if not self.has_due(today):
            return None
        return heapq.heappop(self._heap).event

    def __len__(self) -> int:
        """Number of scheduled events."""
        return len(self._heap)
