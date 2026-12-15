"""Per-run context handle passed to actors.

Core Dataclasses:
    RunContext: Mutable day handle (today, scheduler, id counter).
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from trade.backtester_.event_driven.scheduler import EventScheduler


@dataclass
class RunContext:
    """Mutable per-run handle passed to actors.

    Attributes:
        today: Current trading day (updated by the engine).
        scheduler: Shared event heap.
        next_event_id: Monotonic id allocator for this run.
    """

    today: pd.Timestamp
    scheduler: EventScheduler
    next_event_id: int = 0

    def alloc_id(self) -> int:
        """Allocate the next event id for this run."""
        event_id = self.next_event_id
        self.next_event_id += 1
        return event_id
