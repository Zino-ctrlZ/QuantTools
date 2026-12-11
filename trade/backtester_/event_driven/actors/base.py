"""Actor loop hooks and per-role base classes.

``Actor`` is the shared stage/event interface the engine walks. Each job also
has a role base so ``PipelineSpec`` slots are typed (stock default, custom, or
future live worker).

Core Classes:
    Actor: Abstract worker that handles stages and events.
    RunContext: Per-day handle (today, scheduler, id counter).
    PortfolioManagerBase: Steward role (fills, revalue, books).
    SignalSourceBase: Signal producer role.
    OrderPlannerBase: Signal → order role.
    BrokerBase: Order → fill role.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Iterator, List, Optional, Type

import pandas as pd

from trade.backtester_.event_driven.enums import Stage
from trade.backtester_.event_driven.events import Event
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


class Actor(ABC):
    """Worker that reacts to day stages and/or concrete events."""

    @abstractmethod
    def listens_to(self) -> List[Type[Event]]:
        """Event types this actor handles."""

    def on_stage(self, stage: Stage, ctx: RunContext) -> Optional[Iterator[Event]]:
        """Optionally yield events for a stage (lazy iterator).

        Args:
            stage: Current day stage.
            ctx: Run context for today.

        Returns:
            Lazy event iterator, or None when this stage is ignored.
        """
        return None

    def on_event(self, event: Event, ctx: RunContext) -> Optional[Iterator[Event]]:
        """Optionally yield follow-on events for ``event``.

        Args:
            event: Event being processed.
            ctx: Run context for today.

        Returns:
            Lazy follow-on iterator, or None.
        """
        return None

    def reset(self) -> None:
        """Clear per-run actor state (default: nothing)."""
        return None


class PortfolioManagerBase(Actor):
    """Role base for the portfolio steward (only writer of ``Portfolio``)."""


class SignalSourceBase(Actor):
    """Role base for strategy → ``SignalEvent`` producers."""


class OrderPlannerBase(Actor):
    """Role base for ``SignalEvent`` → ``OrderEvent`` planners."""


class BrokerBase(Actor):
    """Role base for ``OrderEvent`` → ``FillEvent`` (or live submit) brokers."""
