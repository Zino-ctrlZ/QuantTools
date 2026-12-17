"""Actor loop hooks and per-role base classes.

``Actor`` is the shared stage/event interface the engine walks. Each job also
has a role base so ``PipelineSpec`` slots are typed (stock default, custom, or
future live worker).

Core Classes:
    Actor: Abstract worker that handles stages and events.
    RunContext: Re-exported from ``dataclasses.context``.
    PortfolioManagerBase: Steward role (fills, revalue, books).
    SignalSourceBase: Signal producer role.
    RiskManagerBase: Signal → order role (stock default ``RiskManager``).
    BrokerBase: Order → fill role.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Iterator, List, Optional, Type

from trade.backtester_.event_driven.dataclasses.context import RunContext
from trade.backtester_.event_driven.dataclasses.events import Event
from trade.backtester_.event_driven.enums import Stage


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


class RiskManagerBase(Actor):
    """Role base for ``SignalEvent`` → ``OrderEvent`` (admit, size, emit)."""


class BrokerBase(Actor):
    """Role base for ``OrderEvent`` → ``FillEvent`` (or live submit) brokers."""
