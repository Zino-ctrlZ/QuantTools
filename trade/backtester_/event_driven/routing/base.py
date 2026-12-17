"""Abstract base for signal admission in ``BookSignalSource``.

Core Classes:
    SignalRouting: Abstract base; subclasses must implement ``route_batch``.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Iterator, List

from trade.backtester_.event_driven.actors.base import RunContext
from trade.backtester_.event_driven.delay import PendingSignal
from trade.backtester_.event_driven.events import SignalEvent


class SignalRouting(ABC):
    """How a day's batch of pending signals becomes ``SignalEvent``s."""

    @abstractmethod
    def route_batch(
        self,
        items: List[PendingSignal],
        ctx: RunContext,
    ) -> Iterator[SignalEvent]:
        """Yield approved ``SignalEvent``s for ``items`` (closes before opens).

        Args:
            items: Pending signals due today (delayed or immediate).
            ctx: Live run context (``today`` and id allocator).

        Yields:
            Approved ``SignalEvent``s, one at a time so the engine can drain
            each fill before the next candidate is evaluated.
        """
