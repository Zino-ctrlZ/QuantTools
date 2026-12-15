"""Corporate event sources.

Comment density: domain policy

A source answers “what corporate events fall on this session?” Handlers that
turn events into portfolio adjustments are deferred; only the empty default
source ships now.

Core Classes:
    CorporateEvent: Re-exported from ``dataclasses.corporate``.
    CorporateEventSource: Abstract date lookup.
    NoCorporateEvents: Always returns an empty tuple.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Sequence, Tuple

import pandas as pd

from trade.backtester_.event_driven.dataclasses.corporate import CorporateEvent
from trade.helpers.Logging import setup_logger
from trade.helpers.helper import to_datetime

logger = setup_logger(__name__)

__all__ = ["CorporateEvent", "CorporateEventSource", "NoCorporateEvents"]


class CorporateEventSource(ABC):
    """Provider of corporate events for a calendar session."""

    @abstractmethod
    def events_on(self, date: pd.Timestamp) -> Sequence[CorporateEvent]:
        """Return events whose ``ex_date`` is ``date``.

        Args:
            date: Engine session date.

        Returns:
            Events for that session (possibly empty). Order is stable for the
            source implementation.
        """


class NoCorporateEvents(CorporateEventSource):
    """Empty corporate source — the production default until handlers return.

    Every ``events_on`` call returns an empty tuple so the corporate stage is a
    no-op and cases A–G stay unchanged.
    """

    def events_on(self, date: pd.Timestamp) -> Tuple[CorporateEvent, ...]:
        """Return no events for ``date``.

        Args:
            date: Engine session date (accepted for API symmetry; unused).

        Returns:
            Empty tuple.
        """
        logger.debug(
            "NoCorporateEvents.events_on date=%s n=0",
            pd.Timestamp(to_datetime(date)).normalize().date(),
        )
        return ()
