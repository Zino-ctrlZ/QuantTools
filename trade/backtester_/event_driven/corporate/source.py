"""Corporate event records and sources.

Comment density: domain policy

A source answers “what corporate events fall on this session?” Handlers that
turn events into portfolio adjustments are deferred; only the empty default
source ships now.

Core Classes:
    CorporateEvent: Dated underlier event (shape only until subtypes land).
    CorporateEventSource: Abstract date lookup.
    NoCorporateEvents: Always returns an empty tuple.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Sequence, Tuple

import pandas as pd

from trade.helpers.Logging import setup_logger
from trade.helpers.helper import to_datetime

logger = setup_logger(__name__)


@dataclass(frozen=True, slots=True)
class CorporateEvent:
    """Minimal corporate-event record keyed by underlier and ex-date.

    Concrete split / dividend / merger subtypes arrive when comprehensive
    corporate wiring returns. This base is enough for the empty source seam.

    Attributes:
        symbol: Underlier ticker.
        ex_date: Session the event applies (entitlement morning).
    """

    symbol: str
    ex_date: pd.Timestamp

    def __post_init__(self) -> None:
        """Normalize symbol and ex-date.

        Raises:
            ValueError: When ``symbol`` is empty.
        """
        symbol = str(self.symbol).strip().upper()
        if not symbol:
            raise ValueError("CorporateEvent.symbol must be non-empty")
        object.__setattr__(self, "symbol", symbol)
        object.__setattr__(
            self, "ex_date", pd.Timestamp(to_datetime(self.ex_date)).normalize()
        )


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
