"""Corporate stage actor — no-op over ``NoCorporateEvents`` for now.

Comment density: orchestration

``CorporateEventActor`` runs at ``Stage.CORPORATE`` (before revalue). It asks
the configured ``CorporateEventSource`` for today's events. With the default
empty source it yields nothing. Non-empty results are logged and ignored until
handlers and ``CorporateAdjustmentEvent`` land.

Core Classes:
    CorporateEventActor: Stage worker for corporate events.
"""

from __future__ import annotations

from typing import Iterator, List, Optional, Type

from trade.backtester_.event_driven.actors.base import Actor, RunContext
from trade.backtester_.event_driven.corporate import CorporateEventSource, NoCorporateEvents
from trade.backtester_.event_driven.enums import Stage
from trade.backtester_.event_driven.events import Event
from trade.helpers.Logging import setup_logger

logger = setup_logger(__name__)


class CorporateEventActor(Actor):
    """Ask the corporate source at ``CORPORATE``; no portfolio changes yet.

    Args used at init are stored for the run. Default source is
    ``NoCorporateEvents``.
    """

    def __init__(self, source: Optional[CorporateEventSource] = None) -> None:
        """Attach a corporate event source for this run.

        Args:
            source: Events provider. None → ``NoCorporateEvents``.
        """
        self._source: CorporateEventSource = (
            source if source is not None else NoCorporateEvents()
        )
        logger.info(
            "CorporateEventActor init source=%s",
            type(self._source).__name__,
        )

    @property
    def source(self) -> CorporateEventSource:
        """Corporate event source for this actor."""
        return self._source

    def listens_to(self) -> List[Type[Event]]:
        """No engine events yet — adjustments arrive in a later step."""
        return []

    def on_stage(self, stage: Stage, ctx: RunContext) -> Optional[Iterator[Event]]:
        """Query the source on ``CORPORATE``; yield nothing until handlers exist.

        Args:
            stage: Current day stage.
            ctx: Run context (``today`` is the session date).

        Returns:
            None. Empty sources stay silent. Non-empty sources log a warning
            and still yield nothing until adjustment wiring lands.
        """
        if stage is not Stage.CORPORATE:
            return None
        events = list(self._source.events_on(ctx.today))
        if not events:
            logger.debug(
                "CorporateEventActor empty date=%s source=%s",
                ctx.today.date(),
                type(self._source).__name__,
            )
            return None
        ## Comprehensive handlers deferred — do not invent portfolio mutations.
        logger.warning(
            "CorporateEventActor ignoring n=%s events on %s; "
            "stock/option corporate handlers are not implemented yet",
            len(events),
            ctx.today.date(),
        )
        return None
