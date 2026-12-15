"""Corporate-event source seam for the event-driven engine.

Comprehensive stock and option corporate handlers are deferred. The default
source is ``NoCorporateEvents`` (always empty). ``CorporateEventActor`` runs at
``Stage.CORPORATE`` and no-ops when the source returns nothing.

Core Classes:
    CorporateEvent: Minimal dated underlier event record.
    CorporateEventSource: Abstract “events on this date” provider.
    NoCorporateEvents: Empty default source.
"""

from trade.backtester_.event_driven.corporate.source import (
    CorporateEvent,
    CorporateEventSource,
    NoCorporateEvents,
)

__all__ = [
    "CorporateEvent",
    "CorporateEventSource",
    "NoCorporateEvents",
]
