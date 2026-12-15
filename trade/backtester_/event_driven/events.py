"""Backward-compatible re-export of event dataclasses.

Canonical home: ``trade.backtester_.event_driven.dataclasses.events``.
"""

from trade.backtester_.event_driven.dataclasses.events import (
    Event,
    FillEvent,
    OrderEvent,
    SignalEvent,
    StopEvent,
    validate_event,
)

__all__ = [
    "Event",
    "FillEvent",
    "OrderEvent",
    "SignalEvent",
    "StopEvent",
    "validate_event",
]
