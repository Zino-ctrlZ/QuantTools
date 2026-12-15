"""Dataclass records owned by the event-driven package.

Mirrors ``EventDriven/dataclasses``: data-only shapes live here. Service
classes (``SharedCash``, ``Portfolio``, actors, sources) stay in their modules
and import these records. ``config/`` remains its own subpackage.

Imports are lazy so ``dataclasses.context`` can load without pulling
``PipelineSpec`` (which imports actor bases) mid-cycle.

Core Modules:
    events: Event hierarchy and ``validate_event``.
    cash: ``CashEntry``.
    portfolio: ``Position``.
    delay: ``PendingSignal``.
    corporate: ``CorporateEvent``.
    context: ``RunContext``.
    result: ``EventDrivenResult``.
    pipeline: ``PipelineSpec``.
"""

from __future__ import annotations

from typing import Any

__all__ = [
    "CashEntry",
    "CorporateEvent",
    "Event",
    "EventDrivenResult",
    "FillEvent",
    "OrderEvent",
    "PendingSignal",
    "PipelineSpec",
    "Position",
    "RunContext",
    "SignalEvent",
    "StopEvent",
    "validate_event",
]


def __getattr__(name: str) -> Any:
    """Load dataclass symbols on first access."""
    if name == "CashEntry":
        from trade.backtester_.event_driven.dataclasses.cash import CashEntry

        return CashEntry
    if name == "CorporateEvent":
        from trade.backtester_.event_driven.dataclasses.corporate import CorporateEvent

        return CorporateEvent
    if name == "RunContext":
        from trade.backtester_.event_driven.dataclasses.context import RunContext

        return RunContext
    if name == "PendingSignal":
        from trade.backtester_.event_driven.dataclasses.delay import PendingSignal

        return PendingSignal
    if name in ("Event", "FillEvent", "OrderEvent", "SignalEvent", "StopEvent", "validate_event"):
        from trade.backtester_.event_driven.dataclasses import events as _events

        return getattr(_events, name)
    if name == "PipelineSpec":
        from trade.backtester_.event_driven.dataclasses.pipeline import PipelineSpec

        return PipelineSpec
    if name == "Position":
        from trade.backtester_.event_driven.dataclasses.portfolio import Position

        return Position
    if name == "EventDrivenResult":
        from trade.backtester_.event_driven.dataclasses.result import EventDrivenResult

        return EventDrivenResult
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    """Expose lazy public names to ``dir()``."""
    return sorted(__all__)
