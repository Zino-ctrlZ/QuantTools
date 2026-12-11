"""Event-driven backtester package.

Builds a day-staged event loop for long-only stocks first, then book rules,
corporate events, converters, and options. Types for this engine live here;
an optional ``EventDriven.types`` re-export may come later. Enums and records
arrive when a step needs them.

This package is not a replacement for ``Simulator``. Overlapping long-only
stories may optionally cross-check against Simulator for confidence.

Core Classes:
    EventDrivenBacktest: Day-staged event engine driven by a systematic book.
    EngineConfig: Run settings (cash, trade size, start date).
    PipelineSpec: Ready actor overrides (instances or zero-arg callables).

Core Modules:
    adapters: as_book converter into SystematicMultiAsset.
    ids: StrategyKey, SignalID (more later).
    enums: CashReason, CloseReason, Direction, PositionEffect, Stage.
    config: EngineConfig package (grows like EventDriven/configs).
    pipeline: Actor wiring overrides.
"""

from __future__ import annotations

from trade.backtester_.event_driven.adapters import AdapterError, as_book
from trade.backtester_.event_driven.config import EngineConfig
from trade.backtester_.event_driven.engine import EventDrivenBacktest
from trade.backtester_.event_driven.pipeline import PipelineSpec

__all__ = ["AdapterError", "EngineConfig", "EventDrivenBacktest", "PipelineSpec", "as_book"]
