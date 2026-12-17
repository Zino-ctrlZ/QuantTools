"""Event-driven backtester public surface.

Heavy imports (engine, adapters) are lazy so ``EventDriven.types`` can re-export
``enums`` / ``ids`` without a circular import through ``_strategy``.

Core Exports:
    EventDrivenBacktest: Day-stage backtest engine.
    EngineConfig: Frozen run settings.
    EventDrivenResult: ``SimulationResult`` subclass with event-driven metadata.
    PipelineSpec: Optional actor overrides for custom runs.
    PortfolioView: Read-only face of ``Portfolio``.
    ErrorPolicy: Actor exception handling policy.
    MissingMarkPolicy: Missing-bar handling policy for held positions.
    as_book / AdapterError: Input normalization to ``SystematicMultiAsset``.
"""

from __future__ import annotations

from typing import Any

__all__ = [
    "AdapterError",
    "EngineConfig",
    "EquityPriceSeries",
    "ErrorPolicy",
    "EventDrivenBacktest",
    "EventDrivenResult",
    "MissingMarkPolicy",
    "OptionUsePrice",
    "PipelineSpec",
    "PortfolioView",
    "as_book",
]


def __getattr__(name: str) -> Any:
    """Load public symbols on first access to keep package import light."""
    if name == "AdapterError":
        from trade.backtester_.event_driven.adapters import AdapterError

        return AdapterError
    if name == "as_book":
        from trade.backtester_.event_driven.adapters import as_book

        return as_book
    if name == "EngineConfig":
        from trade.backtester_.event_driven.config import EngineConfig

        return EngineConfig
    if name in (
        "EquityPriceSeries",
        "ErrorPolicy",
        "MissingMarkPolicy",
        "OptionUsePrice",
    ):
        from trade.backtester_.event_driven import enums as _enums

        return getattr(_enums, name)
    if name == "EventDrivenBacktest":
        from trade.backtester_.event_driven.engine import EventDrivenBacktest

        return EventDrivenBacktest
    if name == "EventDrivenResult":
        from trade.backtester_.event_driven.dataclasses.result import EventDrivenResult

        return EventDrivenResult
    if name == "PipelineSpec":
        from trade.backtester_.event_driven.dataclasses.pipeline import PipelineSpec

        return PipelineSpec
    if name == "PortfolioView":
        from trade.backtester_.event_driven.portfolio import PortfolioView

        return PortfolioView
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    """Expose lazy public names to ``dir()``."""
    return sorted(__all__)
