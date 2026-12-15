"""Event-driven backtester public surface.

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

from trade.backtester_.event_driven.adapters import AdapterError, as_book
from trade.backtester_.event_driven.config import EngineConfig
from trade.backtester_.event_driven.engine import EventDrivenBacktest
from trade.backtester_.event_driven.enums import (
    EquityPriceSeries,
    ErrorPolicy,
    MissingMarkPolicy,
)
from trade.backtester_.event_driven.pipeline import PipelineSpec
from trade.backtester_.event_driven.portfolio import PortfolioView
from trade.backtester_.event_driven.result import EventDrivenResult

__all__ = [
    "AdapterError",
    "EngineConfig",
    "EquityPriceSeries",
    "ErrorPolicy",
    "EventDrivenBacktest",
    "EventDrivenResult",
    "MissingMarkPolicy",
    "PipelineSpec",
    "PortfolioView",
    "as_book",
]
