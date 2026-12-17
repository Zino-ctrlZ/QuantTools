"""RiskManager subpackage: SignalEvent seat, open shell, analyzer, picker.

Layout mirrors ``EventDriven/riskmanager`` — actor, planner helper, analyzer,
and pickers live here. ``OrderRequest`` / ``NewPositionState`` live under
``event_driven.dataclasses``.

Core Classes:
    RiskManager: Bus listener for ``SignalEvent``.
    OrderPlanner: Helper that builds ``OrderRequest`` / close ``OrderEvent``s.
    PositionAnalyzer: Open-path cog fan-out.
    BaseCog: Cog base for open hooks.
    OrderPicker / OrderPickerBase: Product-aware resolve.
    ScoringConfigs: Options scoring knobs (owned by ``event_driven.config``).
"""

from trade.backtester_.event_driven.actors.risk_manager.actor import RiskManager
from trade.backtester_.event_driven.actors.risk_manager.analyzer import PositionAnalyzer
from trade.backtester_.event_driven.actors.risk_manager.base_cog import BaseCog
from trade.backtester_.event_driven.actors.risk_manager.order_planner import OrderPlanner
from trade.backtester_.event_driven.actors.risk_manager.picker import (
    OrderPicker,
    OrderPickerBase,
)
from trade.backtester_.event_driven.config.scoring import ScoringConfigs

__all__ = [
    "BaseCog",
    "OrderPicker",
    "OrderPickerBase",
    "OrderPlanner",
    "PositionAnalyzer",
    "RiskManager",
    "ScoringConfigs",
]
