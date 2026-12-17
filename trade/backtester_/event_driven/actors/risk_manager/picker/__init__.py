"""Order picker: one product-aware ``OrderPicker`` plus the lifted scoring stack.

``ScoringConfigs`` lives under ``event_driven.config`` (next to ``EngineConfig``)
and is re-exported here for callers that already import from ``picker``.

Core Classes:
    OrderPickerBase: Abstract ``OrderRequest`` → cleaned ``Order``.
    OrderPicker: Routes stock vs options from ``request.product``.
    ScoringConfigs: Filter bounds, structure choice, and score targets.
"""

from trade.backtester_.event_driven.actors.risk_manager.picker.base import OrderPickerBase
from trade.backtester_.event_driven.actors.risk_manager.picker.order_picker import OrderPicker
from trade.backtester_.event_driven.config.scoring import ScoringConfigs

__all__ = [
    "OrderPicker",
    "OrderPickerBase",
    "ScoringConfigs",
]
