"""Backward-compatible re-export of the stock order-planner helper.

The helper lives under ``actors.risk_manager`` and is not a bus actor.
Prefer importing from ``trade.backtester_.event_driven.actors.risk_manager``.
"""

from trade.backtester_.event_driven.actors.risk_manager.order_planner import OrderPlanner

__all__ = ["OrderPlanner"]
