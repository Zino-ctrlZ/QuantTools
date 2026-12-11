"""Configuration package for the event-driven backtester.

Same idea as ``EventDriven/configs``, kept smaller:

- ``base`` — shared ``BaseConfig`` / ``FrozenBaseConfig``
- ``engine`` — top-level ``EngineConfig``
- later modules add capital/fills/products/corporate as those steps land

Field descriptions live on ``Field(description=...)``, not a side vars table.
No auto-import of every submodule and no class WeakSet registry.

Core Classes:
    BaseConfig: Mutable validated config root.
    FrozenBaseConfig: Config root that freezes trading fields after init.
    EngineConfig: Top-level run settings.
"""

from __future__ import annotations

from trade.backtester_.event_driven.config.base import (
    BaseConfig,
    ConfigAttributeError,
    FrozenBaseConfig,
    pydantic_dataclass,
)
from trade.backtester_.event_driven.config.engine import EngineConfig

__all__ = [
    "BaseConfig",
    "ConfigAttributeError",
    "EngineConfig",
    "FrozenBaseConfig",
    "pydantic_dataclass",
]
