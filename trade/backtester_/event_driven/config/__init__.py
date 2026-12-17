"""Configuration package for the event-driven backtester.

Same idea as ``EventDriven/configs``, kept smaller:

- ``base`` — shared ``BaseConfig`` / ``FrozenBaseConfig``
- ``engine`` — top-level ``EngineConfig``
- ``scoring`` — ``ScoringConfigs`` for the options picker
- later modules add capital/fills/corporate as those steps land

Field descriptions live on ``Field(description=...)``, not a side vars table.
No auto-import of every submodule and no class WeakSet registry.

Core Classes:
    BaseConfig: Mutable validated config root.
    FrozenBaseConfig: Config root that freezes trading fields after init.
    EngineConfig: Top-level run settings.
    ScoringConfigs: Options scoring knobs nested under ``EngineConfig.scoring``.
"""

from __future__ import annotations

from trade.backtester_.event_driven.config.base import (
    BaseConfig,
    ConfigAttributeError,
    FrozenBaseConfig,
    pydantic_dataclass,
)
from trade.backtester_.event_driven.config.engine import EngineConfig
from trade.backtester_.event_driven.config.scoring import ScoringConfigs

__all__ = [
    "BaseConfig",
    "ConfigAttributeError",
    "EngineConfig",
    "FrozenBaseConfig",
    "ScoringConfigs",
    "pydantic_dataclass",
]
