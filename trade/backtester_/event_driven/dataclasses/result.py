"""Result container for ``EventDrivenBacktest``.

``EventDrivenResult`` subclasses ``SimulationResult`` so every existing
simulator analysis, chart, and cross-check works unchanged, while adding
event-driven metadata (``corporate_actions`` and ``errors``).

Core Dataclasses:
    EventDrivenResult: ``SimulationResult`` subclass with event-driven fields.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Tuple

from trade.backtester_.simulator.core import SimulationResult


@dataclass(frozen=True)
class EventDrivenResult(SimulationResult):
    """Backtest result returned by ``EventDrivenBacktest.run``.

    Attributes:
        corporate_actions: Corporate action records applied during the run
            (empty tuple until Step 5).
        errors: Actor error records captured under ``ErrorPolicy.LOG_AND_CONTINUE``.
    """

    corporate_actions: Tuple[Any, ...] = ()
    errors: Tuple[Dict[str, Any], ...] = ()

    @classmethod
    def from_simulation_result(
        cls,
        base: SimulationResult,
        *,
        corporate_actions: Tuple[Any, ...] = (),
        errors: Tuple[Dict[str, Any], ...] = (),
    ) -> "EventDrivenResult":
        """Promote a ``SimulationResult`` into an ``EventDrivenResult``."""
        return cls(
            **base.__dict__,
            corporate_actions=tuple(corporate_actions),
            errors=tuple(errors),
        )
