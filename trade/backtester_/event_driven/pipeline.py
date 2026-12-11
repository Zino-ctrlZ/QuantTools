"""``PipelineSpec``: pass ready actors (or zero-arg callables resolved in ``__post_init__``).

No dependency bag. The engine builds stock defaults when a slot is ``None``.
Callers who need a custom or live worker pass an already-built role instance
(or a zero-arg callable that returns one).

Core Dataclasses:
    PipelineSpec: Optional per-role instances and/or a full ``actors`` crew.

Processing Flow:
    1. Construct ``PipelineSpec`` with instances and/or zero-arg callables.
    2. ``__post_init__`` turns every callable into an instance and type-checks.
    3. Engine uses non-None slots; fills remaining roles with stock defaults.
    4. If ``actors`` is set, that tuple is the whole crew (slots ignored).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional, Tuple, Union

from trade.backtester_.event_driven.actors.base import (
    Actor,
    BrokerBase,
    OrderPlannerBase,
    PortfolioManagerBase,
    SignalSourceBase,
)
from trade.helpers.Logging import setup_logger

logger = setup_logger(__name__)

PortfolioManagerSlot = Union[PortfolioManagerBase, Callable[[], PortfolioManagerBase]]
SignalSourceSlot = Union[SignalSourceBase, Callable[[], SignalSourceBase]]
OrderPlannerSlot = Union[OrderPlannerBase, Callable[[], OrderPlannerBase]]
BrokerSlot = Union[BrokerBase, Callable[[], BrokerBase]]
ActorsSlot = Union[Tuple[Actor, ...], Callable[[], Tuple[Actor, ...]]]


def _resolve_role(
    value: Optional[Union[Actor, Callable[[], Actor]]],
    role_base: type,
    field_name: str,
) -> Optional[Actor]:
    """Turn a slot into an instance, or leave ``None``.

    Args:
        value: Instance, zero-arg callable, or None.
        role_base: Expected role base for isinstance checks.
        field_name: Field name for errors.

    Returns:
        Role instance, or None when the slot was omitted.

    Raises:
        ValueError: Wrong type or callable that did not return the role base.
    """
    if value is None:
        return None
    if isinstance(value, role_base):
        return value
    if callable(value) and not isinstance(value, Actor):
        instance = value()
        if not isinstance(instance, role_base):
            raise ValueError(
                f"PipelineSpec.{field_name} callable must return {role_base.__name__}, "
                f"got {type(instance)!r}"
            )
        return instance
    raise ValueError(
        f"PipelineSpec.{field_name} must be {role_base.__name__}, "
        f"a zero-arg callable returning one, or None; got {type(value)!r}"
    )


def _resolve_actors_crew(
    value: Optional[ActorsSlot],
) -> Optional[Tuple[Actor, ...]]:
    """Resolve a full actor tuple slot.

    Args:
        value: Tuple, zero-arg callable returning a tuple, or None.

    Returns:
        Actor tuple, or None.

    Raises:
        ValueError: Empty crew or non-Actor members.
    """
    if value is None:
        return None
    if callable(value) and not isinstance(value, tuple):
        value = value()
    if not isinstance(value, tuple) or not value:
        raise ValueError("PipelineSpec.actors must be a non-empty tuple of Actor")
    for actor in value:
        if not isinstance(actor, Actor):
            raise ValueError(f"PipelineSpec.actors members must be Actor, got {type(actor)!r}")
    return value


@dataclass(frozen=True, slots=True)
class PipelineSpec:
    """Ready actor overrides for one run.

    Pass initialized role instances. Zero-arg callables are supported and are
    turned into instances in ``__post_init__`` so the spec always holds ready
    workers (or ``None`` for “use engine default”).

    Attributes:
        portfolio_manager: Ready steward, or None for the stock default.
        signal_source: Ready signal source, or None for the stock default.
        order_planner: Ready planner, or None for the stock default.
        broker: Ready broker, or None for the stock default.
        extras: Extra actors appended after the four core roles.
        actors: When set, the full ordered crew; role slots are ignored.
    """

    portfolio_manager: Optional[PortfolioManagerSlot] = None
    signal_source: Optional[SignalSourceSlot] = None
    order_planner: Optional[OrderPlannerSlot] = None
    broker: Optional[BrokerSlot] = None
    extras: Tuple[Actor, ...] = ()
    actors: Optional[ActorsSlot] = None

    def __post_init__(self) -> None:
        """Resolve callables to instances and validate role types."""
        object.__setattr__(
            self,
            "portfolio_manager",
            _resolve_role(self.portfolio_manager, PortfolioManagerBase, "portfolio_manager"),
        )
        object.__setattr__(
            self,
            "signal_source",
            _resolve_role(self.signal_source, SignalSourceBase, "signal_source"),
        )
        object.__setattr__(
            self,
            "order_planner",
            _resolve_role(self.order_planner, OrderPlannerBase, "order_planner"),
        )
        object.__setattr__(
            self,
            "broker",
            _resolve_role(self.broker, BrokerBase, "broker"),
        )
        object.__setattr__(self, "actors", _resolve_actors_crew(self.actors))
        for extra in self.extras:
            if not isinstance(extra, Actor):
                raise ValueError(f"PipelineSpec.extras members must be Actor, got {type(extra)!r}")
        logger.info(
            "PipelineSpec ready actors=%s pm=%s signal=%s planner=%s broker=%s extras=%s",
            None if self.actors is None else tuple(type(a).__name__ for a in self.actors),
            type(self.portfolio_manager).__name__ if self.portfolio_manager is not None else None,
            type(self.signal_source).__name__ if self.signal_source is not None else None,
            type(self.order_planner).__name__ if self.order_planner is not None else None,
            type(self.broker).__name__ if self.broker is not None else None,
            len(self.extras),
        )
