"""Event base and the three Step 1 events (signal, order, fill).

``Event`` skips automatic typeguard validation so hot construction stays
cheap; concrete records still carry typed fields for callers.

Core Classes:
    Event: Frozen base with id, parent, datetime, and priority.
    SignalEvent: Strategy decision.
    OrderEvent: Sized intent to trade.
    FillEvent: Executed fill (commission and slippage required).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar, Optional, Union

import pandas as pd

from trade.backtester_.event_driven.enums import CloseReason, Direction, PositionEffect
from trade.backtester_.event_driven.ids import SignalID


@dataclass(frozen=True)
class Event:
    """Frozen event base. Validation is opt-in via the engine config.

    Attributes:
        event_id: Per-run id assigned at schedule time.
        parent_event_id: Parent event id, or None for stage-born events.
        datetime: When the event is due.
        priority: Class-level heap priority (lower runs first within a day).
    """

    event_id: int
    parent_event_id: Optional[int]
    datetime: pd.Timestamp
    priority: ClassVar[int] = 100


@dataclass(frozen=True)
class SignalEvent(Event):
    """A strategy open or close decision for one key.

    Attributes:
        strategy_key: Portfolio child id.
        ticker: Symbol.
        pos_effect: Open or close.
        side: +1 long / -1 short (Step 1 only opens longs).
        signal_id: Signal id on opens; may be N/A on closes.
        multiplier: Size multiplier on opens.
        bar_index: Strategy bar index on the signal date.
    """

    strategy_key: str
    ticker: str
    pos_effect: PositionEffect
    side: int
    signal_id: Optional[Union[SignalID, str]]
    multiplier: float
    bar_index: int
    priority: ClassVar[int] = 20


@dataclass(frozen=True)
class OrderEvent(Event):
    """A sized order ready for the broker.

    Attributes:
        strategy_key: Portfolio child id.
        ticker: Symbol.
        direction: Buy or sell.
        quantity: Absolute units (0 means notional-sized open still unresolved).
        notional: Dollar size for opens (0 for closes).
        pos_effect: Open or close.
        side: +1 / -1.
        signal_id: Signal id for opens.
        multiplier: Size multiplier.
        bar_index: Bar index for the fill date (same-day in Step 1).
        close_reason: Set for forced closes; None for signal closes.
    """

    strategy_key: str
    ticker: str
    direction: Direction
    quantity: float
    notional: float
    pos_effect: PositionEffect
    side: int
    signal_id: Optional[Union[SignalID, str]]
    multiplier: float
    bar_index: int
    close_reason: Optional[CloseReason] = None
    priority: ClassVar[int] = 30


@dataclass(frozen=True)
class FillEvent(Event):
    """An executed fill. Commission and slippage are required fields (no defaults).

    Attributes:
        strategy_key: Portfolio child id.
        ticker: Symbol.
        direction: Buy or sell.
        quantity: Absolute units filled.
        price: Fill price.
        commission: Commission dollars (0.0 in Step 1).
        slippage: Slippage dollars (0.0 in Step 1).
        signal_id: Signal id for opens.
        multiplier: Size multiplier.
        bar_index: Bar index used for the fill.
        close_reason: Why a sell closed the trade, when applicable.
    """

    strategy_key: str
    ticker: str
    direction: Direction
    quantity: float
    price: float
    commission: float
    slippage: float
    signal_id: Optional[Union[SignalID, str]]
    multiplier: float
    bar_index: int
    close_reason: Optional[CloseReason] = None
    priority: ClassVar[int] = 40


@dataclass(frozen=True)
class StopEvent(Event):
    """Signal from a safety guard to stop the backtest after today.

    Attributes:
        reason: Short explanation of why the run stopped (e.g. ``"wipeout"``).
    """

    reason: str
    priority: ClassVar[int] = 50


def validate_event(event: Event) -> None:
    """Validate an event's field types when ``EngineConfig.validate_events`` is True.

    Args:
        event: Scheduled event to check.

    Raises:
        TypeError: If ``event`` is not an ``Event`` or any field has the wrong type.
    """
    from dataclasses import fields
    from typing import get_type_hints

    from typeguard import TypeCheckError, check_type

    if not isinstance(event, Event):
        raise TypeError(f"Expected Event instance, got {type(event).__name__}")
    hints = get_type_hints(type(event))
    for field_info in fields(event):
        expected = hints.get(field_info.name)
        if expected is None:
            continue
        value = getattr(event, field_info.name)
        try:
            check_type(value, expected)
        except TypeCheckError as exc:
            raise TypeError(
                f"{type(event).__name__}.{field_info.name}: {exc}"
            ) from exc
