"""Enums for the event-driven stock path.

``PositionEffect`` is owned here for this package; old ``EventDriven.types``
keeps its copy until an optional re-export is wired later.

Core Enums:
    CashReason: Why a cash ledger row was written.
    CloseReason: Why a trade closed (simulator string values).
    Direction: Buy or sell for cash-flow sign.
    PositionEffect: Open or close intent on a signal or order.
    Stage: Day-loop stages for actors.
    EquityPriceSeries: Close family for fills and marks (Step 4A).
    ErrorPolicy / MissingMarkPolicy: Hardening policies (Step 4).
"""

from __future__ import annotations

from enum import Enum


class CashReason(str, Enum):
    """Why a cash ledger row was written."""

    FILL_BUY = "fill_buy"
    FILL_SELL = "fill_sell"
    COMMISSION = "commission"
    SLIPPAGE = "slippage"


class CloseReason(str, Enum):
    """Why a trade closed. Values match simulator ``close_reason`` strings."""

    SIGNAL = "signal"
    FINALIZE = "finalize"
    WIPEOUT = "wipeout"


class Direction(str, Enum):
    """Order and fill direction for long-only Step 1 paths."""

    BUY = "buy"
    SELL = "sell"


class PositionEffect(Enum):
    """Whether a signal or order opens or closes a position."""

    OPEN = "OPEN"
    CLOSE = "CLOSE"


class Stage(str, Enum):
    """Ordered stages inside one trading day.

    REVALUE: Mark open positions to today's close before trading.
    SIGNALS: Ask strategies what to do; turn decisions into events.
    SAFETY: Run circuit breakers such as ``WipeoutGuard``.
    END_OF_DAY: Check the books and save the daily snapshot.
    """

    REVALUE = "revalue"
    SIGNALS = "signals"
    SAFETY = "safety"
    END_OF_DAY = "end_of_day"


class ErrorPolicy(str, Enum):
    """How the engine handles an unhandled exception from an actor."""

    STOP = "stop"
    LOG_AND_CONTINUE = "log_and_continue"


class MissingMarkPolicy(str, Enum):
    """How ``PortfolioManager`` handles a held position with no bar today."""

    CARRY_FORWARD = "carry_forward"
    RAISE = "raise"


class EquityPriceSeries(str, Enum):
    """Which equity close series fills and marks use for the whole run.

    Quantity, marks, and equity use the same formulas either way. This enum only
    chooses which close number is fed in. There is no conversion between the two
    series and no StrategySync price transform.
    """

    CHAIN_SPOT = "chain_spot"
    SPOT = "spot"
