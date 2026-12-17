"""Enums for the event-driven package (stock and options share the same lingo).

Canonical home for ``PositionEffect``, ``FillDirection``, ``EventTypes``, and
``SignalTypes``. EventDriven re-exports these for backward compatibility.
Engine-only enums (``Stage``, cash/close reasons, policies) stay here too and
are not mirrored into EventDriven.

Core Enums:
    CashReason: Why a cash ledger row was written.
    CloseReason: Why a trade closed (simulator string values).
    FillDirection: Buy, sell, or exercise for fills and cash-flow sign.
    PositionEffect: Open or close intent on a signal or order.
    EventTypes: Kind tag for event records (not day-loop ``Stage``).
    SignalTypes: Long / short / close signal vocabulary.
    Product: Stock vs options sleeve for instrument resolve.
    ResultsEnum: Picker / selection outcome codes (EVD twin).
    Stage: Day-loop stages for actors.
    EquityPriceSeries: Close family for fills and marks (Step 4A).
    OptionUsePrice: Option quote field for fills and marks (close/bid/ask/mid).
    ErrorPolicy / MissingMarkPolicy: Hardening policies (Step 4).
"""

from __future__ import annotations

from enum import Enum


class Product(str, Enum):
    """Which instrument family RiskManager resolves on open.

    Config / sleeve chooses this — not the signal. ``STOCK`` uses equity
    ``TradeID``; ``OPTIONS`` asks the order picker for a package id.
    """

    STOCK = "stock"
    OPTIONS = "options"


class ResultsEnum(str, Enum):
    """Picker / selection outcome codes.

    Twin of EventDriven ``ResultsEnum``. Cleaned ``Order.result`` uses these;
    RiskManager treats only ``SUCCESSFUL`` as an openable package.
    """

    SUCCESSFUL = "SUCCESSFUL"
    MONEYNESS_TOO_TIGHT = "MONEYNESS_TOO_TIGHT"
    NO_ORDERS = "NO_ORDERS"
    UNSUCCESSFUL = "UNSUCCESSFUL"
    IS_HOLIDAY = "IS_HOLIDAY"
    UNAVAILABLE_CONTRACT = "NO LISTED CONTRACTS"
    MAX_PRICE_TOO_LOW = "MAX_PRICE_TOO_LOW"
    TOO_ILLIQUID = "TOO_ILLIQUID"
    NO_TRADED_CLOSE = "NO_TRADED_CLOSE"
    IS_WEEKEND = "IS_WEEKEND"
    NO_CONTRACTS_FOUND = "NO_CONTRACTS_FOUND"
    POSITION_SIZE_ZERO = "POSITION_SIZE_ZERO"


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


class FillDirection(Enum):
    """Fill and order side for stock and options (shared with EventDriven).

    Values are uppercase strings so legacy EventDriven comparisons against
    ``FillDirection.SELL.value`` keep working after the re-export.
    """

    BUY = "BUY"
    SELL = "SELL"
    EXERCISE = "EXERCISE"


class PositionEffect(Enum):
    """Whether a signal or order opens or closes a position."""

    OPEN = "OPEN"
    CLOSE = "CLOSE"


class EventTypes(Enum):
    """Kind of trading event record.

    Distinct from ``Stage`` (day-loop phases). Dispatch today still uses
    ``isinstance`` on concrete event classes; this enum is the shared vocabulary
    and ClassVar tag on those classes.
    """

    SIGNAL = "SIGNAL"
    ORDER = "ORDER"
    FILL = "FILL"
    MARKET = "MARKET"
    EXERCISE = "EXERCISE"
    ROLL = "ROLL"
    ADJUST = "ADJUST"
    CLOSE = "CLOSE"
    OPEN = "OPEN"
    HOLD = "HOLD"


class SignalTypes(Enum):
    """Signal direction vocabulary shared with EventDriven."""

    LONG = "LONG"
    SHORT = "SHORT"
    CLOSE = "CLOSE"


class Stage(str, Enum):
    """Ordered stages inside one trading day.

    CORPORATE: Apply due corporate actions (no-op with ``NoCorporateEvents``).
    REVALUE: Mark open positions to today's close before trading.
    SIGNALS: Ask strategies what to do; turn decisions into events.
    SAFETY: Run circuit breakers such as ``WipeoutGuard``.
    END_OF_DAY: Check the books and save the daily snapshot.
    """

    CORPORATE = "corporate"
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

    Default production path is ``SPOT``. With current yfinance auto-adjusted
    closes, ``SPOT`` is continuous across ordinary splits, so stock accounting
    can run without stock corporate-event handlers. ``CHAIN_SPOT`` multiplies by
    ``split_factor`` and jumps at splits; it is blocked until stock corporate
    events exist (see PLAN deferred stock corporate section).

    There is no StrategySync price transform between the two series.
    """

    CHAIN_SPOT = "chain_spot"
    SPOT = "spot"


class OptionUsePrice(str, Enum):
    """Which option quote field fills and marks use for the run.

    Stamped onto package AtTime as ``use_price`` and honored by
    ``AtTimeBase.get_price`` and the option source fast ``close`` path.
    Default ``MIDPOINT`` matches legacy ``OptionPriceConfig``.
    """

    CLOSE = "close"
    BID = "bid"
    ASK = "ask"
    MIDPOINT = "midpoint"


## Raised when a run asks for chain_spot before stock corporate events exist.
CHAIN_SPOT_REQUIRES_STOCK_CORPORATE_EVENTS = (
    "equity_price_series=chain_spot is not available: stock corporate events "
    "(splits/dividends on the stock path) are not implemented yet. Use spot "
    "(the default), which stays continuous across ordinary splits with current "
    "auto-adjusted equity closes. See PLAN § deferred stock corporate events."
)


def require_supported_equity_price_series(series: EquityPriceSeries) -> None:
    """Reject ``CHAIN_SPOT`` until stock corporate events are implemented.

    Args:
        series: Requested equity close family.

    Raises:
        NotImplementedError: When ``series`` is ``CHAIN_SPOT``.
    """
    if series is EquityPriceSeries.CHAIN_SPOT:
        raise NotImplementedError(CHAIN_SPOT_REQUIRES_STOCK_CORPORATE_EVENTS)
