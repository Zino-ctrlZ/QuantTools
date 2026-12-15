"""Typed identifiers owned by the event-driven package.

Canonical home for ``SignalID``, ``TradeID``, and ``StrategyKey``. EventDriven
re-exports these for backward compatibility. Do not import the duplicates from
``EventDriven.types`` inside this package.

Core Types:
    StrategyKey: Portfolio child id (usually ``ClassName:TICKER``).
    SignalID: Parsed trading-signal string id.
    TradeID: Option package or equity instrument id (``&L:`` / ``&S:`` grammar).
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

from EventDriven.helpers import generate_signal_id, parse_signal_id
from trade.helpers.helper import parse_option_tick

## Equity leg token prefix inside a TradeID (``&L:EQ:AAPL``).
EQUITY_LEG_PREFIX = "EQ:"


class StrategyKey(str):
    """Portfolio child id — usually ``f\"{ClassName}:{ticker}\"``.

    A thin ``str`` subclass so maps and records can advertise that a value is a
    strategy key, not a bare ticker or free-form label. No parsing: books may
    use other naming schemes. ``__slots__`` keeps instances attribute-free.
    """

    __slots__ = ()


class SignalID(str):
    """Unique identifier for a trading signal.

    Format:
        ``{TICKER}{YYYYMMDD}{SIGNAL_TYPE}`` with optional ``{strategy_slug}::`` prefix.
    """

    __slots__ = ("ticker", "date", "direction", "strategy_slug")

    def __new__(cls, signal_id: str) -> "SignalID":
        """Create the string instance."""
        return super().__new__(cls, signal_id)

    def __init__(self, signal_id: str) -> None:
        """Parse ticker, date, and direction from the id string.

        Args:
            signal_id: Raw signal id, optionally prefixed with a strategy slug.
        """
        if "::" in signal_id:
            strategy_slug, bare = signal_id.split("::", 1)
            self.strategy_slug = strategy_slug
            parsed = parse_signal_id(bare)
        else:
            self.strategy_slug = None
            parsed = parse_signal_id(signal_id)
        self.ticker = parsed["ticker"]
        self.date = parsed["date"]
        self.direction = parsed["direction"]

    def parse(self) -> Dict[str, Any]:
        """Return the parsed fields for this id."""
        return parse_signal_id(self)

    @staticmethod
    def generate(
        underlier: str,
        date: pd.Timestamp,
        signal_type: str,
        strategy_slug: Optional[str] = None,
    ) -> "SignalID":
        """Build a SignalID from underlier, date, and signal type.

        Args:
            underlier: Ticker.
            date: Signal date.
            signal_type: Direction token (for example ``LONG``).
            strategy_slug: Optional slug prefix.

        Returns:
            A new ``SignalID``.
        """
        signal_id = generate_signal_id(underlier, date, signal_type)
        if strategy_slug:
            signal_id = strategy_slug + "::" + signal_id
        return SignalID(signal_id)

    def __repr__(self) -> str:
        """Developer-facing representation."""
        return f"SignalID({str(self)})"


def parse_trade_id_parts(
    trade_id: str,
) -> Tuple[Dict[str, List[Any]], List[Tuple[str, str]]]:
    """Parse a ``TradeID`` string into meta legs and raw ``(side, token)`` pairs.

    Option legs use ``parse_option_tick``. Equity legs use ``EQ:{TICKER}`` after
    the side prefix (example ``&L:EQ:AAPL``).

    Args:
        trade_id: Full trade id string.

    Returns:
        ``meta`` with ``L`` / ``S`` lists of leg dicts, and ``legs`` as
        ``(side, rest)`` tokens (``rest`` is opttick or ``EQ:TICKER``).

    Raises:
        ValueError: Empty id, bad side, or empty leg token.
    """
    raw = str(trade_id).strip()
    if not raw:
        raise ValueError("TradeID must be non-empty")
    parts = [p for p in raw.split("&") if p]
    if not parts:
        raise ValueError(f"TradeID has no legs: {trade_id!r}")
    meta: Dict[str, List[Any]] = {"L": [], "S": []}
    legs: List[Tuple[str, str]] = []
    for part in parts:
        side, sep, rest = part.partition(":")
        if side not in ("L", "S") or not sep or not rest:
            raise ValueError(f"Invalid TradeID leg {part!r} in {trade_id!r}")
        legs.append((side, rest))
        if rest.upper().startswith(EQUITY_LEG_PREFIX):
            ticker = rest.split(":", 1)[1].strip().upper()
            if not ticker:
                raise ValueError(f"Equity TradeID leg missing ticker in {part!r}")
            meta[side].append({"asset": "equity", "ticker": ticker})
        else:
            meta[side].append(parse_option_tick(rest))
    return meta, legs


class TradeID(str):
    """Instrument package id for options and equity.

    Option format (unchanged)::

        &L:{opttick}&L:…&S:{opttick}…

    Equity format (extension)::

        &L:EQ:{TICKER}   or   &S:EQ:{TICKER}

    ``StrategyKey`` remains the portfolio slot; ``TradeID`` is what is held.
    """

    __slots__ = ("meta", "legs")

    def __new__(cls, trade_id: str) -> "TradeID":
        """Create the string instance."""
        return super().__new__(cls, trade_id)

    def __init__(self, trade_id: str) -> None:
        """Parse legs into ``meta`` and ``legs``.

        Args:
            trade_id: Full trade id string.
        """
        self.meta, self.legs = parse_trade_id_parts(trade_id)

    def __repr__(self) -> str:
        """Developer-facing representation."""
        return f"TradeID({str(self)})"

    @staticmethod
    def for_equity(ticker: str, *, short: bool = False) -> "TradeID":
        """Build an equity ``TradeID`` for a ticker.

        Args:
            ticker: Underlier symbol.
            short: When True, use ``&S:EQ:…``; otherwise ``&L:EQ:…``.

        Returns:
            Parsed ``TradeID``.
        """
        side = "S" if short else "L"
        symbol = str(ticker).strip().upper()
        if not symbol:
            raise ValueError("ticker must be non-empty")
        return TradeID(f"&{side}:{EQUITY_LEG_PREFIX}{symbol}")

    @property
    def is_equity(self) -> bool:
        """True when every leg is an equity ``EQ:`` leg."""
        for group in self.meta.values():
            for leg in group:
                if not (isinstance(leg, dict) and leg.get("asset") == "equity"):
                    return False
        return bool(self.meta["L"] or self.meta["S"])

    @property
    def equity_ticker(self) -> Optional[str]:
        """Ticker when this is a single-leg equity id; otherwise None."""
        longs = self.meta.get("L") or []
        shorts = self.meta.get("S") or []
        if len(longs) + len(shorts) != 1:
            return None
        leg = longs[0] if longs else shorts[0]
        if isinstance(leg, dict) and leg.get("asset") == "equity":
            return str(leg["ticker"])
        return None


__all__ = [
    "EQUITY_LEG_PREFIX",
    "StrategyKey",
    "SignalID",
    "TradeID",
    "parse_trade_id_parts",
]
