"""Typed identifiers owned by the event-driven package.

Members arrive when a coding step needs them. ``StrategyKey`` and ``SignalID``
live here for this package; old ``EventDriven.types`` keeps its copies until an
optional re-export is wired later.

Core Types:
    StrategyKey: Portfolio child id (usually ``ClassName:TICKER``).
    SignalID: Parsed trading-signal string id.
"""

from __future__ import annotations

from typing import Any, Dict, Optional

import pandas as pd

from EventDriven.helpers import generate_signal_id, parse_signal_id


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


__all__ = ["StrategyKey", "SignalID"]
