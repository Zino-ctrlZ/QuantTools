"""Cash ledger row for the event-driven backtester.

Core Dataclasses:
    CashEntry: One cash-ledger row (design map name: CashLedger entry).
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from trade.backtester_.event_driven.enums import CashReason
from trade.helpers.helper_types import FrozenTypeValidationMixin


@dataclass(frozen=True)
class CashEntry(FrozenTypeValidationMixin):
    """One row in the cash ledger (CLASS_DESIGN ``CashLedger`` entry).

    Every debit or credit through ``SharedCash`` appends one of these so you
    can audit why cash moved (fill buy/sell now; commission, dividend, and
    other reasons later) without reading the live Account balance alone.

    Attributes:
        date: When the cash moved.
        amount: Signed dollars (negative = outflow).
        reason: Why the row was written.
        strategy_key: Strategy that caused the movement.
    """

    date: pd.Timestamp
    amount: float
    reason: CashReason
    strategy_key: str
