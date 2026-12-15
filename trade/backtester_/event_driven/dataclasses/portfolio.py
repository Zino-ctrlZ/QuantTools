"""Portfolio lot record for the event-driven backtester.

Core Dataclasses:
    Position: One open lot for a strategy key.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional

import pandas as pd

from trade.backtester_.event_driven.ids import SignalID, TradeID
from trade.backtester_.simulator.core import MarkPoint
from trade.helpers.helper_types import DataclassAssignmentValidationMixin


@dataclass
class Position(DataclassAssignmentValidationMixin):
    """One open lot for a strategy key (one lot is enough until rolls exist).

    Attributes:
        strategy_key: Portfolio child id (slot).
        ticker: Traded symbol.
        units: Positive unit count.
        entry_price: Fill price at open.
        entry_date: Fill date at open.
        signal_id: Signal that opened the lot.
        multiplier: Signal leverage multiplier.
        last_price: Latest mark price.
        entry_index: Strategy bar index at open.
        last_index: Strategy bar index of the latest mark.
        trade_id: Instrument id (``&L:EQ:TICKER`` on stock; option packages later).
        return_path: Daily unlevered mark path.
        side: +1 long (Step 1 is long-only).
    """

    strategy_key: str
    ticker: str
    units: float
    entry_price: float
    entry_date: pd.Timestamp
    signal_id: Optional[SignalID]
    multiplier: float
    last_price: float
    entry_index: int
    last_index: int
    trade_id: TradeID
    return_path: List[MarkPoint] = field(default_factory=list)
    side: int = 1

    @property
    def market_value(self) -> float:
        """Signed market value at the last mark."""
        return float(self.side) * float(self.units) * float(self.last_price)

    @property
    def unrealized_pnl(self) -> float:
        """Unrealized dollar PnL at the last mark (price only)."""
        return float(self.side) * float(self.units) * (float(self.last_price) - float(self.entry_price))
