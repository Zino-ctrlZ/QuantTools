"""Delayed signal record for ``tplusn`` fills.

Core Dataclasses:
    PendingSignal: One open/close waiting for its fill bar.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from trade.backtester_.event_driven.enums import PositionEffect
from trade.backtester_.event_driven.ids import StrategyKey
from trade.helpers.helper_types import FrozenTypeValidationMixin


@dataclass(frozen=True)
class PendingSignal(FrozenTypeValidationMixin):
    """One delayed open/close waiting for its fill bar.

    Attributes:
        due: Fill date on the strategy calendar.
        key: Strategy key.
        ticker: Symbol.
        pos_effect: Open or close.
        side: +1 / -1.
        signal_id: Signal id for opens.
        multiplier: Size multiplier.
        signal_bar_index: Bar index on the signal date (audit / logging).
    """

    due: pd.Timestamp
    key: StrategyKey
    ticker: str
    pos_effect: PositionEffect
    side: int
    signal_id: object
    multiplier: float
    signal_bar_index: int
