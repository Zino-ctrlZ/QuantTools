"""Engine-owned delay bag for ``tplusn`` signal fills.

Mirrors the simulator ``OrderManager``: park a ready-to-emit signal under its
fill date, then pop due items on that date. Immediate (``tplusn=0``) signals
never enter this bag.

Comment density: orchestration

Core Classes:
    PendingSignal: One open/close waiting for its fill bar.
    SignalDelayBag: Schedule and release delayed signals by fill date.

Processing Flow:
    1. ``schedule`` parks a ``PendingSignal`` under its execution timestamp.
    2. ``due`` pops that day's items in schedule order.
    3. ``reset`` clears the bag for a new run.

Risk/Assumptions:
    Fill dates must land on calendar keys the engine walks (same as Simulator).
    Due fills always release; there is no fill-bar recheck.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

import pandas as pd

from trade.backtester_.event_driven.enums import PositionEffect
from trade.backtester_.event_driven.ids import StrategyKey
from trade.helpers.Logging import setup_logger
from trade.helpers.helper_types import FrozenTypeValidationMixin

logger = setup_logger(__name__)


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


class SignalDelayBag:
    """Park signals until their fill date (engine-owned ``tplusn`` queue).

    Creation and open-beats-close stay on ``BookSignalSource``. This class only
    schedules and releases. Immediate signals never enter the bag.
    """

    def __init__(self) -> None:
        """Start with an empty pending book."""
        self._pending: Dict[pd.Timestamp, List[PendingSignal]] = {}

    def reset(self) -> None:
        """Drop every pending signal."""
        self._pending = {}
        logger.info("SignalDelayBag reset")

    def schedule(self, item: PendingSignal, exec_ts: pd.Timestamp) -> None:
        """Park a signal to emit on ``exec_ts``.

        Args:
            item: Open or close produced on the signal bar.
            exec_ts: Strategy calendar date when the fill is due.
        """
        self._pending.setdefault(pd.Timestamp(exec_ts), []).append(item)
        logger.info(
            "SignalDelayBag schedule key=%s effect=%s due=%s",
            item.key,
            item.pos_effect.value,
            pd.Timestamp(exec_ts).date(),
        )

    def due(self, ts: pd.Timestamp) -> List[PendingSignal]:
        """Pop and return every signal due on ``ts``.

        Args:
            ts: Fill date being processed.

        Returns:
            Signals to emit today, in schedule order.
        """
        items = list(self._pending.pop(pd.Timestamp(ts), []))
        if items:
            logger.info("SignalDelayBag due date=%s n=%s", pd.Timestamp(ts).date(), len(items))
        return items

    def cancel_all(self) -> None:
        """Cancel every pending signal (same as ``reset``; named for clarity)."""
        self.reset()
