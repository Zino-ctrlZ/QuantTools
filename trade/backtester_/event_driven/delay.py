"""Engine-owned delay bag for ``tplusn`` signal fills.

Mirrors the simulator ``OrderManager``: park a ready-to-emit signal under its
fill date, then pop due items on that date. Immediate (``tplusn=0``) signals
never enter this bag.

Comment density: orchestration

Core Classes:
    PendingSignal: Re-exported from ``dataclasses.delay``.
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

from typing import Dict, List

import pandas as pd

from trade.backtester_.event_driven.dataclasses.delay import PendingSignal
from trade.helpers.Logging import setup_logger

logger = setup_logger(__name__)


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
