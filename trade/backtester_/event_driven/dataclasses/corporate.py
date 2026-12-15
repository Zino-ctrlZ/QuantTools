"""Corporate-event record for the event-driven package.

Core Dataclasses:
    CorporateEvent: Dated underlier event (shape only until subtypes land).
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from trade.helpers.helper import to_datetime


@dataclass(frozen=True, slots=True)
class CorporateEvent:
    """Minimal corporate-event record keyed by underlier and ex-date.

    Concrete split / dividend / merger subtypes arrive when comprehensive
    corporate wiring returns. This base is enough for the empty source seam.

    Attributes:
        symbol: Underlier ticker.
        ex_date: Session the event applies (entitlement morning).
    """

    symbol: str
    ex_date: pd.Timestamp

    def __post_init__(self) -> None:
        """Normalize symbol and ex-date.

        Raises:
            ValueError: When ``symbol`` is empty.
        """
        symbol = str(self.symbol).strip().upper()
        if not symbol:
            raise ValueError("CorporateEvent.symbol must be non-empty")
        object.__setattr__(self, "symbol", symbol)
        object.__setattr__(
            self, "ex_date", pd.Timestamp(to_datetime(self.ex_date)).normalize()
        )
