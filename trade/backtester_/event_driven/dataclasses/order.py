"""Cleaned twin of EventDriven ``Order`` / ``OrderData`` for picker results.

EventDriven keeps its own ``Order`` / ``OrderData`` / TypedDict metrics for
legacy call sites. This module is the event-driven boundary: frozen records,
``TradeID`` typed package ids, and no dict-compat surface. RiskManager peels
``data.trade_id`` for the open path and discards placeholder ``quantity``;
``metrics`` / ``scores`` stay for journal and debugging.

Core Dataclasses:
    OrderData: Package shell (trade id, legs, picker close, placeholder qty).
    Metrics: Structure metrics from the scored chain / validation.
    Scores: Per-factor scores from the picker scorer.
    Order: Full picker return (result + data + metrics + scores).
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from typing import Optional, Tuple

from trade.backtester_.event_driven.enums import ResultsEnum
from trade.backtester_.event_driven.ids import TradeID


@dataclass(frozen=True, slots=True)
class Metrics:
    """Structure-level metrics attached to a picker ``Order``.

    Twin of EventDriven ``Metrics``. All fields optional so partial stamps from
    validation (DTE only) or scoring (spread ratio / OI) can coexist.

    Attributes:
        spread_pct_ratio: Bid/ask width as a fraction of mid when known.
        spread_oi: Structure open interest when known.
        min_dte: Shortest leg days-to-expiry.
        max_dte: Longest leg days-to-expiry.
        min_moneyness: Tightest moneyness across legs.
        max_moneyness: Widest moneyness across legs.
    """

    spread_pct_ratio: Optional[float] = None
    spread_oi: Optional[float] = None
    min_dte: Optional[int] = None
    max_dte: Optional[int] = None
    min_moneyness: Optional[float] = None
    max_moneyness: Optional[float] = None


@dataclass(frozen=True, slots=True)
class Scores:
    """Per-factor scores from the picker scorer.

    Twin of EventDriven ``Scores``. Used for debug / journal; sizing ignores them.

    Attributes:
        moneyness_score: Score for structure moneyness vs target band.
        dte_score: Score for DTE vs target.
        mid_score: Score for mid premium vs band.
        pct_spread_score: Score for bid/ask width.
        oi_score: Score for open interest.
        theta_burden_score: Score for theta vs mid burden.
    """

    moneyness_score: Optional[float] = None
    dte_score: Optional[float] = None
    mid_score: Optional[float] = None
    pct_spread_score: Optional[float] = None
    oi_score: Optional[float] = None
    theta_burden_score: Optional[float] = None


@dataclass(frozen=True, slots=True)
class OrderData:
    """Package payload nested inside picker ``Order``.

    Twin of EventDriven ``OrderData``. ``quantity`` is a picker placeholder —
    RiskManager sizing owns real qty via ``on_new_position``. ``close`` is the
    picker's session print when known; the engine still re-reads
    ``market_data.close`` for fills.

    Attributes:
        trade_id: Selected package id, or None on failure.
        long: Long-leg option ticks.
        short: Short-leg option ticks.
        close: Picker-stamped premium (may be None on failure).
        quantity: Placeholder package count (ignore for sizing).
    """

    trade_id: Optional[TradeID] = None
    long: Tuple[str, ...] = ()
    short: Tuple[str, ...] = ()
    close: Optional[float] = None
    quantity: int = 0


@dataclass(frozen=True, slots=True)
class Order:
    """Full picker return: status, package data, and debug metrics/scores.

    Twin of EventDriven ``Order``. Always returned from ``OrderPickerBase.pick``
    so failure reasons and partial metrics stay visible without a side channel.

    Attributes:
        result: ``ResultsEnum`` value (successful or a typed miss reason).
        data: Nested package shell (may be empty on failure).
        signal_id: Originating signal id when known.
        map_signal_id: Mapped signal id when known.
        date: Selection session date when known.
        metrics: Structure metrics for debug / journal.
        scores: Scorer breakdown for debug / journal.
    """

    result: ResultsEnum
    data: OrderData
    signal_id: Optional[str] = None
    map_signal_id: Optional[str] = None
    date: Optional[date] = None
    metrics: Optional[Metrics] = None
    scores: Optional[Scores] = None

    @property
    def ok(self) -> bool:
        """True when selection succeeded and a package ``trade_id`` is present."""
        return self.result is ResultsEnum.SUCCESSFUL and self.data.trade_id is not None


def order_data_from_trade_id(
    trade_id: TradeID,
    *,
    close: Optional[float] = None,
    quantity: int = 1,
) -> OrderData:
    """Build ``OrderData`` legs from a package ``TradeID``.

    Args:
        trade_id: Package id (long/short tokens from ``legs``).
        close: Optional picker-stamped premium.
        quantity: Placeholder qty (default 1).

    Returns:
        Frozen ``OrderData`` with long/short ticks split by side.
    """
    longs: list[str] = []
    shorts: list[str] = []
    for side, token in trade_id.legs:
        if str(token).upper().startswith("EQ:"):
            continue
        if side == "S":
            shorts.append(str(token))
        else:
            longs.append(str(token))
    return OrderData(
        trade_id=trade_id,
        long=tuple(longs),
        short=tuple(shorts),
        close=close,
        quantity=int(quantity),
    )
