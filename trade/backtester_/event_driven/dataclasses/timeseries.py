"""Dated market snapshots (AtTime) for every product.

Comment density: domain policy

An AtTime record is the session context for one ``TradeID``. ``close`` /
``get_price()`` is the fill/mark number; the rest (bid/ask, spots, Greeks)
is for sizing, review, and slippage. Equity and option package shapes share
``AtTimeBase``; routing lives on ``BacktestMarketData``.

Core Dataclasses:
    AtTimeBase: Shared price fields and ``get_price`` / ``get_spread``.
    AtTimeEquity: Equity session snapshot keyed by ``&L:EQ:`` / ``&S:EQ:``.
    AtTimeOption: One option leg inside a package snapshot.
    AtTimePosition: Option package session snapshot (net premium and Greeks).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Optional, Tuple

import pandas as pd

from trade.backtester_.event_driven.enums import EquityPriceSeries
from trade.backtester_.event_driven.ids import TradeID
from trade.helpers.helper_types import FrozenTypeValidationMixin


@dataclass(frozen=True, kw_only=True)
class AtTimeBase(FrozenTypeValidationMixin):
    """Shared dated quote fields for any product.

    Attributes:
        trade_id: Instrument id (equity ``EQ:`` or option package).
        date: Normalized session date for this snapshot.
        close: Session close (or package net close) used as the default print.
        bid: Bid when available; None when the product has no bid.
        ask: Ask when available; None when the product has no ask.
        midpoint: Mid when available; None when unknown.
        use_price: Which field ``get_price`` returns (``close``, ``bid``,
            ``ask``, or ``midpoint``). Equity defaults to ``close``; option
            packages stamp ``OptionUsePrice`` (default midpoint).
    """

    trade_id: TradeID
    date: pd.Timestamp
    close: float
    bid: Optional[float] = None
    ask: Optional[float] = None
    midpoint: Optional[float] = None
    use_price: str = "close"

    def get_price(self) -> float:
        """Return the price selected by ``use_price``.

        Returns:
            The chosen quote field as a float.

        Raises:
            ValueError: When ``use_price`` is not a known field name, or the
                chosen field is missing (None).
        """
        key = str(self.use_price).strip().lower()
        if key == "close":
            return float(self.close)
        if key == "bid":
            if self.bid is None:
                raise ValueError("AtTimeBase.bid is None; cannot get_price('bid')")
            return float(self.bid)
        if key == "ask":
            if self.ask is None:
                raise ValueError("AtTimeBase.ask is None; cannot get_price('ask')")
            return float(self.ask)
        if key == "midpoint":
            if self.midpoint is None:
                raise ValueError(
                    "AtTimeBase.midpoint is None; cannot get_price('midpoint')"
                )
            return float(self.midpoint)
        raise ValueError(f"Invalid use_price value: {self.use_price!r}")

    def get_spread(self) -> float:
        """Return ask minus bid when both are valid; otherwise 0.0.

        Returns:
            Non-negative spread, or 0.0 when bid/ask are missing or invalid.
        """
        if self.bid is None or self.ask is None:
            return 0.0
        bid = float(self.bid)
        ask = float(self.ask)
        if bid <= 0 or ask <= 0 or ask < bid:
            return 0.0
        return ask - bid


@dataclass(frozen=True, kw_only=True)
class AtTimeEquity(AtTimeBase):
    """Equity session snapshot for an ``EQ:`` TradeID.

    Attributes:
        price_series: Which close family ``close`` was taken from for this run.
        spot: Auto-adjusted / spot close on this date when loaded; else None.
        chain_spot: Split-factor-linked close on this date when loaded; else None.
    """

    price_series: EquityPriceSeries
    spot: Optional[float] = None
    chain_spot: Optional[float] = None


@dataclass(frozen=True, kw_only=True)
class AtTimeOption(AtTimeBase):
    """One option leg inside a package AtTime.

    Attributes:
        opttick: Canonical option tick for this leg.
        side: ``L`` or ``S`` as carried on the TradeID.
        strike: Dated strike when known.
        expiry: Dated expiry when known.
        delta: Per-contract leg delta (vendor per-share × 100) when known.
        gamma: Per-contract leg gamma when known.
        vega: Per-contract leg vega when known.
        theta: Per-contract leg theta when known.
    """

    opttick: str
    side: str
    strike: Optional[float] = None
    expiry: Optional[pd.Timestamp] = None
    delta: Optional[float] = None
    gamma: Optional[float] = None
    vega: Optional[float] = None
    theta: Optional[float] = None


@dataclass(frozen=True, kw_only=True)
class AtTimePosition(AtTimeBase):
    """Option package session snapshot for a non-equity ``TradeID``.

    Net premium and Greeks are package-level (signed legs already combined)
    and contract-scaled (vendor per-share × 100) when produced by
    ``OptionTimeseriesSource``. Ordinary fills and marks use ``get_price()``
    (honors stamped ``use_price``). ``.close`` is always the Midpoint/Close
    session print in per-contract dollars. Spot / chain_spot stay per-share.
    Missing required legs make the whole snapshot unavailable upstream
    (callers see None).

    Attributes:
        delta: Per-contract net package delta when known.
        gamma: Per-contract net package gamma when known.
        vega: Per-contract net package vega when known.
        theta: Per-contract net package theta when known.
        spot: Underlier spot on this date when known (unscaled).
        chain_spot: Underlier chain_spot on this date when known (unscaled).
        legs: Per-leg snapshots in TradeID order.
        skips: Named skip diagnostics from the loader (opaque to fills).
    """

    delta: Optional[float] = None
    gamma: Optional[float] = None
    vega: Optional[float] = None
    theta: Optional[float] = None
    spot: Optional[float] = None
    chain_spot: Optional[float] = None
    legs: Tuple[AtTimeOption, ...] = ()
    skips: Mapping[str, Any] = field(default_factory=dict)
