"""Package-frame row helpers and equity-option contract scaling.

Vendor premiums and Greeks are per-share. ``CONTRACT_MULTIPLIER`` (100)
converts them to per-contract units at the ``close`` / ``get_at_time``
boundary. Spot / chain_spot stay unscaled.

Core Constants:
    CONTRACT_MULTIPLIER: Equity-option size applied to premiums and Greeks.

Core Types:
    OptionPackageFrameLoader: Test-only ``trade_id -> DataFrame | None``.

Core Functions:
    scale_contract_unit: Per-share → per-contract multiply.
    cell_float / row_at_session / session_close_from_row / premium_from_row:
        Column and session lookups on package or leg frames.
"""

from __future__ import annotations

from typing import Callable, Optional

import pandas as pd

from trade.backtester_.event_driven.enums import OptionUsePrice
from trade.backtester_.event_driven.ids import TradeID

## Equity-option contract size: vendor quotes/Greeks are per-share; we expose
## per-contract dollars / share-equivalent Greeks to the rest of the engine.
CONTRACT_MULTIPLIER: float = 100.0

## Test override only. Production uses ``OptionTimeseriesSource._build_package_frame``.
OptionPackageFrameLoader = Callable[[TradeID], Optional[pd.DataFrame]]


def scale_contract_unit(value: Optional[float]) -> Optional[float]:
    """Multiply a per-share premium or Greek by ``CONTRACT_MULTIPLIER``.

    Args:
        value: Vendor per-share number, or None.

    Returns:
        Per-contract value, or None when ``value`` is None.
    """
    if value is None:
        return None
    return float(value) * CONTRACT_MULTIPLIER


def cell_float(row: pd.Series, *names: str) -> Optional[float]:
    """Return the first present finite float among ``names`` on ``row``, or None.

    Args:
        row: One DataFrame row.
        names: Column names to try in order.

    Returns:
        Float value, or None when missing / non-finite.
    """
    for name in names:
        if name not in row.index:
            continue
        value = row[name]
        if pd.isna(value):
            continue
        try:
            return float(value)
        except (TypeError, ValueError):
            continue
    return None


def row_at_session(
    frame: pd.DataFrame,
    session: pd.Timestamp,
) -> Optional[pd.Series]:
    """Exact-date row from ``frame``, or None when the session is missing.

    Args:
        frame: Package or leg frame with a normalized DatetimeIndex.
        session: Normalized session date.

    Returns:
        The row Series, or None.
    """
    if session not in frame.index:
        return None
    row = frame.loc[session]
    if isinstance(row, pd.DataFrame):
        row = row.iloc[0]
    return row


def session_close_from_row(row: pd.Series) -> Optional[float]:
    """Required session print: Midpoint when present, else Close.

    Args:
        row: Package or leg frame row.

    Returns:
        Finite close float, or None when neither column is usable.
    """
    midpoint = cell_float(row, "Midpoint", "midpoint")
    if midpoint is not None:
        return midpoint
    return cell_float(row, "Close", "close")


def premium_from_row(
    row: pd.Series,
    use_price: OptionUsePrice,
) -> Optional[float]:
    """Pick the run's option quote field from a package or leg row.

    ``CLOSE`` and missing-mid ``MIDPOINT`` fall back to Midpoint then Close
    (same as the required ``AtTime.close`` stamp). Bid/ask return None when
    that column is missing.

    Args:
        row: Package or leg frame row.
        use_price: Which quote field the run selected.

    Returns:
        Chosen premium, or None when unavailable.
    """
    if use_price is OptionUsePrice.BID:
        return cell_float(row, "Closebid", "closebid", "Bid", "bid")
    if use_price is OptionUsePrice.ASK:
        return cell_float(row, "Closeask", "closeask", "Ask", "ask")
    if use_price is OptionUsePrice.MIDPOINT:
        midpoint = cell_float(row, "Midpoint", "midpoint")
        if midpoint is not None:
            return midpoint
        return cell_float(row, "Close", "close")
    return session_close_from_row(row)
