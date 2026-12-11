"""Compare two backtest results for optional Simulator cross-checks.

Used when a long-only story is meant to line up between the event-driven
engine and ``Simulator``. Divergences name the first date that disagrees so
failures are easy to triage.

Core Functions:
    assert_close_results: Compare equity, cash, trades, skips, and open counts.
"""

from __future__ import annotations

from dataclasses import is_dataclass, replace
from typing import Any, Optional, Protocol, runtime_checkable

import pandas as pd


@runtime_checkable
class ResultLike(Protocol):
    """Minimal result surface shared by ``SimulationResult`` and future ED results."""

    @property
    def equity(self) -> pd.Series:
        """Portfolio worth each day."""

    @property
    def cash(self) -> pd.Series:
        """Cash held each day."""

    @property
    def trades_df(self) -> pd.DataFrame:
        """One row per completed trade."""

    @property
    def skipped(self) -> pd.DataFrame:
        """Blocked or shrunk opens."""

    @property
    def n_open(self) -> pd.Series:
        """Open position count each day."""

    @property
    def num_trades(self) -> int:
        """Completed round-trip count."""


def _first_divergent_date(left: pd.Series, right: pd.Series, *, rtol: float, atol: float) -> Optional[pd.Timestamp]:
    """Return the first index where two series disagree, after aligning on the union.

    Args:
        left: First series.
        right: Second series.
        rtol: Relative tolerance for floating compares.
        atol: Absolute tolerance for floating compares.

    Returns:
        First disagreeing timestamp, or None when aligned values match.
    """
    aligned = pd.concat([left.rename("a"), right.rename("b")], axis=1, join="outer")
    if aligned.empty:
        return None
    for ts, row in aligned.iterrows():
        a, b = row["a"], row["b"]
        if pd.isna(a) and pd.isna(b):
            continue
        if pd.isna(a) or pd.isna(b):
            return pd.Timestamp(ts)
        if not abs(float(a) - float(b)) <= max(atol, rtol * max(abs(float(a)), abs(float(b)))):
            return pd.Timestamp(ts)
    return None


def _frame_key_columns(frame: pd.DataFrame) -> list[str]:
    """Pick stable columns for a trades or skips frame comparison."""
    preferred = [
        "date",
        "strategy_key",
        "ticker",
        "action",
        "side",
        "notional",
        "return_pct",
        "pnl",
        "reason",
        "requested_notional",
        "filled_notional",
        "available_cash",
        "close_reason",
    ]
    return [c for c in preferred if c in frame.columns]


def assert_close_results(
    left: ResultLike,
    right: ResultLike,
    *,
    rtol: float = 1e-9,
    atol: float = 1e-9,
) -> None:
    """Assert two results match on equity, cash, trades, skips, and open counts.

    Args:
        left: First result (often event-driven).
        right: Second result (often Simulator).
        rtol: Relative tolerance for series compares.
        atol: Absolute tolerance for series compares.

    Raises:
        AssertionError: On the first mismatch, naming the series and date.
    """
    if int(left.num_trades) != int(right.num_trades):
        raise AssertionError(f"num_trades diverge: left={left.num_trades} right={right.num_trades}")

    for label, a, b in (
        ("equity", left.equity, right.equity),
        ("cash", left.cash, right.cash),
        ("n_open", left.n_open, right.n_open),
    ):
        ## Empty exposure tracking yields empty n_open on both sides — treat as match.
        if len(a) == 0 and len(b) == 0:
            continue
        bad = _first_divergent_date(a, b, rtol=rtol, atol=atol)
        if bad is not None:
            left_v = a.get(bad, float("nan")) if bad in a.index else float("nan")
            right_v = b.get(bad, float("nan")) if bad in b.index else float("nan")
            raise AssertionError(
                f"{label} diverge at {bad.date()}: left={left_v} right={right_v}"
            )

    left_trades = left.trades_df.reset_index(drop=True)
    right_trades = right.trades_df.reset_index(drop=True)
    if len(left_trades) != len(right_trades):
        raise AssertionError(
            f"trades_df row count diverge: left={len(left_trades)} right={len(right_trades)}"
        )
    trade_cols = _frame_key_columns(left_trades)
    if trade_cols:
        try:
            pd.testing.assert_frame_equal(
                left_trades[trade_cols],
                right_trades[trade_cols],
                rtol=rtol,
                atol=atol,
                check_dtype=False,
            )
        except AssertionError as exc:
            raise AssertionError(f"trades_df diverge: {exc}") from exc

    left_skips = left.skipped.reset_index(drop=True)
    right_skips = right.skipped.reset_index(drop=True)
    if len(left_skips) != len(right_skips):
        raise AssertionError(
            f"skipped row count diverge: left={len(left_skips)} right={len(right_skips)}"
        )
    skip_cols = _frame_key_columns(left_skips)
    if skip_cols and len(left_skips):
        try:
            pd.testing.assert_frame_equal(
                left_skips[skip_cols],
                right_skips[skip_cols],
                rtol=rtol,
                atol=atol,
                check_dtype=False,
            )
        except AssertionError as exc:
            raise AssertionError(f"skipped diverge: {exc}") from exc


def perturb_equity(result: Any, *, date: Optional[pd.Timestamp] = None, delta: float = 1.0) -> Any:
    """Return a shallow copy of ``result`` with one equity point shifted.

    Used by the harness to prove the cross-check fails and names the date.

    Args:
        result: A ``SimulationResult`` (or compatible object with ``eq`` / ``equity``).
        date: Timestamp to perturb; defaults to the second equity point when present.
        delta: Amount added to that equity value.

    Returns:
        The same object type with a copied equity series.

    Raises:
        ValueError: If equity is empty.
    """
    equity = result.equity.copy()
    if equity.empty:
        raise ValueError("cannot perturb an empty equity series")
    target = date if date is not None else (equity.index[1] if len(equity) > 1 else equity.index[0])
    if target not in equity.index:
        raise ValueError(f"date {target} is not on the equity index")
    equity.loc[target] = float(equity.loc[target]) + float(delta)

    ## SimulationResult stores the series on ``eq`` (frozen dataclass).
    if is_dataclass(result) and hasattr(result, "eq"):
        return replace(result, eq=equity)
    raise TypeError(f"unsupported result type for perturb: {type(result)!r}")
