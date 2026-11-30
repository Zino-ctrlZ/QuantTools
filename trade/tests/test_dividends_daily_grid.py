"""Regression tests for request-window daily dividend grids."""

from __future__ import annotations

import pandas as pd
import pytest

from trade.datamanager.market_data_helpers.dividends import (
    DIVIDEND_DAILY_GRID_START,
    resample_dividends_to_daily,
)


def _quarterly_divs(
    first: str = "1995-03-15",
    periods: int = 24,
    amount: float = 0.25,
) -> pd.Series:
    """Build a synthetic quarterly ex-dividend series from an exact first print."""
    start = pd.Timestamp(first)
    idx = pd.DatetimeIndex([start + pd.DateOffset(months=3 * i) for i in range(periods)])
    return pd.Series(amount, index=idx, name="amount")


def test_pre_first_print_window_is_zero_filled_not_empty() -> None:
    """Windows entirely before the first print return zeros, not an empty series."""
    divs = _quarterly_divs(first="1995-03-15", periods=20)
    daily = resample_dividends_to_daily(
        divs,
        grid_start="1993-01-29",
        grid_end="1994-12-31",
    )
    assert not daily.empty
    assert daily.index.min().strftime("%Y-%m-%d") >= "1993-01-29"
    assert daily.index.max().strftime("%Y-%m-%d") <= "1994-12-31"
    assert (daily == 0.0).all()


def test_spy_style_early_tip_covers_1993_to_1998() -> None:
    """Listing-era tips before 1999 stay non-empty after resample (SPY-style)."""
    first_print = "1993-03-19"
    divs = _quarterly_divs(first=first_print, periods=40)
    daily = resample_dividends_to_daily(
        divs,
        grid_start="1993-01-29",
        grid_end="1998-12-31",
    )
    assert not daily.empty
    assert daily.index.min().strftime("%Y-%m-%d") == "1993-01-29"
    assert daily.index.max().strftime("%Y-%m-%d") <= "1998-12-31"
    ## Days before first print are zero; later days carry the last print.
    prior = daily.loc[daily.index < first_print]
    after = daily.loc[daily.index >= first_print]
    assert float(prior.sum()) == 0.0
    assert float(after.max()) == pytest.approx(0.25)


def test_legacy_default_grid_start_still_1999_when_omitted() -> None:
    """Omitting grid_start keeps the legacy DIVIDEND_DAILY_GRID_START floor."""
    divs = _quarterly_divs(first="1995-03-15", periods=40)
    daily = resample_dividends_to_daily(divs, grid_end="2000-01-10")
    assert daily.index.min().strftime("%Y-%m-%d") >= DIVIDEND_DAILY_GRID_START


def test_empty_schedule_zero_fills_request_window() -> None:
    """Empty vendor schedules still produce a zero B-day series for the window."""
    empty = pd.Series(dtype=float)
    daily = resample_dividends_to_daily(
        empty,
        grid_start="1993-01-29",
        grid_end="1993-02-15",
    )
    assert not daily.empty
    assert (daily == 0.0).all()
