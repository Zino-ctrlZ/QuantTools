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


def test_irregular_cadence_carries_last_amount_forward() -> None:
    """An irregular schedule must not raise a KeyError and must keep the last amount.

    Prints spaced 10 days apart fall outside every known cadence band, so
    ``infer_frequency`` labels the schedule ``irregular``. Before the fix that label had no
    ``FREQ_MAP`` entry and the resampler raised ``KeyError: 'irregular'``.
    """
    idx = pd.DatetimeIndex(["2019-01-01", "2019-01-11", "2019-01-21", "2019-01-31", "2019-02-10"])
    divs = pd.Series(0.5, index=idx, name="amount")
    daily = resample_dividends_to_daily(
        divs,
        grid_start="2019-02-11",
        grid_end="2019-03-29",
    )
    assert not daily.empty
    assert (daily == 0.5).all(), "The last amount must carry forward, not drop to zero."


def test_two_payment_history_is_not_carried_forward_after_discontinuation() -> None:
    """Two prints are a quarterly cadence, so discontinuation still applies after the last print.

    Before the fix, the NaN first gap tied with the one real gap, so the label fell to
    ``irregular``. That skipped the discontinuation test and carried 0.5 forward to the end of
    the grid. A quarterly label keeps the 0.5 between the two prints and zeros it afterwards.
    """
    idx = pd.DatetimeIndex(["2019-01-15", "2019-04-15"])
    divs = pd.Series(0.5, index=idx, name="amount")
    daily = resample_dividends_to_daily(
        divs,
        grid_start="2019-01-02",
        grid_end="2019-12-31",
    )
    assert (daily.loc["2019-01-15":"2019-04-15"] == 0.5).all()
    assert (daily.loc["2019-04-16":"2019-12-31"] == 0.0).all(), "Dividends must stop after the last print."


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
