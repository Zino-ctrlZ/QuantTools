"""Regression tests for option dividend projection on an irregular cadence.

An irregular payment history has no steady spacing, so ``classify_frequency``
labels it ``irregular``. That label has no ``FREQ_MAP`` entry, so before the fix
the projection and discrete-dividend paths raised ``KeyError: 'irregular'``.

The chosen policy is to assume quarterly payments that repeat the last printed
amount, and to log a warning. The histories below are synthetic, so these tests
never touch the network or the on-disk dividend caches.
"""

from __future__ import annotations

from datetime import date, datetime
from unittest.mock import MagicMock

import pandas as pd
import pytest

from trade.optionlib.assets import dividend as dividend_module
from trade.optionlib.assets.dividend import (
    _dual_project_dividends,
    _projection_frequency,
    infer_frequency,
    project_dividends,
)


def _irregular_history() -> pd.DataFrame:
    """Return five payments spaced 10 days apart, which fits no named cadence.

    Returns:
        DataFrame indexed by ex-date with an ``amount`` column of 0.5 per payment.
    """
    dates = pd.to_datetime(["2019-01-01", "2019-01-11", "2019-01-21", "2019-01-31", "2019-02-10"])
    return pd.DataFrame({"amount": [0.5] * len(dates)}, index=dates)


def _quarterly_history() -> pd.DataFrame:
    """Return four payments roughly three months apart, a regular quarterly cadence.

    Returns:
        DataFrame indexed by ex-date with an ``amount`` column of 0.5 per payment.
    """
    dates = pd.to_datetime(["2019-01-15", "2019-04-15", "2019-07-15", "2019-10-15"])
    return pd.DataFrame({"amount": [0.5] * len(dates)}, index=dates)


## Quarterly dates after the last print (2019-02-10) that fall before the 2020-03-01 end date.
EXPECTED_PROJECTED_DATES = [date(2019, 5, 10), date(2019, 8, 10), date(2019, 11, 10), date(2020, 2, 10)]


def test_infer_frequency_keeps_irregular_label_for_datamanager_resampler() -> None:
    """``infer_frequency`` still reports ``irregular``, which the datamanager resampler depends on."""
    assert infer_frequency(_irregular_history()) == "irregular"


def test_infer_frequency_two_payments_is_quarterly_not_irregular() -> None:
    """Two payments three months apart label as quarterly, not irregular.

    The first row's NaN gap must be dropped before the mode. Otherwise the NaN label ties
    with the one real gap and the tie breaks toward ``irregular``.
    """
    two = pd.DataFrame({"amount": [0.5, 0.5]}, index=pd.to_datetime(["2019-01-15", "2019-04-15"]))
    assert infer_frequency(two) == "quarterly"


def test_infer_frequency_single_payment_returns_none() -> None:
    """A single payment has no gap to label, so ``infer_frequency`` returns None."""
    one = pd.DataFrame({"amount": [0.5]}, index=pd.to_datetime(["2019-01-15"]))
    assert infer_frequency(one) is None


def test_projection_frequency_single_payment_falls_back_to_quarterly(monkeypatch: pytest.MonkeyPatch) -> None:
    """A single payment projects as quarterly with a warning, so the option models never receive None."""
    warning = MagicMock()
    monkeypatch.setattr(dividend_module.logger, "warning", warning)
    one = pd.DataFrame({"amount": [0.5]}, index=pd.to_datetime(["2019-01-15"]))

    assert _projection_frequency(one, source="test") == "quarterly"
    warning.assert_called_once()


def test_projection_frequency_maps_irregular_to_quarterly_with_warning(monkeypatch: pytest.MonkeyPatch) -> None:
    """Option models get a ``FREQ_MAP`` key for an irregular history, and the fallback is logged."""
    warning = MagicMock()
    monkeypatch.setattr(dividend_module.logger, "warning", warning)

    assert _projection_frequency(_irregular_history(), source="test") == "quarterly"
    warning.assert_called_once()


def test_projection_frequency_regular_quarterly_does_not_warn(monkeypatch: pytest.MonkeyPatch) -> None:
    """A regular quarterly history keeps its label and does not trigger the irregular warning."""
    warning = MagicMock()
    monkeypatch.setattr(dividend_module.logger, "warning", warning)

    assert _projection_frequency(_quarterly_history(), source="test") == "quarterly"
    warning.assert_not_called()


def test_project_dividends_irregular_steps_quarterly_from_last_amount(monkeypatch: pytest.MonkeyPatch) -> None:
    """Projection on an irregular history steps quarterly from the last print and repeats its amount."""
    monkeypatch.setattr(dividend_module.logger, "warning", MagicMock())

    dividends, dates, last_date = project_dividends(
        valuation_date=datetime(2019, 3, 1),
        end_date=datetime(2020, 3, 1),
        div_history=_irregular_history(),
        inferred_growth_rate=0.0,
    )

    assert last_date == date(2019, 2, 10)
    assert list(dates) == EXPECTED_PROJECTED_DATES
    assert list(dividends) == pytest.approx([0.5] * len(EXPECTED_PROJECTED_DATES))


def test_dual_project_dividends_irregular_steps_quarterly_from_last_amount(monkeypatch: pytest.MonkeyPatch) -> None:
    """The dual projection on an irregular history projects the same quarterly dates after the last print."""
    monkeypatch.setattr(dividend_module.logger, "warning", MagicMock())

    dividends, dates, last_date = _dual_project_dividends(
        valuation_date=datetime(2019, 3, 1),
        end_date=datetime(2020, 3, 1),
        div_history=_irregular_history(),
        inferred_growth_rate=0.0,
    )

    assert last_date == date(2019, 2, 10)
    assert list(dates) == EXPECTED_PROJECTED_DATES
    assert list(dividends) == pytest.approx([0.5] * len(EXPECTED_PROJECTED_DATES))
