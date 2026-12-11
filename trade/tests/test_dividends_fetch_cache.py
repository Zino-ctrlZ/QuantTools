"""Regression tests for dividend vendor failures versus genuine no-dividend answers.

A failed OpenBB call must never be written into the persistent dividend cache, because
a cached zero hides real dividends for up to seven days. A ticker that truly has no
dividend history must still be cached as zero, so the vendor is not queried every time.
Each test replaces the vendor endpoint, the on-disk cache, and the critical log sink, so
the tests never touch the network or the real cache files.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Tuple, Union

import pandas as pd
import pytest

from trade.datamanager.market_data_helpers import dividends as div

## Message text taken from a real failed call during the curl_cffi incident (2026-12-11).
_BROKEN_LIBRARY_ERROR = (
    "[Unexpected Error] -> ImportError -> cannot import name 'normalize_browser_type' "
    "from 'curl_cffi.requests.impersonate'"
)
## Message text taken from a real OpenBB response for a ticker with no dividend history.
_NO_DIVIDEND_ERROR = "[Error] -> Error getting data for TSLA: No dividend data found for TSLA"


class _FakeDividendEndpoint:
    """Stand-in for ``obb.equity.fundamental.dividends`` that replays one outcome or per-symbol outcomes.

    Attributes:
        outcome: A DataFrame/Exception for every symbol, or a dict mapping symbol -> outcome.
        calls: Every symbol the endpoint was asked for, in call order.
    """

    def __init__(
        self,
        outcome: Union[pd.DataFrame, Exception, Dict[str, Union[pd.DataFrame, Exception]]],
    ) -> None:
        """Store the outcome to replay and start an empty call log.

        Args:
            outcome: DataFrame or exception for every symbol, or a per-symbol mapping.
        """
        self.outcome = outcome
        self.calls: List[str] = []

    def __call__(self, symbol: str, provider: str) -> Any:
        """Record the call and return or raise the stored outcome.

        Args:
            symbol: Ticker passed by the code under test.
            provider: Vendor provider name, ignored by the fake.

        Returns:
            Object with a ``to_df`` method that returns a copy of the stored frame.

        Raises:
            Exception: The stored exception, when the outcome is an exception.
        """
        self.calls.append(symbol)
        result = self.outcome[symbol] if isinstance(self.outcome, dict) else self.outcome
        if isinstance(result, Exception):
            raise result
        frame = result
        return SimpleNamespace(to_df=lambda: frame.copy())


@pytest.fixture
def isolated_dividend_state(monkeypatch: pytest.MonkeyPatch) -> Tuple[Dict[Tuple[str, bool], Any], List[Dict[str, Any]]]:
    """Swap the disk cache, caching switch, and critical log sink for in-memory fakes.

    Args:
        monkeypatch: Pytest fixture used to replace module globals for one test.

    Returns:
        Tuple of the in-memory cache dict and the list that collects critical log calls.
    """
    cache: Dict[Tuple[str, bool], Any] = {}
    critical: List[Dict[str, Any]] = []
    monkeypatch.setattr(div, "DIVIDEND_CACHE", cache)
    monkeypatch.setattr(div, "get_enable_caching", lambda: True)
    monkeypatch.setattr(
        div,
        "log_critical_issue",
        lambda message, **kwargs: critical.append({"message": message, **kwargs}),
    )
    return cache, critical


def _install_endpoint(monkeypatch: pytest.MonkeyPatch, endpoint: _FakeDividendEndpoint) -> None:
    """Point the dividends module at a fake OpenBB object that uses ``endpoint``.

    Args:
        monkeypatch: Pytest fixture used to replace the module-level ``obb`` name.
        endpoint: Fake endpoint that records calls and replays the chosen outcome.
    """
    fake_obb = SimpleNamespace(
        equity=SimpleNamespace(fundamental=SimpleNamespace(dividends=endpoint))
    )
    monkeypatch.setattr(div, "obb", fake_obb)


def test_vendor_failure_returns_zeros_and_is_not_cached(
    monkeypatch: pytest.MonkeyPatch,
    isolated_dividend_state: Tuple[Dict[Tuple[str, bool], Any], List[Dict[str, Any]]],
) -> None:
    """A broken vendor call returns zeros for this call, logs critically, and retries next time."""
    cache, critical = isolated_dividend_state
    endpoint = _FakeDividendEndpoint(RuntimeError(_BROKEN_LIBRARY_ERROR))
    _install_endpoint(monkeypatch, endpoint)

    series, cacheable = div._get_div_schedule_with_status("AAPL", filter_specials=False)

    assert cacheable is False
    assert (series == 0.0).all()
    assert ("AAPL", False) not in cache
    assert len(critical) == 1
    assert critical[0]["extra"]["ticker"] == "AAPL"
    assert critical[0]["extra"]["error_type"] == "RuntimeError"

    div._get_div_schedule_with_status("AAPL", filter_specials=False)
    assert endpoint.calls == ["AAPL", "AAPL"], "A failed fetch must be retried on the next call."


def test_no_dividend_marker_is_cached_as_zero(
    monkeypatch: pytest.MonkeyPatch,
    isolated_dividend_state: Tuple[Dict[Tuple[str, bool], Any], List[Dict[str, Any]]],
) -> None:
    """A ticker with no dividend history is cached as zero once control SPY confirms vendor health."""
    cache, critical = isolated_dividend_state
    spy_frame = pd.DataFrame({"ex_dividend_date": ["2025-09-19"], "amount": [1.75]})
    endpoint = _FakeDividendEndpoint({"TSLA": Exception(_NO_DIVIDEND_ERROR), "SPY": spy_frame})
    _install_endpoint(monkeypatch, endpoint)

    series, cacheable = div._get_div_schedule_with_status("TSLA", filter_specials=False)

    assert cacheable is True
    assert (series == 0.0).all()
    assert ("TSLA", False) in cache
    assert critical == []
    assert endpoint.calls == ["TSLA", "SPY"]

    div._get_div_schedule_with_status("TSLA", filter_specials=False)
    assert endpoint.calls == ["TSLA", "SPY"], "A genuine zero answer must be served from the cache."


def test_no_dividend_marker_with_failed_control_is_not_cached(
    monkeypatch: pytest.MonkeyPatch,
    isolated_dividend_state: Tuple[Dict[Tuple[str, bool], Any], List[Dict[str, Any]]],
) -> None:
    """If both the target ticker and control SPY return no dividends, treat it as an outage."""
    cache, critical = isolated_dividend_state
    endpoint = _FakeDividendEndpoint(Exception(_NO_DIVIDEND_ERROR))
    _install_endpoint(monkeypatch, endpoint)

    series, cacheable = div._get_div_schedule_with_status("AAPL", filter_specials=False)

    assert cacheable is False
    assert (series == 0.0).all()
    assert ("AAPL", False) not in cache
    assert len(critical) == 1
    assert endpoint.calls == ["AAPL", "SPY"]


def test_control_ticker_itself_returning_no_dividends_is_not_cached(
    monkeypatch: pytest.MonkeyPatch,
    isolated_dividend_state: Tuple[Dict[Tuple[str, bool], Any], List[Dict[str, Any]]],
) -> None:
    """If SPY itself returns no dividends, treat it as an outage without a redundant second SPY call."""
    cache, critical = isolated_dividend_state
    endpoint = _FakeDividendEndpoint(Exception(_NO_DIVIDEND_ERROR))
    _install_endpoint(monkeypatch, endpoint)

    series, cacheable = div._get_div_schedule_with_status("SPY", filter_specials=False)

    assert cacheable is False
    assert (series == 0.0).all()
    assert ("SPY", False) not in cache
    assert len(critical) == 1
    assert endpoint.calls == ["SPY"]


def test_successful_fetch_is_cached_and_returns_amounts(
    monkeypatch: pytest.MonkeyPatch,
    isolated_dividend_state: Tuple[Dict[Tuple[str, bool], Any], List[Dict[str, Any]]],
) -> None:
    """A normal vendor response returns its amounts, is cached, and is not re-fetched."""
    cache, critical = isolated_dividend_state
    frame = pd.DataFrame(
        {"ex_dividend_date": ["2020-02-07", "2020-05-08"], "amount": [0.77, 0.82]}
    )
    endpoint = _FakeDividendEndpoint(frame)
    _install_endpoint(monkeypatch, endpoint)

    series, cacheable = div._get_div_schedule_with_status("AAPL", filter_specials=False)

    assert cacheable is True
    assert list(series.values) == [0.77, 0.82]
    assert ("AAPL", False) in cache
    assert critical == []

    div._get_div_schedule_with_status("AAPL", filter_specials=False)
    assert endpoint.calls == ["AAPL"]


def test_empty_vendor_frame_is_treated_as_no_dividends(
    monkeypatch: pytest.MonkeyPatch,
    isolated_dividend_state: Tuple[Dict[Tuple[str, bool], Any], List[Dict[str, Any]]],
) -> None:
    """An empty vendor response is cached as zero once control SPY confirms vendor health."""
    cache, critical = isolated_dividend_state
    spy_frame = pd.DataFrame({"ex_dividend_date": ["2025-09-19"], "amount": [1.75]})
    endpoint = _FakeDividendEndpoint(
        {"GLD": pd.DataFrame(columns=["ex_dividend_date", "amount"]), "SPY": spy_frame}
    )
    _install_endpoint(monkeypatch, endpoint)

    series, cacheable = div._get_div_schedule_with_status("GLD", filter_specials=False)

    assert cacheable is True
    assert (series == 0.0).all()
    assert ("GLD", False) in cache
    assert critical == []
    assert endpoint.calls == ["GLD", "SPY"]


def test_daily_status_reports_failure_to_the_market_layer(
    monkeypatch: pytest.MonkeyPatch,
    isolated_dividend_state: Tuple[Dict[Tuple[str, bool], Any], List[Dict[str, Any]]],
) -> None:
    """The daily path returns zeros on the request window and flags a failed fetch as uncacheable."""
    cache, _critical = isolated_dividend_state
    endpoint = _FakeDividendEndpoint(RuntimeError(_BROKEN_LIBRARY_ERROR))
    _install_endpoint(monkeypatch, endpoint)

    daily, cacheable = div.get_daily_dividends_with_cache_status(
        "AAPL", start="2020-01-02", end="2020-01-10"
    )

    assert cacheable is False
    assert (daily == 0.0).all()
    assert daily.index.min().strftime("%Y-%m-%d") == "2020-01-02"
    assert daily.index.max().strftime("%Y-%m-%d") == "2020-01-10"
    assert len(cache) == 0


def test_public_get_div_schedule_keeps_series_only_contract(
    monkeypatch: pytest.MonkeyPatch,
    isolated_dividend_state: Tuple[Dict[Tuple[str, bool], Any], List[Dict[str, Any]]],
) -> None:
    """The public ``get_div_schedule`` still returns a plain Series, not a tuple."""
    _cache, _critical = isolated_dividend_state
    frame = pd.DataFrame({"ex_dividend_date": ["2020-02-07"], "amount": [0.77]})
    _install_endpoint(monkeypatch, _FakeDividendEndpoint(frame))

    result: Optional[pd.Series] = div.get_div_schedule("AAPL", filter_specials=False)

    assert isinstance(result, pd.Series)
    assert list(result.values) == [0.77]
