"""Regression tests for the option-side dividend cache in ``trade.optionlib.utils.market_data``.

The option models read dividends through ``get_div_schedule``. That function keeps an
in-memory cache for the life of the process. Before the fix, a failed vendor call was
cached as a zero schedule and never retried, so one transient error silently zeroed a
ticker's dividends for the rest of the run.

The fixed rules mirror the datamanager loader. A successful fetch is cached. A ticker
that has never paid a dividend is cached as zeros. A failed fetch returns zeros for that
call only, is not cached, and is reported through ``log_critical_issue``.

The OpenBB client is replaced with a fake, so these tests never touch the network.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any, List, Tuple

import pandas as pd
import pytest

from trade.optionlib.utils import market_data as option_market_data

## Real text from the curl_cffi incident. A transient failure of this kind must not be cached.
_BROKEN_LIBRARY_ERROR = "ImportError: cannot import name 'normalize_browser_type' from 'curl_cffi.requests.impersonate'"
## Real OpenBB text for a ticker with no dividend history. This is a true answer, so it is cacheable.
_NO_DIVIDEND_ERROR = "[Error] -> Error getting data for TSLA: No dividend data found for TSLA"


class _FakeResult:
    """Stand-in for the OpenBB result object, which only needs to expose ``to_df``."""

    def __init__(self, frame: pd.DataFrame) -> None:
        """Hold the frame that ``to_df`` will return.

        Args:
            frame: Vendor dividend rows, as OpenBB would return them.
        """
        self._frame = frame

    def to_df(self) -> pd.DataFrame:
        """Return the held frame, the same way OpenBB converts its result."""
        return self._frame


class _FakeDividendEndpoint:
    """Counts vendor calls and returns a frame or raises per symbol (or globally)."""

    def __init__(self, outcome: Any) -> None:
        """Configure what each call returns.

        Args:
            outcome: A DataFrame/Exception for every symbol, or a dict mapping symbol -> outcome.
        """
        self.outcome = outcome
        self.calls = 0
        self.called_symbols: List[str] = []

    def __call__(self, symbol: str, provider: str) -> _FakeResult:
        """Record one vendor call and return or raise the configured outcome.

        Args:
            symbol: Ticker passed by the caller.
            provider: Vendor name passed by the caller. Ignored.

        Returns:
            Fake result wrapping a copy of the configured frame.

        Raises:
            Exception: The configured exception, when the outcome is an exception.
        """
        self.calls += 1
        self.called_symbols.append(symbol)
        result = self.outcome[symbol] if isinstance(self.outcome, dict) else self.outcome
        if isinstance(result, Exception):
            raise result
        return _FakeResult(result.copy())


def _install(monkeypatch: pytest.MonkeyPatch, outcome: Any) -> _FakeDividendEndpoint:
    """Replace the OpenBB client and reset the in-memory dividend cache for one test.

    Args:
        monkeypatch: Pytest fixture that restores the patched module globals after the test.
        outcome: Passed to ``_FakeDividendEndpoint``.

    Returns:
        The fake endpoint, so the test can read its call count.
    """
    endpoint = _FakeDividendEndpoint(outcome)
    fake_obb = SimpleNamespace(equity=SimpleNamespace(fundamental=SimpleNamespace(dividends=endpoint)))
    monkeypatch.setattr(option_market_data, "obb", fake_obb)
    monkeypatch.setattr(option_market_data, "DIVIDEND_CACHE", {})
    return endpoint


@pytest.fixture
def critical_calls(monkeypatch: pytest.MonkeyPatch) -> List[Tuple[str, dict]]:
    """Capture every ``log_critical_issue`` call made by the option dividend loader.

    Args:
        monkeypatch: Pytest fixture that restores the patched module global after the test.

    Returns:
        List that receives one ``(message, kwargs)`` tuple per critical call.
    """
    calls: List[Tuple[str, dict]] = []

    def _record(message: str, **kwargs: Any) -> None:
        """Append the message and keyword arguments to the captured list."""
        calls.append((message, kwargs))

    monkeypatch.setattr(option_market_data, "log_critical_issue", _record, raising=False)
    return calls


def _payer_frame() -> pd.DataFrame:
    """Return three quarterly-ish payments in the shape OpenBB uses.

    Returns:
        DataFrame with ``ex_dividend_date`` and ``amount`` columns.
    """
    return pd.DataFrame(
        {
            "ex_dividend_date": ["2025-02-10", "2025-05-12", "2025-08-11"],
            "amount": [0.25, 0.25, 0.26],
        }
    )


def test_vendor_failure_returns_zeros_without_caching(
    monkeypatch: pytest.MonkeyPatch, critical_calls: List[Tuple[str, dict]]
) -> None:
    """A failed vendor call returns zeros for that call only, and the next call retries the vendor."""
    endpoint = _install(monkeypatch, RuntimeError(_BROKEN_LIBRARY_ERROR))

    first = option_market_data.get_div_schedule("AAPL", filter_specials=False)

    assert (first["amount"] == 0).all()
    assert "AAPL" not in option_market_data.DIVIDEND_CACHE
    assert len(critical_calls) == 1
    assert critical_calls[0][1]["extra"]["ticker"] == "AAPL"

    option_market_data.get_div_schedule("AAPL", filter_specials=False)
    assert endpoint.calls == 2


def test_no_dividend_marker_is_cached_as_zero_schedule(
    monkeypatch: pytest.MonkeyPatch, critical_calls: List[Tuple[str, dict]]
) -> None:
    """A ticker with no dividend history is cached as zeros once control SPY confirms vendor health."""
    endpoint = _install(
        monkeypatch, {"TSLA": RuntimeError(_NO_DIVIDEND_ERROR), "SPY": _payer_frame()}
    )

    first = option_market_data.get_div_schedule("TSLA", filter_specials=False)
    option_market_data.get_div_schedule("TSLA", filter_specials=False)

    assert (first["amount"] == 0).all()
    assert "TSLA" in option_market_data.DIVIDEND_CACHE
    assert endpoint.called_symbols == ["TSLA", "SPY"]
    assert critical_calls == []


def test_no_dividend_marker_with_failed_control_is_not_cached(
    monkeypatch: pytest.MonkeyPatch, critical_calls: List[Tuple[str, dict]]
) -> None:
    """When both the target ticker and control SPY return no dividends, treat it as an outage."""
    endpoint = _install(monkeypatch, RuntimeError(_NO_DIVIDEND_ERROR))

    first = option_market_data.get_div_schedule("AAPL", filter_specials=False)

    assert (first["amount"] == 0).all()
    assert "AAPL" not in option_market_data.DIVIDEND_CACHE
    assert len(critical_calls) == 1
    assert endpoint.called_symbols == ["AAPL", "SPY"]


def test_control_ticker_itself_returning_no_dividends_is_not_cached(
    monkeypatch: pytest.MonkeyPatch, critical_calls: List[Tuple[str, dict]]
) -> None:
    """If SPY itself returns no dividends, treat it as an outage without a redundant second SPY call."""
    endpoint = _install(monkeypatch, RuntimeError(_NO_DIVIDEND_ERROR))

    first = option_market_data.get_div_schedule("SPY", filter_specials=False)

    assert (first["amount"] == 0).all()
    assert "SPY" not in option_market_data.DIVIDEND_CACHE
    assert len(critical_calls) == 1
    assert endpoint.called_symbols == ["SPY"]


def test_successful_fetch_is_converted_and_cached(
    monkeypatch: pytest.MonkeyPatch, critical_calls: List[Tuple[str, dict]]
) -> None:
    """A normal vendor answer is converted to a dated float schedule and cached."""
    endpoint = _install(monkeypatch, _payer_frame())

    first = option_market_data.get_div_schedule("AAPL", filter_specials=False)
    option_market_data.get_div_schedule("AAPL", filter_specials=False)

    assert isinstance(first.index, pd.DatetimeIndex)
    assert first["amount"].dtype == float
    assert list(first["amount"]) == pytest.approx([0.25, 0.25, 0.26])
    assert "AAPL" in option_market_data.DIVIDEND_CACHE
    assert endpoint.calls == 1
    assert critical_calls == []


def test_empty_vendor_frame_is_cached_as_no_dividends(
    monkeypatch: pytest.MonkeyPatch, critical_calls: List[Tuple[str, dict]]
) -> None:
    """An empty vendor frame is cached as zeros once control SPY confirms vendor health."""
    empty = pd.DataFrame(columns=["ex_dividend_date", "amount"])
    endpoint = _install(monkeypatch, {"MSFT": empty, "SPY": _payer_frame()})

    first = option_market_data.get_div_schedule("MSFT", filter_specials=False)
    option_market_data.get_div_schedule("MSFT", filter_specials=False)

    assert len(first) > 0
    assert (first["amount"] == 0).all()
    assert "MSFT" in option_market_data.DIVIDEND_CACHE
    assert endpoint.called_symbols == ["MSFT", "SPY"]
    assert critical_calls == []


def test_malformed_vendor_frame_is_not_cached(
    monkeypatch: pytest.MonkeyPatch, critical_calls: List[Tuple[str, dict]]
) -> None:
    """A frame missing the ex-date column is a failed fetch, so it is reported and not cached."""
    malformed = pd.DataFrame({"amount": [0.5]})
    endpoint = _install(monkeypatch, malformed)

    result = option_market_data.get_div_schedule("KO", filter_specials=False)

    assert (result["amount"] == 0).all()
    assert "KO" not in option_market_data.DIVIDEND_CACHE
    assert len(critical_calls) == 1

    option_market_data.get_div_schedule("KO", filter_specials=False)
    assert endpoint.calls == 2


def test_special_dividends_are_filtered_out_when_requested(
    monkeypatch: pytest.MonkeyPatch, critical_calls: List[Tuple[str, dict]]
) -> None:
    """Amounts of 7.5 or more are dropped when ``filter_specials`` is True, and kept otherwise."""
    frame = pd.DataFrame({"ex_dividend_date": ["2025-02-10", "2025-05-12"], "amount": [0.25, 8.0]})
    _install(monkeypatch, frame)

    filtered = option_market_data.get_div_schedule("XOM", filter_specials=True)
    unfiltered = option_market_data.get_div_schedule("XOM", filter_specials=False)

    assert list(filtered["amount"]) == [0.25]
    assert list(unfiltered["amount"]) == [0.25, 8.0]
    assert critical_calls == []
