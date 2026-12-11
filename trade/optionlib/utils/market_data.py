"""Option-side dividend schedule loader with an in-memory cache.

The option models read dividend schedules through ``get_div_schedule``. The cache lives
for the life of the process, so a value cached once is reused by every later option call.

Vendor outcomes are classified before anything is cached:

- A normal response is converted to a dated schedule and cached.
- An empty response, or OpenBB's ``No dividend data found`` error, means the ticker has no
  regular dividends. A zero schedule is the true answer, so it is cached.
- Any other failure, including a malformed response, returns a zero schedule for that call
  only. The result is not cached, so the next call retries the vendor. The failure is also
  reported through ``log_critical_issue``, because a silent zero would underprice options.

Core Functions:
    get_div_schedule: Return a ticker's dividend schedule under the cache rules above.

Caching Strategy:
    ``DIVIDEND_CACHE`` is a plain dict in memory and is never written to disk. The datamanager
    loader in ``trade.datamanager.market_data_helpers.dividends`` is separate and keeps its own
    on-disk cache.

Usage:
    >>> from trade.optionlib.utils.market_data import get_div_schedule
    >>> schedule = get_div_schedule("AAPL")  # doctest: +SKIP
"""

from datetime import datetime
from typing import Tuple

from openbb import obb
import pandas as pd

from ..config.defaults import (
    OPTION_TIMESERIES_START_DATE,
)
from trade import log_critical_issue
from trade.helpers.Logging import setup_logger

logger = setup_logger('trade.optionlib.utils.market_data')

## Cache has to be in memory. Incase dividends update on another date
DIVIDEND_CACHE = {}

## Text OpenBB returns when a ticker has never paid a dividend. This is the same text as
## trade.datamanager.market_data_helpers.dividends.NO_DIVIDEND_DATA_MARKER. It is copied here
## because importing that module would be circular, since the datamanager imports optionlib.
NO_DIVIDEND_DATA_MARKER = "No dividend data found"
## Reliable dividend payer used to tell a true non-payer apart from a silent vendor outage.
DIVIDEND_CONTROL_TICKER = "SPY"


def _zero_dividend_grid() -> pd.DataFrame:
    """Build the zero-dividend placeholder on a quarterly grid.

    The grid starts at ``OPTION_TIMESERIES_START_DATE`` and runs to today. It is used for
    non-payers and for failed fetches. A failed fetch uses it for one call only.

    Returns:
        DataFrame with one zero ``amount`` per quarter-end and a DatetimeIndex.
    """
    return pd.DataFrame(
        {'amount': [0.0]},
        index=pd.bdate_range(start=OPTION_TIMESERIES_START_DATE, end=datetime.now(), freq='1Q'),
    )


def _confirm_no_dividends(ticker: str) -> bool:
    """Verify via ``DIVIDEND_CONTROL_TICKER`` that an empty answer is a real non-payer.

    OpenBB raises ``No dividend data found`` both for genuine non-payers and when the
    underlying yfinance request fails over a broken network. Fetching the control ticker
    (SPY) directly from the vendor separates the two: if SPY returns dividend rows, the
    vendor is reachable and ``ticker`` truly has no dividends. If ``ticker`` is SPY itself
    or the control call returns empty/raises, treat the call as an outage.

    Args:
        ticker: Equity ticker whose dividend fetch came back empty.

    Returns:
        True when the vendor is healthy and ``ticker`` can be cached as a non-payer.
    """
    if ticker.upper() == DIVIDEND_CONTROL_TICKER:
        return False
    try:
        control = obb.equity.fundamental.dividends(
            symbol=DIVIDEND_CONTROL_TICKER, provider='yfinance'
        ).to_df()
        return not control.empty
    except Exception as exc:  # noqa: BLE001 — any failure on the control ticker means vendor outage
        logger.warning(
            "Dividend control check for %s failed while verifying %s: %s",
            DIVIDEND_CONTROL_TICKER,
            ticker,
            exc,
        )
        return False


def _fetch_vendor_history(ticker: str) -> Tuple[pd.DataFrame, bool]:
    """Fetch one ticker's dividend history from OpenBB and say whether it may be cached.

    Conversion errors count as a failed fetch, because a malformed response is not a
    trustworthy answer. Empty responses and ``No dividend data found`` errors are verified
    against ``DIVIDEND_CONTROL_TICKER`` (SPY) before they are cached as zeros.

    Args:
        ticker: Equity ticker symbol.

    Returns:
        Tuple of (dividend history indexed by ex-date with a float ``amount`` column, cacheable
        flag). The flag is False only for a failed fetch, so the zero placeholder is not stored.
    """
    try:
        div_history = obb.equity.fundamental.dividends(symbol=ticker, provider='yfinance').to_df()
        if div_history.empty:
            if _confirm_no_dividends(ticker):
                logger.info(
                    "Confirmed no dividend rows for %s (control %s healthy); caching zero schedule.",
                    ticker,
                    DIVIDEND_CONTROL_TICKER,
                )
                return _zero_dividend_grid(), True
            log_critical_issue(
                "OpenBB option dividend fetch returned empty and control ticker failed; treating as outage and not caching zeros.",
                source="trade.optionlib.utils.market_data.get_div_schedule",
                extra={"ticker": ticker, "control_ticker": DIVIDEND_CONTROL_TICKER, "reason": "empty_frame"},
            )
            logger.warning(
                "Empty dividend frame for %s and control %s failed; returning uncached zeros.",
                ticker,
                DIVIDEND_CONTROL_TICKER,
            )
            return _zero_dividend_grid(), False
        div_history = div_history.set_index('ex_dividend_date')
        div_history['amount'] = div_history['amount'].astype(float)
        div_history.index = pd.to_datetime(div_history.index)
        return div_history, True
    except Exception as exc:  # noqa: BLE001 — every vendor failure is classified here
        if NO_DIVIDEND_DATA_MARKER in str(exc) and _confirm_no_dividends(ticker):
            logger.info(
                "Confirmed no dividend history for %s (control %s healthy); caching zero schedule.",
                ticker,
                DIVIDEND_CONTROL_TICKER,
            )
            return _zero_dividend_grid(), True
        log_critical_issue(
            "OpenBB option dividend fetch failed; returning zero dividends for this call only and not caching them.",
            source="trade.optionlib.utils.market_data.get_div_schedule",
            extra={"ticker": ticker, "error_type": type(exc).__name__, "error": str(exc)[:500]},
        )
        logger.warning("Dividend fetch failed for %s: %s", ticker, exc)
        return _zero_dividend_grid(), False


def get_div_schedule(ticker: str, filter_specials: bool = True) -> pd.DataFrame:
    """Return a ticker's dividend schedule for the option models, using the in-memory cache.

    A cached schedule is reused without a vendor call. On a miss, the vendor is called once,
    and the result is cached only when it is a real answer. A failed fetch returns zeros for
    this call and is retried on the next call. See ``_fetch_vendor_history`` for the rules.

    Args:
        ticker: Equity ticker symbol.
        filter_specials: If True, drop special one-off amounts of 7.5 or more. The cache holds
            the unfiltered history, so this flag only changes the returned frame.

    Returns:
        DataFrame indexed by ex-dividend date, sorted ascending, with a float ``amount`` column.
    """
    if ticker in DIVIDEND_CACHE:
        div_history = DIVIDEND_CACHE[ticker]
    else:
        div_history, cacheable = _fetch_vendor_history(ticker)
        if cacheable:
            DIVIDEND_CACHE[ticker] = div_history

    ## Filter out special dividends >= 7.5 when requested
    if filter_specials:
        div_history = div_history[div_history['amount'] < 7.5]

    return div_history.sort_index()
