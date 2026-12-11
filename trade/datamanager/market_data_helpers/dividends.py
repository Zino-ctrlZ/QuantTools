"""Daily dividend schedule helpers for MarketTimeseries.

Builds sparse vendor ex-dividend prints into a business-day series used by
``MarketTimeseries`` dividends and dividend-yield factors. The daily grid follows
the caller request window (not a hard 1999 floor); days before the first observed
print are explicit zeros so sanitize/cache/cert stay aligned with equity listing
windows.

Core Functions:
    resample_dividends_to_daily: Sparse ex-div prints → B-day series for a window.
    get_div_schedule: Cached vendor dividend schedule (yfinance via OpenBB).
    get_daily_dividends_timeseries: Schedule + resample clipped to ``[start, end]``.
    get_daily_dividends_with_cache_status: Same as the above, plus a flag saying whether
        the result may be cached by a caller.

Caching Strategy:
    Discrete schedules live in on-disk ``DIVIDEND_CACHE`` with a weekly refresh. A
    failed vendor fetch is never cached. It returns zeros for that call only and writes
    a critical log entry, so the next call retries the vendor.

Usage:
    >>> daily = get_daily_dividends_timeseries("SPY", "1993-01-29", "1998-12-31")
    >>> assert not daily.empty
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Optional, Union

from openbb import obb  # noqa: F401
import pandas as pd

from trade.optionlib.config.defaults import (
    OPTION_TIMESERIES_START_DATE,  # noqa: F401
)
from trade import log_critical_issue
from trade.helpers.Logging import setup_logger
from trade.helpers.helper import CustomCache, ny_now, to_datetime
from trade.helpers.helper_types import DATE_HINT
from trade.datamanager.vars import get_dm_gen_path, get_enable_caching
from trade.optionlib.assets.dividend import infer_frequency, FREQ_MAP
from trade.datamanager.utils.logging import get_logging_level, register_to_factor_list
from trade.datamanager.config import OptionDataConfig
from trade.datamanager.utils.date import business_day_grid

logger = setup_logger(
    "trade.datamanager.market_data_helpers.dividends",
    stream_log_level=get_logging_level(),
)
register_to_factor_list("trade.datamanager.market_data_helpers.dividends")

## Legacy default when callers omit grid_start (pre-request-window API).
## New paths should pass the synced equity window explicitly.
DIVIDEND_DAILY_GRID_START = "1999-01-01"

## OpenBB reports a ticker with no dividend history as an error whose text contains this
## phrase. That is a real answer (zero dividends) and is cached. Any other vendor error
## is treated as a failed fetch and is never cached.
NO_DIVIDEND_DATA_MARKER = "No dividend data found"
## Reliable dividend payer used to tell a true non-payer apart from a silent vendor outage.
DIVIDEND_CONTROL_TICKER = "SPY"


@dataclass
class SavedDividendsResult:
    """On-disk dividend schedule payload for ``DIVIDEND_CACHE``."""

    symbol: str
    historicals: pd.Series
    resampled_timeseries: pd.Series
    last_updated: datetime


## Cache has to be in memory. Incase dividends update on another date
DIVIDEND_CACHE = CustomCache(
    location=get_dm_gen_path().as_posix(),
    fname="discrete_dividends_timeseries",
    clear_on_exit=False,
    expire_days=365,
)


def _zero_dividend_grid(grid: pd.DatetimeIndex) -> pd.Series:
    """Return an all-zero dividend series on ``grid``."""
    out = pd.Series(0.0, index=grid, name="dividend_amount", dtype=float)
    out.index.name = "datetime"
    return out


def resample_dividends_to_daily(
    div_series: pd.Series,
    buffer: int = 30,
    *,
    grid_start: Optional[DATE_HINT] = None,
    grid_end: Optional[DATE_HINT] = None,
) -> pd.Series:
    """Resample sparse ex-dividend prints onto a request-window B-day grid.

    Days before the first observed print are ``0.0``. That keeps sanitize, cache
    coverage, and certification aligned with equity listing windows (for example
    SPY from 1993) without a hard 1999 floor.

    When ``grid_start`` / ``grid_end`` are omitted, falls back to
    ``DIVIDEND_DAILY_GRID_START`` → today for backward compatibility.

    An irregular schedule (no steady cadence) has no period to test discontinuation
    against. Its last amount is carried forward and a warning is logged, so the call
    never raises for that reason.

    Args:
        div_series: Historical dividend amounts indexed by ex-dividend date.
        buffer: Extra day buffer added to inferred payment cadence for the
            discontinuation check.
        grid_start: Inclusive B-day grid start. Defaults to
            ``DIVIDEND_DAILY_GRID_START``.
        grid_end: Inclusive B-day grid end. Defaults to today (NY).

    Returns:
        Daily dividend amounts on ``business_day_grid(grid_start, grid_end)``.
        Empty when the grid has no business days.

    Raises:
        ValueError: When dividend frequency cannot be inferred for a non-empty
            schedule that overlaps the grid.
    """
    start_d = to_datetime(
        grid_start if grid_start is not None else DIVIDEND_DAILY_GRID_START
    ).date()
    end_d = to_datetime(grid_end if grid_end is not None else ny_now()).date()
    grid = pd.DatetimeIndex(business_day_grid(start_d, end_d))
    if len(grid) == 0:
        return _zero_dividend_grid(grid)

    cleaned = div_series.dropna().sort_index()
    if cleaned.empty:
        logger.info(
            "Empty dividend schedule; zero-filling B-day grid %s→%s",
            start_d,
            end_d,
        )
        return _zero_dividend_grid(grid)

    first_div_date = pd.Timestamp(cleaned.index[0]).normalize()
    last_div_date = pd.Timestamp(cleaned.index[-1]).normalize()
    ## Entire request window is before the first print — zeros only; no cadence.
    if pd.Timestamp(grid[-1]).normalize() < first_div_date:
        logger.info(
            "Dividend grid %s→%s precedes first print %s; zero-filling",
            start_d,
            end_d,
            first_div_date.date(),
        )
        return _zero_dividend_grid(grid)

    freq = infer_frequency(cleaned)
    if freq is None:
        raise ValueError("Could not infer frequency.")
    ## An irregular schedule has no period to test discontinuation against, and FREQ_MAP has no
    ## entry for it. Carry the last amount forward (as a live regular schedule does) and skip the test.
    irregular_cadence = freq == "irregular"
    if irregular_cadence:
        logger.warning(
            "Irregular dividend cadence; carrying last amount forward. first=%s last=%s n=%s",
            first_div_date.date(),
            last_div_date.date(),
            len(cleaned),
        )
    else:
        freq_days = FREQ_MAP[freq] * 30  # Approximate to days
        freq_days += buffer

    ## Resample sparse prints to business days, then extend through as-of today
    ## so discontinuation uses the same policy as the legacy 1999→today path.
    resampled = cleaned.resample("1b").ffill()
    today = ny_now().replace(tzinfo=None)
    today_ts = pd.Timestamp(today).normalize()
    extend_end = max(today_ts, pd.Timestamp(end_d))
    resampled = resampled.reindex(
        pd.date_range(start=resampled.index[0], end=extend_end, freq="1b")
    )
    days_since_last_div = (today_ts - last_div_date).days
    dividends_discontinued = (not irregular_cadence) and days_since_last_div > freq_days
    if dividends_discontinued:
        logger.info("Filling with zeros as dividends seem to be discontinued.")
        resampled.loc[last_div_date + timedelta(days=1) : extend_end] = 0.0
    else:
        resampled = resampled.ffill()

    ## Align to the caller window; pre-first-dividend dates stay zero.
    resampled = resampled.reindex(grid)
    prior_mask = resampled.index.normalize() < first_div_date
    resampled.loc[prior_mask] = 0.0

    if dividends_discontinued:
        after_last_mask = resampled.index.normalize() > last_div_date
        resampled.loc[after_last_mask] = resampled.loc[after_last_mask].fillna(0.0)
    else:
        resampled = resampled.ffill()

    resampled.loc[prior_mask] = 0.0
    ## Any residual holes inside the window (e.g. listing before first print) → 0.
    resampled = resampled.fillna(0.0)

    resampled.index = pd.to_datetime(resampled.index)
    resampled.name = "dividend_amount"
    resampled.index.name = "datetime"
    resampled.sort_index(inplace=True)
    return resampled


def _zero_schedule(ticker: str) -> SavedDividendsResult:
    """Build the placeholder schedule of zero dividends.

    The same placeholder answers two different questions: a ticker with no dividend
    history, and a failed vendor fetch. The caller decides whether it may be cached,
    using the flag returned by ``_fetch_vendor_schedule``.

    Args:
        ticker: Equity ticker stored on the payload.

    Returns:
        Payload holding one zero amount on a quarterly anchor grid starting in 2001.
    """
    zero_history = pd.DataFrame(
        {"amount": [0]},
        index=pd.bdate_range(start="2001-01-01", end=datetime.now(), freq="1Q"),
    )
    return SavedDividendsResult(
        symbol=ticker,
        historicals=zero_history["amount"],
        resampled_timeseries=None,
        last_updated=datetime.now(),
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
            symbol=DIVIDEND_CONTROL_TICKER, provider="yfinance"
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


def _fetch_vendor_schedule(ticker: str) -> tuple[SavedDividendsResult, bool]:
    """Fetch one ticker's dividend history from OpenBB and say whether it may be cached.

    Three outcomes are possible. A normal response is cacheable. An empty response, or
    OpenBB's ``No dividend data found`` error, is verified against ``DIVIDEND_CONTROL_TICKER``
    (SPY): if SPY returns rows, the ticker truly has no dividends and the zero schedule is
    cacheable. If SPY fails or is empty, or if any other exception is raised, the call is
    treated as a vendor failure. The zero schedule returned in that case only stands in for
    the current call and is not cached, because a cached zero would hide real dividends for
    up to seven days. A critical log entry is written for that case.

    Args:
        ticker: Equity ticker passed to ``obb.equity.fundamental.dividends``.

    Returns:
        Tuple of the schedule payload and a flag that is True when the payload may be
        stored in the dividend cache.
    """
    try:
        div_history = obb.equity.fundamental.dividends(
            symbol=ticker, provider="yfinance"
        ).to_df()
        if div_history.empty:
            if _confirm_no_dividends(ticker):
                logger.info(
                    "Confirmed no dividend rows for %s (control %s healthy); caching zero schedule.",
                    ticker,
                    DIVIDEND_CONTROL_TICKER,
                )
                return _zero_schedule(ticker), True
            log_critical_issue(
                "OpenBB dividend fetch returned empty and control ticker failed; treating as outage and not caching zeros.",
                source="trade.datamanager.market_data_helpers.dividends._fetch_vendor_schedule",
                extra={"ticker": ticker, "control_ticker": DIVIDEND_CONTROL_TICKER, "reason": "empty_frame"},
            )
            logger.warning(
                "Empty dividend frame for %s and control %s failed; returning uncached zeros.",
                ticker,
                DIVIDEND_CONTROL_TICKER,
            )
            return _zero_schedule(ticker), False
        div_history.set_index("ex_dividend_date", inplace=True)
        div_history["amount"] = div_history["amount"].astype(float)
        div_history.index = pd.to_datetime(div_history.index)
        return (
            SavedDividendsResult(
                symbol=ticker,
                historicals=div_history["amount"],
                resampled_timeseries=None,
                last_updated=datetime.now(),
            ),
            True,
        )
    except Exception as exc:  # noqa: BLE001 — every vendor failure is classified here
        if NO_DIVIDEND_DATA_MARKER in str(exc) and _confirm_no_dividends(ticker):
            ## OpenBB raises for a ticker with no dividend history, and control SPY confirmed vendor health.
            logger.info(
                "Confirmed no dividend history for %s (control %s healthy); caching zero schedule.",
                ticker,
                DIVIDEND_CONTROL_TICKER,
            )
            return _zero_schedule(ticker), True
        log_critical_issue(
            "OpenBB dividend fetch failed; returning zero dividends for this call only and not caching them.",
            source="trade.datamanager.market_data_helpers.dividends._fetch_vendor_schedule",
            extra={"ticker": ticker, "error_type": type(exc).__name__, "error": str(exc)[:500]},
        )
        logger.warning("Dividend fetch failed for %s: %s", ticker, exc)
        return _zero_schedule(ticker), False


def _get_div_schedule_with_status(
    ticker: str,
    filter_specials: Optional[bool] = None,
) -> tuple[pd.Series, bool]:
    """Return a ticker's dividend schedule and whether that schedule may be cached.

    Works like ``get_div_schedule`` and also reports whether the schedule is a real answer
    or a placeholder for a failed vendor call. Any caller that keeps its own persistent
    cache, such as ``MarketTimeseries``, must skip its cache write when the flag is False.

    Args:
        ticker: Equity ticker.
        filter_specials: When True, drop amounts ``>= 7.5``. Defaults to
            ``OptionDataConfig().filter_out_special_dividends``.

    Returns:
        Tuple of dividend amounts indexed by ex-dividend date (sorted ascending) and the
        cacheable flag. The flag is True for a cache hit and for any fetch that was not a
        vendor failure.
    """
    ## We're going to use a multi-level dividend retrieval. CustomCache is on disk cache
    ## 1. We first check if the symbol is in the on disk DIVIDEND_CACHE
    ## 2. If not, we fetch from yfinance via openbb and store in DIVIDEND_CACHE and save with last_updated
    ##    A failed fetch is returned for this call only and is not stored (see _fetch_vendor_schedule)
    ## 3. If in cache, we retrieve from cache, but still check last_updated.
    ##    We will use a weekly update policy to refresh dividends
    ## 4. Return the dividend schedule DataFrame

    if filter_specials is None:
        filter_specials = OptionDataConfig().filter_out_special_dividends

    key = (ticker, filter_specials)
    if not get_enable_caching():
        dividends_data, cacheable = _fetch_vendor_schedule(ticker)
    elif key not in DIVIDEND_CACHE:
        dividends_data, cacheable = _fetch_vendor_schedule(ticker)
        if cacheable:
            DIVIDEND_CACHE[key] = dividends_data
    else:
        logger.info("Ticker %s found in dividend cache.", ticker)
        dividends_data: SavedDividendsResult = DIVIDEND_CACHE[key]
        cacheable = True
        if (datetime.now() - dividends_data.last_updated).days > 7:
            del DIVIDEND_CACHE[key]
            return _get_div_schedule_with_status(ticker, filter_specials=filter_specials)

    if filter_specials:
        dividends_data.historicals = dividends_data.historicals[
            dividends_data.historicals < 7.5
        ]

    return dividends_data.historicals.sort_index(), cacheable


def get_div_schedule(
    ticker: str,
    filter_specials: Optional[bool] = None,
) -> pd.Series:
    """Fetch the dividend schedule for a ticker (cached, weekly refresh).

    A failed vendor fetch returns zeros for that call only and is not cached, so the next
    call retries the vendor. See ``_fetch_vendor_schedule`` for the classification.

    Args:
        ticker: Equity ticker.
        filter_specials: When True, drop amounts ``>= 7.5``. Defaults to
            ``OptionDataConfig().filter_out_special_dividends``.

    Returns:
        Dividend amounts indexed by ex-dividend date, sorted ascending.
    """
    series, _ = _get_div_schedule_with_status(ticker, filter_specials=filter_specials)
    return series


def get_daily_dividends_with_cache_status(
    ticker: str,
    start: Union[DATE_HINT, str],
    end: Union[DATE_HINT, str],
) -> tuple[pd.Series, bool]:
    """Return daily dividends on ``[start, end]`` and whether they may be cached.

    Gives the same series as ``get_daily_dividends_timeseries`` and adds the cacheable
    flag from the vendor fetch. ``MarketTimeseries`` uses the flag so that a failed fetch
    is returned to its caller but is never written into its persistent dividend cache.

    Args:
        ticker: Equity ticker.
        start: Inclusive window start.
        end: Inclusive window end.

    Returns:
        Tuple of daily dividend amounts indexed by business day (may be all zeros) and the
        cacheable flag.
    """
    div_series, cacheable = _get_div_schedule_with_status(ticker)
    daily_div_series = resample_dividends_to_daily(
        div_series,
        grid_start=start,
        grid_end=end,
    )
    ## Grid already matches the window; keep label-based clip for safety.
    return daily_div_series[start:end], cacheable


def get_daily_dividends_timeseries(
    ticker: str,
    start: Union[DATE_HINT, str],
    end: Union[DATE_HINT, str],
) -> pd.Series:
    """Return daily dividends for ``ticker`` on ``[start, end]``.

    Builds the B-day grid from the request window and zero-fills before the first
    observed print, so early equity windows (pre-1999) are never empty after
    sanitize.

    Args:
        ticker: Equity ticker.
        start: Inclusive window start.
        end: Inclusive window end.

    Returns:
        Daily dividend amounts indexed by business day (may be all zeros).
    """
    series, _ = get_daily_dividends_with_cache_status(ticker, start=start, end=end)
    return series
