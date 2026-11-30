"""Shared causal transforms used by market / asset / hybrid feature formulas."""

from __future__ import annotations

import numpy as np
import pandas as pd

from trade.datamanager.feature.compute.symbols import (
    IV_PERCENTILE_LOOKBACK,
    RATIO_ZSCORE_LOOKBACK,
)


def sanitize_ratio(series: pd.Series) -> pd.Series:
    """Replace non-finite values with NaN after ratio / z-score arithmetic."""
    return series.replace([np.inf, -np.inf], np.nan)


def relative_volume(volume: pd.Series, window: int = 20) -> pd.Series:
    """Current volume divided by the prior ``window``-day average.

    Today's bar is excluded from the benchmark (``volume.shift(1).rolling``).
    Non-positive prior averages become NaN. Asset ``relative_volume_20d`` and
    market ``spy_relative_volume_20d`` both call this helper.

    Args:
        volume: Daily volume series.
        window: Prior-average lookback in bars (default 20).

    Returns:
        Relative volume series; leading warm-up bars are NaN.
    """
    prior_avg = volume.shift(1).rolling(window, min_periods=window).mean()
    return sanitize_ratio((volume / prior_avg).where(prior_avg > 0, np.nan))


def range_position(
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    window: int = 20,
) -> pd.Series:
    """Close location inside the rolling high-low range over ``window`` bars.

    Computes ``(close - rolling_low) / (rolling_high - rolling_low)``. Values
    are typically in ``[0, 1]`` when defined; zero-width ranges become NaN.
    Leading warm-up bars are NaN. Asset ``range_position_20d`` and market
    ``spy_range_position_20d`` both call this helper.

    Args:
        high: High price series.
        low: Low price series.
        close: Close price series.
        window: Rolling high/low lookback in bars (default 20).

    Returns:
        Fractional position within the causal rolling range.
    """
    highest_high = high.rolling(window, min_periods=window).max()
    lowest_low = low.rolling(window, min_periods=window).min()
    range_width = highest_high - lowest_low
    position = (close - lowest_low) / range_width
    return sanitize_ratio(position.where(range_width > 0, np.nan))


def drawdown_from_high(close: pd.Series, window: int = 252) -> pd.Series:
    """Percent distance of ``close`` below its rolling high over ``window`` bars.

    Computes ``close / rolling_max(window) - 1``. Values are in ``(-inf, 0]``
    when defined (``0`` at the rolling high). Leading warm-up bars are NaN.
    There is no additional normalization.

    Asset ``drawdown_from_252d_high`` and market ``spy_drawdown_from_252d_high``
    both call this helper so a single drawdown regime classifier can be applied
    to either series. The agreed classifier uses 252-day lookback, no
    normalization, boundaries at 5% / 10% / 20% / 30% / 40% drawdown severity,
    hysteresis ``0.01``, and states Near highs, pullback, correction, deep
    drawdown, severe drawdown, and extreme drawdown.

    Args:
        close: Price series (typically adjusted close).
        window: Rolling high lookback in bars (default 252).

    Returns:
        Drawdown series relative to the causal rolling high.
    """
    return close / close.rolling(window).max() - 1.0


def rolling_zscore(series: pd.Series, lookback: int) -> pd.Series:
    """Causal rolling z-score; zero rolling std becomes NaN."""
    rolling_mean = series.rolling(lookback).mean()
    rolling_std = series.rolling(lookback).std().replace(0, np.nan)
    return sanitize_ratio((series - rolling_mean) / rolling_std)


def ratio_zscore(
    numerator: pd.Series,
    denominator: pd.Series,
    lookback: int = RATIO_ZSCORE_LOOKBACK,
) -> pd.Series:
    """Rolling z-score of ``numerator / denominator`` (causal, no lookahead)."""
    ratio = numerator / denominator.replace(0, np.nan)
    return rolling_zscore(ratio, lookback)


def relative_momentum(
    numerator: pd.Series,
    denominator: pd.Series,
    horizon: int,
) -> pd.Series:
    """Horizon return of numerator minus horizon return of denominator."""
    return sanitize_ratio(numerator.pct_change(horizon) - denominator.pct_change(horizon))


def vol_adjusted_relative_momentum(
    numerator: pd.Series,
    denominator: pd.Series,
    horizon: int = 20,
    vol_window: int = 60,
) -> pd.Series:
    """Vol-scaled relative momentum: raw horizon spread over relative-return vol.

    Computes

    ``(R_num^(h) - R_den^(h)) / (σ_{num-den}^(v) * sqrt(h))``

    where daily relative returns are ``num.pct_change() - den.pct_change()``,
    ``σ`` is their ``vol_window`` rolling standard deviation, and ``h`` is
    ``horizon``. Zero vol and non-finite values become NaN. All rolling ops
    are causal (no lookahead).

    Args:
        numerator: Asset / long-leg close series.
        denominator: Benchmark / short-leg close series.
        horizon: Momentum lookback in bars (default 20).
        vol_window: Rolling window for daily relative-return std (default 60).

    Returns:
        Vol-adjusted relative momentum series.
    """
    raw = relative_momentum(numerator, denominator, horizon)
    daily_rel = numerator.pct_change() - denominator.pct_change()
    vol = daily_rel.rolling(vol_window).std() * np.sqrt(horizon)
    return sanitize_ratio(raw / vol.replace(0, np.nan))


def annualized_realized_vol(close: pd.Series, window: int = 20) -> pd.Series:
    """Annualized realized volatility from daily close returns."""
    return close.pct_change().rolling(window).std() * np.sqrt(252)


def close_vs_sma_vol_adj(
    close: pd.Series,
    sma_window: int = 200,
    vol_window: int = 126,
) -> pd.Series:
    """Percent distance to SMA scaled by annualized realized vol of ``close``.

    Computes

    ``(close / SMA^(s) - 1) / (σ^(v) * sqrt(252))``

    where ``σ^(v)`` is the ``vol_window`` rolling standard deviation of daily
    returns. Uses the underlying series' own vol (not a cross-asset vol).
    Zero vol and non-finite values become NaN. All rolling ops are causal.

    Args:
        close: Price series (typically adjusted close).
        sma_window: SMA lookback in bars (default 200).
        vol_window: Rolling window for daily-return std (default 126).

    Returns:
        Vol-adjusted close-vs-SMA series (distance in annualized-vol units).
    """
    raw = close / close.rolling(sma_window).mean() - 1.0
    vol = annualized_realized_vol(close, vol_window)
    return sanitize_ratio(raw / vol.replace(0, np.nan))


def return_to_vol(close: pd.Series, horizon: int) -> pd.Series:
    """Horizon return divided by same-horizon realized volatility.

    Volatility is the rolling standard deviation of daily returns over
    ``horizon`` bars, scaled by ``sqrt(horizon)`` so the ratio is unitless
    (return per one-sigma move over the window).

    Args:
        close: Price series (typically adjusted close).
        horizon: Lookback length in bars for both return and volatility.

    Returns:
        Vol-normalized return series; zeros in vol become NaN.
    """
    ret = close.pct_change(horizon)
    vol = close.pct_change().rolling(horizon).std() * np.sqrt(horizon)
    return sanitize_ratio(ret / vol.replace(0, np.nan))


def vol_adjusted_return(
    close: pd.Series,
    horizon: int = 20,
    vol_window: int = 60,
) -> pd.Series:
    """Horizon return scaled by a separately windowed return volatility.

    Computes

    ``R^(h) / (σ^(v) * sqrt(h))``

    where ``R^(h)`` is ``close.pct_change(horizon)`` and ``σ^(v)`` is the
    ``vol_window`` rolling standard deviation of daily returns. Zero vol and
    non-finite values become NaN. All rolling ops are causal (no lookahead).

    Args:
        close: Price series (typically adjusted close).
        horizon: Return lookback in bars (default 20).
        vol_window: Rolling window for daily-return std (default 60).

    Returns:
        Vol-adjusted return series.
    """
    ret = close.pct_change(horizon)
    vol = close.pct_change().rolling(vol_window).std() * np.sqrt(horizon)
    return sanitize_ratio(ret / vol.replace(0, np.nan))


def down_day_fraction(close: pd.Series, window: int) -> pd.Series:
    """Fraction of down days (negative close-to-close return) over ``window``.

    NaN returns are excluded from the down-day indicator (not coerced to
    False), so gaps do not inflate the rolling mean as "up" days.
    ``pct_change`` uses ``fill_method=None`` so missing closes are not
    forward-filled before the return is computed.

    Args:
        close: Price series (typically adjusted close).
        window: Rolling lookback in bars.

    Returns:
        Series in ``[0, 1]`` where defined; leading bars are NaN.
    """
    ## Keep NaN returns as NaN in the down mask so rolling.mean skips them
    ## (boolean False would count as an up day and bias the fraction).
    returns = close.pct_change(fill_method=None)
    down = (returns < 0).astype(float)
    down = down.where(returns.notna())
    return down.rolling(window).mean()


def downside_persistence(close: pd.Series, window: int = 126) -> pd.Series:
    """Baseline-adjusted one-day downside continuation over ``window``.

    Estimates ``P(D_t | D_{t-1}) - P(D_t)`` on the same rolling set of valid
    consecutive observation pairs, where ``D`` is a strictly negative daily
    return. Zero returns count as non-down. Missing returns stay missing and
    do not enter either probability.

    Args:
        close: Price series (typically adjusted close).
        window: Rolling lookback in bars; requires ``window`` valid pairs.

    Returns:
        Incremental persistence Series. Positive means downside continuation
        above the unconditional down rate; negative means reversal tendency;
        NaN during warm-up or when no prior-down observations exist in the
        window.
    """
    ret = close.pct_change(fill_method=None)
    down = (ret < 0).astype(float).where(ret.notna())
    prior = down.shift(1)
    ## Same valid pairs for unconditional and conditional estimates.
    valid = down.notna() & prior.notna()
    down = down.where(valid)
    prior = prior.where(valid)
    p_down = down.rolling(window, min_periods=window).mean()
    prior_count = prior.rolling(window, min_periods=window).sum()
    joint = (down * prior).rolling(window, min_periods=window).sum()
    p_down_given_down = joint / prior_count.replace(0, np.nan)
    return p_down_given_down - p_down


def efficiency_ratio(close: pd.Series, window: int) -> pd.Series:
    """Return Kaufman efficiency ratio over ``window`` bars.

    Args:
        close: Price series (typically adjusted close).
        window: Lookback length in bars.

    Returns:
        Series of ER values in ``[0, 1]`` where defined; leading bars are NaN.
    """
    net_change = close.diff(window).abs()
    path_length = close.diff().abs().rolling(window).sum()
    return net_change / path_length


def rolling_pctile(series: pd.Series, lookback: int = IV_PERCENTILE_LOOKBACK) -> pd.Series:
    """Return rolling percentile rank of the latest value on a 0–1 scale."""

    def _pctile(window: np.ndarray) -> float:
        if len(window) == 0:
            return np.nan
        current = window[-1]
        return float(np.mean(window <= current))

    return series.rolling(lookback).apply(_pctile, raw=True)
