"""SPY market features."""

from __future__ import annotations

import numpy as np
import pandas as pd

from trade.backtester_.indicators import create_atr_dataframe
from trade.datamanager.feature.compute.asset import indicators as ind
from trade.datamanager.feature.compute.registry import feature
from trade.datamanager.feature.compute.transforms import (
    annualized_realized_vol,
    close_vs_sma_vol_adj,
    down_day_fraction,
    downside_persistence,
    drawdown_from_high,
    efficiency_ratio,
    range_position,
    relative_volume,
    return_to_vol,
    rolling_pctile,
    sanitize_ratio,
    vol_adjusted_return,
)


@feature(scope="market", formula_id="close_return_v1", inputs=("SPY",), horizon=20)
def spy_ret_20d(ctx) -> pd.Series:
    return ctx.close("SPY").pct_change(20)


@feature(
    scope="market",
    formula_id="return_vol_adj_v1",
    inputs=("SPY",),
    horizon=20,
    vol_window=60,
)
def spy_ret_vol_adj_20d(ctx) -> pd.Series:
    """SPY 20d return scaled by 60d daily-return vol."""
    return vol_adjusted_return(ctx.close("SPY"), 20, 60)


@feature(scope="market", formula_id="close_return_v1", inputs=("SPY",), horizon=60)
def spy_ret_60d(ctx) -> pd.Series:
    return ctx.close("SPY").pct_change(60)


@feature(scope="market", formula_id="close_return_v1", inputs=("SPY",), horizon=120)
def spy_ret_120d(ctx) -> pd.Series:
    return ctx.close("SPY").pct_change(120)


@feature(scope="market", formula_id="kaufman_er_v1", inputs=("SPY",), window=20)
def spy_kaufman_er_20d(ctx) -> pd.Series:
    """SPY Kaufman efficiency ratio over 20 sessions."""
    return efficiency_ratio(ctx.close("SPY"), 20)


@feature(scope="market", formula_id="adx_v1", inputs=("SPY",), window=20)
def spy_adx_20d(ctx) -> pd.Series:
    """SPY Wilder ADX(20) from daily OHLC.

    Shares ``indicators._adx_20d`` with asset ``adx_20d``.
    """
    frame = ctx.market_ohlc("SPY")
    return ind._adx_20d(frame["high"], frame["low"], frame["close"])


@feature(
    scope="market",
    formula_id="vol_ratio_v1",
    inputs=("SPY",),
    short_window=20,
    long_window=126,
)
def spy_vol_ratio_20d_vs_126d(ctx) -> pd.Series:
    """SPY 20d / 126d annualized realized-vol ratio.

    Same formula as asset ``vol_ratio_20d_vs_126d``.
    """
    daily = ctx.close("SPY").pct_change()
    short = daily.rolling(20).std() * np.sqrt(252)
    long = daily.rolling(126).std() * np.sqrt(252)
    return sanitize_ratio(short / long.replace(0, np.nan))


@feature(scope="market", formula_id="kaufman_er_v1", inputs=("SPY",), window=60)
def spy_kaufman_er_60d(ctx) -> pd.Series:
    return efficiency_ratio(ctx.close("SPY"), 60)


@feature(scope="market", formula_id="kaufman_er_v1", inputs=("SPY",), window=120)
def spy_kaufman_er_120d(ctx) -> pd.Series:
    return efficiency_ratio(ctx.close("SPY"), 120)


@feature(scope="market", formula_id="momentum_quality_v1", inputs=("SPY",), horizon=20)
def spy_momentum_quality_20d(ctx) -> pd.Series:
    close = ctx.close("SPY")
    return close.pct_change(20) * efficiency_ratio(close, 20)


@feature(scope="market", formula_id="momentum_quality_v1", inputs=("SPY",), horizon=60)
def spy_momentum_quality_60d(ctx) -> pd.Series:
    close = ctx.close("SPY")
    return close.pct_change(60) * efficiency_ratio(close, 60)


@feature(scope="market", formula_id="momentum_quality_v1", inputs=("SPY",), horizon=120)
def spy_momentum_quality_120d(ctx) -> pd.Series:
    close = ctx.close("SPY")
    return close.pct_change(120) * efficiency_ratio(close, 120)


@feature(scope="market", formula_id="return_to_vol_v1", inputs=("SPY",), horizon=5)
def spy_return_to_vol_5d(ctx) -> pd.Series:
    """SPY 5-day close return divided by 5-day realized volatility."""
    return return_to_vol(ctx.close("SPY"), 5)


@feature(scope="market", formula_id="down_day_frac_v2", inputs=("SPY",), window=10)
def spy_down_day_frac_10d(ctx) -> pd.Series:
    """Fraction of negative SPY daily closes over the prior 10 sessions.

    NaN returns are excluded from the fraction (see ``down_day_fraction``).
    """
    return down_day_fraction(ctx.close("SPY"), 10)


@feature(
    scope="market",
    formula_id="rolling_context_v1",
    inputs=("SPY",),
    prior_horizon=10,
    smooth_window=126,
    deprecated=True,
)
def spy_p_down_given_down_10d_126d(ctx) -> pd.Series:
    """Soft-retired SPY 10d-lag conditional down probability.

    Prefer ``spy_downside_persistence_126d``.
    """
    down = ctx.close("SPY").pct_change() < 0
    prior = down.shift(10)
    joint = (down & prior).rolling(126).sum()
    conditioning = prior.rolling(126).sum()
    return joint / conditioning.replace(0, np.nan)


@feature(
    scope="market",
    formula_id="downside_persistence_v1",
    inputs=("SPY",),
    window=126,
)
def spy_downside_persistence_126d(ctx) -> pd.Series:
    """SPY baseline-adjusted P(down|prior down) − P(down) over 126 valid pairs."""
    return downside_persistence(ctx.close("SPY"), window=126)


@feature(scope="market", formula_id="realized_vol_v1", inputs=("SPY",), window=20)
def spy_realized_vol_20d(ctx) -> pd.Series:
    return annualized_realized_vol(ctx.close("SPY"), 20)


@feature(
    scope="market",
    formula_id="realized_vol_pctile_v1",
    inputs=("SPY",),
    window=20,
    lookback=252,
)
def spy_realized_vol_20d_pctile_252(ctx) -> pd.Series:
    """252-day percentile rank of SPY 20d realized volatility."""
    return rolling_pctile(annualized_realized_vol(ctx.close("SPY"), 20), 252)


@feature(
    scope="market",
    formula_id="atr_pctile_v1",
    inputs=("SPY",),
    window=20,
    lookback=252,
)
def spy_atr_20d_pctile_252(ctx) -> pd.Series:
    """252-day percentile rank of SPY 20d ATR as a fraction of close."""
    frame = ctx.market_ohlc("SPY")
    atr_pct = create_atr_dataframe(frame, length=20)["atr"] / ctx.close("SPY")
    return rolling_pctile(atr_pct, 252)


@feature(scope="market", formula_id="above_sma_v1", inputs=("SPY",), sma_window=200)
def spy_above_sma_200(ctx) -> pd.Series:
    close = ctx.close("SPY")
    return (close > close.rolling(200).mean()).astype(int)


@feature(scope="market", formula_id="close_vs_sma_v1", inputs=("SPY",), sma_window=200)
def spy_close_vs_sma_200(ctx) -> pd.Series:
    close = ctx.close("SPY")
    return sanitize_ratio(close / close.rolling(200).mean() - 1.0)


@feature(
    scope="market",
    formula_id="close_vs_sma_vol_adj_v1",
    inputs=("SPY",),
    sma_window=200,
    vol_window=126,
)
def spy_close_vs_sma_vol_adj_200(ctx) -> pd.Series:
    """SPY distance to 200d SMA scaled by 126d annualized realized vol."""
    return close_vs_sma_vol_adj(ctx.close("SPY"), sma_window=200, vol_window=126)


@feature(scope="market", formula_id="log_sma_slope_v1", inputs=("SPY",), sma_window=20, horizon=20)
def spy_sma_20_slope_20d(ctx) -> pd.Series:
    sma = ctx.close("SPY").rolling(20).mean()
    return sanitize_ratio(np.log(sma / sma.shift(20)) / 20)


@feature(scope="market", formula_id="log_sma_slope_v1", inputs=("SPY",), sma_window=50, horizon=20)
def spy_sma_50_slope_20d(ctx) -> pd.Series:
    sma = ctx.close("SPY").rolling(50).mean()
    return sanitize_ratio(np.log(sma / sma.shift(20)) / 20)


@feature(scope="market", formula_id="log_sma_slope_v1", inputs=("SPY",), sma_window=200, horizon=20)
def spy_sma_200_slope_20d(ctx) -> pd.Series:
    sma = ctx.close("SPY").rolling(200).mean()
    return sanitize_ratio(np.log(sma / sma.shift(20)) / 20)


@feature(scope="market", formula_id="drawdown_from_high_v1", inputs=("SPY",), window=252)
def spy_drawdown_from_252d_high(ctx) -> pd.Series:
    """SPY close vs 252d rolling high (same formula as asset drawdown).

    Shares ``drawdown_from_high`` with ``drawdown_from_252d_high`` so both
    series are compatible with the same drawdown regime classifier.
    """
    return drawdown_from_high(ctx.close("SPY"), window=252)


@feature(scope="market", formula_id="range_position_v1", inputs=("SPY",), window=20)
def spy_range_position_20d(ctx) -> pd.Series:
    """SPY close location inside the 20-day high-low range.

    Shares ``range_position`` with asset ``range_position_20d``.
    """
    frame = ctx.market_ohlc("SPY")
    return range_position(frame["high"], frame["low"], frame["close"], window=20)


@feature(scope="market", formula_id="relative_volume_v1", inputs=("SPY",), window=20)
def spy_relative_volume_20d(ctx) -> pd.Series:
    """SPY volume vs prior 20-day average (same formula as asset relative volume).

    Shares ``relative_volume`` with asset ``relative_volume_20d``. Requires a
    ``volume`` column on the SPY market OHLC frame.
    """
    return relative_volume(ctx.market_ohlc("SPY")["volume"], window=20)
