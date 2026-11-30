"""Asset volatility / ATR / high-distance / relative-strength features."""

from __future__ import annotations

import numpy as np
import pandas as pd

from trade.backtester_.indicators import create_atr_dataframe
from trade.datamanager.feature.compute.registry import feature
from trade.datamanager.feature.compute.transforms import (
    annualized_realized_vol,
    drawdown_from_high,
    rolling_pctile,
    vol_adjusted_relative_momentum,
)


@feature(scope="asset", formula_id="asset_realized_vol_v1", inputs=("close",), window=20)
def realized_vol_20d(ctx) -> pd.Series:
    return annualized_realized_vol(ctx.asset_close(), 20)


@feature(
    scope="asset",
    formula_id="asset_realized_vol_pctile_v1",
    inputs=("close",),
    window=20,
    lookback=252,
)
def realized_vol_20d_pctile_252(ctx) -> pd.Series:
    """252-day percentile rank of 20d realized volatility."""
    return rolling_pctile(annualized_realized_vol(ctx.asset_close(), 20), 252)


@feature(scope="asset", formula_id="asset_vol_ratio_v1", inputs=("close",), short_window=20, long_window=126)
def vol_ratio_20d_vs_126d(ctx) -> pd.Series:
    daily = ctx.asset_close().pct_change()
    short = daily.rolling(20).std() * np.sqrt(252)
    long = daily.rolling(126).std() * np.sqrt(252)
    return short / long.replace(0, np.nan)


@feature(scope="asset", formula_id="asset_atr_pct_v1", inputs=("ohlcv",), window=20)
def atr_20d_pct(ctx) -> pd.Series:
    atr = create_atr_dataframe(ctx.ohlcv, length=20)["atr"]
    return atr / ctx.asset_close()


@feature(
    scope="asset",
    formula_id="asset_atr_pctile_v1",
    inputs=("ohlcv",),
    window=20,
    lookback=252,
)
def atr_20d_pctile_252(ctx) -> pd.Series:
    """252-day percentile rank of 20d ATR as a fraction of close."""
    atr_pct = create_atr_dataframe(ctx.ohlcv, length=20)["atr"] / ctx.asset_close()
    return rolling_pctile(atr_pct, 252)


@feature(scope="asset", formula_id="asset_dist_from_high_v1", inputs=("close",), window=60)
def dist_from_60d_high(ctx) -> pd.Series:
    close = ctx.asset_close()
    return close / close.rolling(60).max() - 1.0


@feature(scope="asset", formula_id="asset_drawdown_from_high_v1", inputs=("close",), window=252)
def drawdown_from_252d_high(ctx) -> pd.Series:
    """Asset close vs 252d rolling high (fractional drawdown, no normalization)."""
    return drawdown_from_high(ctx.asset_close(), window=252)


@feature(
    scope="asset",
    formula_id="relative_momentum_vol_adj_v1",
    inputs=("close", "SPY"),
    horizon=20,
    vol_window=60,
)
def asset_spy_relative_momentum_vol_adj_20d(ctx) -> pd.Series:
    """Asset vs SPY 20d relative momentum scaled by 60d relative-return vol."""
    close = ctx.asset_close()
    spy = ctx.close("SPY").reindex(close.index)
    return vol_adjusted_relative_momentum(close, spy, 20, 60)


@feature(
    scope="asset",
    formula_id="asset_vs_spy_ret_v1",
    inputs=("close", "SPY"),
    horizon=60,
    deprecated=True,
)
def asset_vs_spy_ret_60d(ctx) -> pd.Series:
    """Soft-retired raw asset/SPY 60d relative return (use vol-adj 20d)."""
    close = ctx.asset_close()
    spy = ctx.close("SPY").reindex(close.index)
    return (close / close.shift(60)) / (spy / spy.shift(60)) - 1.0
