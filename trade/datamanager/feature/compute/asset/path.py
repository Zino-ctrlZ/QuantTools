"""Asset path-structure features (ADX / Aroon / choppiness)."""

from __future__ import annotations

import pandas as pd

from trade.datamanager.feature.compute.asset import indicators as ind
from trade.datamanager.feature.compute.registry import feature


@feature(scope="asset", formula_id="asset_ohlcv_v1", inputs=("ohlcv",))
def adx_20d(ctx) -> pd.Series:
    return ind._adx_20d(ctx.asset_col("high"), ctx.asset_col("low"), ctx.asset_close())


@feature(
    scope="asset",
    formula_id="asset_ohlcv_v1",
    inputs=("ohlcv",),
    deprecated=True,
)
def aroon_oscillator_20d(ctx) -> pd.Series:
    """Soft-retired 20d Aroon oscillator (redundant with momentum / range).

    Remains registered and explicitly requestable for backward compatibility.
    Prefer ``ret_vol_adj_20d``, ``kaufman_er_20d``, ``adx_20d``, and
    ``range_position_20d``. No regime classifier is planned for this feature.
    """
    return ind._aroon_oscillator_20d(ctx.asset_col("high"), ctx.asset_col("low"))


@feature(scope="asset", formula_id="asset_ohlcv_v1", inputs=("ohlcv",))
def choppiness_index_20d(ctx) -> pd.Series:
    return ind._choppiness_index_20d(ctx.asset_col("high"), ctx.asset_col("low"), ctx.asset_close())
