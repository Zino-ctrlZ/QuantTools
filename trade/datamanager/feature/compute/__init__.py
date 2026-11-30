"""Feature formula package: family modules + shared transforms / registry."""

from trade.datamanager.feature.compute.definitions import (
    ASSET_IV_RVOL_FEATURES,
    ASSET_SETUP_FEATURES,
    FEATURE_SPECS,
    Feature,
    MARKET_SETUP_FEATURES,
)
from trade.datamanager.feature.compute.families import load_families
from trade.datamanager.feature.compute.registry import get_feature, iv_keys_for_features, symbols_for_features
from trade.datamanager.feature.compute.transforms import (
    annualized_realized_vol,
    close_vs_sma_vol_adj,
    efficiency_ratio,
    ratio_zscore,
    relative_momentum,
    rolling_pctile,
    rolling_zscore,
    vol_adjusted_relative_momentum,
    vol_adjusted_return,
)

load_families()

__all__ = [
    "ASSET_IV_RVOL_FEATURES",
    "ASSET_SETUP_FEATURES",
    "FEATURE_SPECS",
    "Feature",
    "MARKET_SETUP_FEATURES",
    "annualized_realized_vol",
    "close_vs_sma_vol_adj",
    "efficiency_ratio",
    "get_feature",
    "iv_keys_for_features",
    "load_families",
    "ratio_zscore",
    "relative_momentum",
    "rolling_pctile",
    "rolling_zscore",
    "symbols_for_features",
    "vol_adjusted_relative_momentum",
    "vol_adjusted_return",
]
