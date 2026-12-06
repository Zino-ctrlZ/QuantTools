"""Frozen classifier rows registered into ``CLASSIFIER_SPECS``.

Importing this module populates the registry. Add new classifiers here (or
in a sibling definitions module that calls ``register_classifier``).

``formula_id`` rule of thumb: bump when the meaning of stored integers
changes; skip when only renaming enum labels for display.
"""

from __future__ import annotations

from enum import IntEnum
from typing import Iterable, Tuple, Type

from trade.datamanager.feature.classify.labels import (
    AbsoluteMomentumRegime,
    AdxRegime,
    DownsideFrequencyRegime,
    DownsidePersistenceRegime,
    DrawdownFromHighRegime,
    EfficiencyRatioRegime,
    ImpliedRealizedVolRatioRegime,
    RangePositionRegime,
    RealizedVolRatioRegime,
    RelativeMomentumRegime,
    RelativeVolumeRegime,
    SmaDistanceRegime,
    TrueFalseRegime,
    VixLevelRegime,
    VixTermStructureRegime,
    VolatilityPercentileRegime,
    ZscoreRegime,
)
from trade.datamanager.feature.classify.registry import register_classifier
from trade.datamanager.feature.classify.specs import ClassifierSpec


def _register_many(
    source_features: Iterable[str],
    *,
    boundaries: Tuple[float, ...],
    hysteresis: float,
    states: Type[IntEnum],
    formula_id: str,
) -> None:
    """Register the same mapping for each continuous feature name.

    Args:
        source_features: Continuous catalog feature names.
        boundaries: Shared ascending cut points.
        hysteresis: Shared hysteresis band.
        states: Shared ``DisplayIntEnum`` (``NAN = -1``).
        formula_id: Shared cache-bust id for this mapping family.
    """
    for name in source_features:
        register_classifier(
            ClassifierSpec(
                source_feature=name,
                boundaries=boundaries,
                hysteresis=hysteresis,
                states=states,
                formula_id=formula_id,
            )
        )


## --- VIX term structure ----------------------------------------------------

register_classifier(
    ClassifierSpec(
        source_feature="vix_vs_vix3m",
        boundaries=(-0.20, -0.10, 0.0, 0.10, 0.20),
        hysteresis=0.02,
        states=VixTermStructureRegime,
        formula_id="vix_term_structure_v2",
    )
)

## --- Absolute VIX level (v2, six states) ------------------------------------

register_classifier(
    ClassifierSpec(
        source_feature="vix_level",
        boundaries=(12.0, 15.0, 20.0, 30.0, 40.0),
        hysteresis=0.5,
        states=VixLevelRegime,
        formula_id="vix_level_v2",
    )
)

## --- Drawdown from high ----------------------------------------------------

_register_many(
    ("drawdown_from_252d_high", "spy_drawdown_from_252d_high"),
    boundaries=(-0.40, -0.30, -0.20, -0.10, -0.05),
    hysteresis=0.01,
    states=DrawdownFromHighRegime,
    formula_id="drawdown_from_high_regime_v2",
)

## --- Relative volume -------------------------------------------------------

_register_many(
    ("relative_volume_20d", "spy_relative_volume_20d"),
    boundaries=(0.60, 0.80, 1.20, 1.50, 2.00),
    hysteresis=0.05,
    states=RelativeVolumeRegime,
    formula_id="relative_volume_20d_regime_v1",
)

## --- Range position --------------------------------------------------------

_register_many(
    ("range_position_20d", "spy_range_position_20d"),
    boundaries=(0.10, 0.30, 0.70, 0.90),
    hysteresis=0.075,
    states=RangePositionRegime,
    formula_id="range_position_20d_regime_v1",
)

## --- Volatility percentiles (ATR / rvol / VIX) ------------------------------

_register_many(
    (
        "atr_20d_pctile_252",
        "realized_vol_20d_pctile_252",
        "spy_atr_20d_pctile_252",
        "spy_realized_vol_20d_pctile_252",
        "vix_pctile_252",
    ),
    boundaries=(0.10, 0.30, 0.70, 0.90),
    hysteresis=0.025,
    states=VolatilityPercentileRegime,
    formula_id="volatility_percentile_252_regime_v1",
)

## --- Downside persistence / frequency --------------------------------------

_register_many(
    ("downside_persistence_126d", "spy_downside_persistence_126d"),
    boundaries=(-0.05, 0.05),
    hysteresis=0.0,
    states=DownsidePersistenceRegime,
    formula_id="downside_persistence_126d_regime_v1",
)

_register_many(
    ("down_day_frac_10d", "spy_down_day_frac_10d"),
    boundaries=(0.3, 0.4, 0.6, 0.7),
    hysteresis=0.05,
    states=DownsideFrequencyRegime,
    formula_id="down_day_frac_10d_regime_v1",
)

## --- Relative momentum (vol-adj) -------------------------------------------

_register_many(
    (
        "asset_spy_relative_momentum_vol_adj_20d",
        "xly_xlp_relative_momentum_vol_adj_20d",
        "iwm_spy_relative_momentum_vol_adj_20d",
        "qqq_spy_relative_momentum_vol_adj_20d",
        "eem_spy_relative_momentum_vol_adj_20d",
        "gld_spy_relative_momentum_vol_adj_20d",
        "dbc_spy_relative_momentum_vol_adj_20d",
    ),
    boundaries=(-1.5, -0.5, 0.5, 1.5),
    hysteresis=0.2,
    states=RelativeMomentumRegime,
    formula_id="relative_momentum_vol_adj_20d_regime_v1",
)

## --- Absolute vol-adj returns ----------------------------------------------

_register_many(
    ("ret_vol_adj_20d", "spy_ret_vol_adj_20d", "uup_ret_vol_adj_20d"),
    boundaries=(-1.5, -0.5, 0.5, 1.5),
    hysteresis=0.2,
    states=AbsoluteMomentumRegime,
    formula_id="ret_vol_adj_20d_regime_v1",
)

## --- Close vs SMA (vol-adj) ------------------------------------------------

_register_many(
    (
        "close_vs_sma_vol_adj_200",
        "spy_close_vs_sma_vol_adj_200",
        "uup_close_vs_sma_vol_adj_200",
    ),
    boundaries=(-0.35, -0.15, 0.15, 0.75),
    hysteresis=0.05,
    states=SmaDistanceRegime,
    formula_id="close_vs_sma_vol_adj_200_regime_v1",
)

## --- Ratio z-scores --------------------------------------------------------

_register_many(
    ("rsp_spy_ratio_zscore", "xle_xlu_ratio_zscore", "xlu_spy_zscore"),
    boundaries=(-2.0, -1.0, 1.0, 2.0),
    hysteresis=0.1,
    states=ZscoreRegime,
    formula_id="ratio_zscore_regime_v1",
)

## --- Realized vol ratio / IV−RV --------------------------------------------

_register_many(
    ("vol_ratio_20d_vs_126d", "spy_vol_ratio_20d_vs_126d"),
    boundaries=(0.8, 1.2, 1.5),
    hysteresis=0.05,
    states=RealizedVolRatioRegime,
    formula_id="vol_ratio_20d_vs_126d_regime_v1",
)

register_classifier(
    ClassifierSpec(
        source_feature="vix_spy_rvol_20_ratio",
        boundaries=(0.8, 1.2, 1.6),
        hysteresis=0.1,
        states=ImpliedRealizedVolRatioRegime,
        formula_id="vix_spy_rvol_20_ratio_regime_v1",
    )
)

## --- Kaufman ER ------------------------------------------------------------

_register_many(
    ("kaufman_er_20d", "spy_kaufman_er_20d"),
    boundaries=(0.3, 0.4),
    hysteresis=0.05,
    states=EfficiencyRatioRegime,
    formula_id="kaufman_er_20d_regime_v1",
)

## --- ADX -------------------------------------------------------------------

_register_many(
    ("adx_20d", "spy_adx_20d"),
    boundaries=(20.0, 25.0, 40.0, 50.0),
    hysteresis=1.0,
    states=AdxRegime,
    formula_id="adx_20d_regime_v1",
)

## --- Above SMA (boolean 0/1) -----------------------------------------------

_register_many(
    ("above_sma_200", "spy_above_sma_200"),
    boundaries=(0.5,),
    hysteresis=0.0,
    states=TrueFalseRegime,
    formula_id="above_sma_200_regime_v1",
)
