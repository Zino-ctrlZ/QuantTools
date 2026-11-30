"""Discrete regime classification for continuous ``trade.datamanager.feature`` Series.

Turns a continuous feature (for example ``vix_vs_vix3m``) into an integer
regime Series with optional hysteresis. Manager endpoints compute the
continuous feature, classify it, cache the ints, and return
``FeatureResult`` keys named ``{feature}_regime``.

Missing values use state ``-1`` (``NAN``). Positive regime codes start at
``1``.

``formula_id`` note:
    One ``formula_id`` is enough for cache invalidation. Bump it when the
    meaning of the stored integers changes (boundaries, hysteresis, or
    int↔state mapping). Skip the bump when you only rename enum member
    labels for display.

Core Classes:
    ClassifierSpec: Frozen source-feature → boundaries / hysteresis / enum.

Core Functions:
    classify_regime: Stateful hysteresis engine.
    get_classifier / resolve_classifying_features: Registry lookup.
    missing_base_classifiers: BASE pack coverage gaps.

Usage:
    >>> from trade.datamanager.feature import FeatureDataManager
    >>> mgr = FeatureDataManager()
    >>> out = mgr.get_market_classifying_features(
    ...     features=["vix_vs_vix3m"], start="2020-01-01", end="2020-06-01"
    ... )
    >>> out.series["vix_vs_vix3m_regime"].head()
"""

from trade.datamanager.feature.classify.engine import (
    MISSING_STATE,
    classify_panel,
    classify_regime,
)
from trade.datamanager.feature.classify.labels import (
    AbsoluteMomentumRegime,
    AdxRegime,
    DisplayIntEnum,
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
from trade.datamanager.feature.classify.registry import (
    get_classifier,
    list_classifiers,
    missing_base_classifiers,
    register_classifier,
    regime_series_as_labels,
    resolve_classifying_features,
)
from trade.datamanager.feature.classify.specs import CLASSIFIER_SPECS, ClassifierSpec

## Side effect: populate CLASSIFIER_SPECS with frozen rows.
from trade.datamanager.feature.classify import definitions as _definitions  # noqa: F401

__all__ = [
    "CLASSIFIER_SPECS",
    "MISSING_STATE",
    "AbsoluteMomentumRegime",
    "AdxRegime",
    "ClassifierSpec",
    "DisplayIntEnum",
    "DownsideFrequencyRegime",
    "DownsidePersistenceRegime",
    "DrawdownFromHighRegime",
    "EfficiencyRatioRegime",
    "ImpliedRealizedVolRatioRegime",
    "RangePositionRegime",
    "RealizedVolRatioRegime",
    "RelativeMomentumRegime",
    "RelativeVolumeRegime",
    "SmaDistanceRegime",
    "TrueFalseRegime",
    "VixLevelRegime",
    "VixTermStructureRegime",
    "VolatilityPercentileRegime",
    "ZscoreRegime",
    "classify_panel",
    "classify_regime",
    "get_classifier",
    "list_classifiers",
    "missing_base_classifiers",
    "register_classifier",
    "regime_series_as_labels",
    "resolve_classifying_features",
]
