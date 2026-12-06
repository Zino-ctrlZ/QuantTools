"""Derived feature Series with L1 memory and CustomCache L2 persistence.

Core loop: request feature names → load market history (default 1970 → last
NY business day) via datamanager → compute → cache (L1/L2) → slice to index.

Classifying endpoints compute the continuous feature, then map it to integer
regimes (``{name}_regime``) via ``trade.datamanager.feature.classify``.

Core Classes:
    FeatureDataManager: L1 → L2 → compute orchestration.
    FeatureResult: ``series`` dict return container.
    Feature: Registry row (name, compute, formula_id, scope, theme).
    ClassifierSpec: Continuous feature → boundaries / hysteresis / enum.
    FeatureTheme: Closed set of research theme ids (``str`` enum).
    validate_registry: Load-time wiring check (themes, inputs, scope).

Usage:
    >>> from trade.datamanager.feature import FeatureDataManager
    >>> mgr = FeatureDataManager()
    >>> market = mgr.get_market_features(index=df.index)
    >>> vendor = mgr.get_features_for_ticker("AAPL", features=["ret_20d"])
    >>> custom = mgr.get_features_from_ohlcv("AAPL", ohlcv, features=["ret_20d"])
    >>> regimes = mgr.get_market_classifying_features(features=["vix_vs_vix3m"])
"""

from trade.datamanager.feature.catalog import (
    FEATURE_SPECS,
    Feature,
    get_spec,
    list_features,
    list_features_by_theme,
)
from trade.datamanager.feature.classify import (
    CLASSIFIER_SPECS,
    ClassifierSpec,
    DisplayIntEnum,
    DrawdownFromHighRegime,
    TrueFalseRegime,
    VixTermStructureRegime,
    classify_regime,
    get_classifier,
    list_classifiers,
    missing_base_classifiers,
    register_classifier,
)
from trade.datamanager.feature.keys import MARKET_SYMBOL, feature_cache_key, regime_cache_key
from trade.datamanager.feature.l1 import FeatureL1Cache
from trade.datamanager.feature.manager import (
    FeatureDataManager,
    get_feature_data_manager,
    reset_feature_data_manager,
)
from trade.datamanager.feature.regimes import (
    MARKET_REGIME_WINDOWS,
    MarketRegimeId,
    MarketRegimeWindow,
    get_market_regime,
    list_market_regimes,
)
from trade.datamanager.feature.result import FeatureResult
from trade.datamanager.feature.compute.validate import validate_registry
from trade.datamanager.feature.themes import (
    ASSET_FEATURE_THEMES,
    FEATURE_THEMES,
    FeatureTheme,
    REGIME_FEATURE_THEMES,
    coerce_theme,
    map_entry_prefixed_feature_to_theme,
    map_features_to_themes,
)

__all__ = [
    "ASSET_FEATURE_THEMES",
    "CLASSIFIER_SPECS",
    "ClassifierSpec",
    "DisplayIntEnum",
    "DrawdownFromHighRegime",
    "FEATURE_SPECS",
    "FEATURE_THEMES",
    "Feature",
    "FeatureDataManager",
    "FeatureL1Cache",
    "FeatureResult",
    "FeatureTheme",
    "MARKET_REGIME_WINDOWS",
    "MARKET_SYMBOL",
    "MarketRegimeId",
    "MarketRegimeWindow",
    "REGIME_FEATURE_THEMES",
    "TrueFalseRegime",
    "VixTermStructureRegime",
    "classify_regime",
    "coerce_theme",
    "feature_cache_key",
    "get_classifier",
    "get_feature_data_manager",
    "get_market_regime",
    "get_spec",
    "list_classifiers",
    "list_features",
    "list_features_by_theme",
    "list_market_regimes",
    "map_entry_prefixed_feature_to_theme",
    "map_features_to_themes",
    "missing_base_classifiers",
    "register_classifier",
    "regime_cache_key",
    "reset_feature_data_manager",
    "validate_registry",
]
