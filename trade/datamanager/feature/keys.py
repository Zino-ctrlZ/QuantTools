"""Cache key helpers for FeatureDataManager L1/L2 entries.

Each durable feature is one ``pd.Series`` addressed by symbol (ticker or
``__MARKET__``), feature name, and ``formula_id``. Caller-supplied OHLCV uses
the same shape with ``bars="custom"`` so it cannot collide with vendor-backed
hist keys; those custom keys are L1-only by manager policy.

Regime Series use the same key shape with ``feature="{name}_regime"`` and a
composite ``formula_id`` that embeds both the classifier id and the source
feature id so either math change busts the regime cache.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from trade.datamanager._enums import ArtifactType, Interval, SeriesId

if TYPE_CHECKING:
    from trade.datamanager.base import BaseDataManager

## Synthetic symbol for market-only features shared across tickers.
MARKET_SYMBOL: str = "__MARKET__"

## Extra key part for caller-supplied OHLCV (L1 only; never written to L2).
CUSTOM_BARS_TAG: str = "custom"


def feature_cache_key(
    manager: "BaseDataManager",
    *,
    symbol: str,
    feature: str,
    formula_id: str,
    interval: Interval = Interval.EOD,
    custom_bars: bool = False,
) -> str:
    """Build a namespaced CustomCache key for one feature Series.

    Args:
        manager: Manager providing ``make_key`` (usually ``FeatureDataManager``).
        symbol: Ticker or ``MARKET_SYMBOL`` for market-scope features.
        feature: Catalog feature name (e.g. ``spy_ret_20d``).
        formula_id: Stable formula identity from ``Feature``.
        interval: Bar interval; features are EOD-only today.
        custom_bars: When True, tag the key as caller OHLCV (L1-only path).

    Returns:
        Deterministic cache key string.
    """
    extra = {}
    if custom_bars:
        extra["bars"] = CUSTOM_BARS_TAG
    return manager.make_key(
        symbol=symbol,
        interval=interval,
        artifact_type=ArtifactType.FEATURE,
        series_id=SeriesId.HIST,
        feature=feature,
        formula_id=formula_id,
        **extra,
    )


def regime_cache_key(
    manager: "BaseDataManager",
    *,
    symbol: str,
    source_feature: str,
    classifier_formula_id: str,
    source_formula_id: str,
    interval: Interval = Interval.EOD,
    custom_bars: bool = False,
) -> str:
    """Build an L1/L2 key for one classified regime Series.

    Embeds both classifier and source ``formula_id`` values so changing either
    the continuous math or the regime mapping invalidates the cache.

    Classifier ``formula_id`` rule of thumb: bump it when the meaning of the
    stored integers changes (boundaries, hysteresis, or int↔state mapping).
    Skip the bump when you only rename enum member labels for display.

    Args:
        manager: Manager providing ``make_key``.
        symbol: Ticker or ``MARKET_SYMBOL``.
        source_feature: Continuous feature name (regime key becomes
            ``{source_feature}_regime``).
        classifier_formula_id: ``ClassifierSpec.formula_id``.
        source_formula_id: Continuous ``Feature.formula_id``.
        interval: Bar interval; EOD-only today.
        custom_bars: When True, tag as caller OHLCV (L1-only path).

    Returns:
        Deterministic cache key string.
    """
    return feature_cache_key(
        manager,
        symbol=symbol,
        feature=f"{source_feature}_regime",
        formula_id=f"{classifier_formula_id}__src_{source_formula_id}",
        interval=interval,
        custom_bars=custom_bars,
    )
