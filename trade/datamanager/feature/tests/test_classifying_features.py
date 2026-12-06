"""Integration tests for FeatureDataManager classifying endpoints."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from trade.datamanager.feature.classify import VixTermStructureRegime, get_classifier
from trade.datamanager.feature.keys import regime_cache_key
from trade.datamanager.feature.manager import FeatureDataManager, reset_feature_data_manager
from trade.datamanager.feature.result import FeatureResult


@pytest.fixture(autouse=True)
def _reset_manager():
    """Isolate each test from singleton / disk state."""
    reset_feature_data_manager()
    yield
    reset_feature_data_manager()


def _synth_ohlc(start: str, periods: int, seed: int = 0) -> pd.DataFrame:
    """Build a simple OHLC frame for seeding."""
    idx = pd.bdate_range(start, periods=periods)
    rng = np.random.default_rng(seed)
    close = 100 + np.cumsum(rng.normal(0, 1, size=periods))
    return pd.DataFrame(
        {
            "open": close,
            "high": close + 1,
            "low": close - 1,
            "close": close,
        },
        index=idx,
    )


def _seed_vix_term_structure(mgr: FeatureDataManager, periods: int = 400) -> pd.DatetimeIndex:
    """Seed SPY / VIX / VIX3M so ``vix_vs_vix3m`` can compute."""
    idx = pd.bdate_range("2019-01-01", periods=periods)
    rng = np.random.default_rng(21)
    spy_close = 100 + np.cumsum(rng.normal(0, 1, size=periods))
    vix_close = 15 + np.abs(rng.normal(0, 3, size=periods))
    ## Keep VIX3M near VIX so the ratio wanders around contango / flat.
    vix3m_close = vix_close * (1.05 + 0.05 * np.sin(np.linspace(0, 8, periods)))
    for symbol, close in (
        ("SPY", spy_close),
        ("VIX", vix_close),
        ("VIX3M", vix3m_close),
    ):
        frame = pd.DataFrame(
            {
                "open": close,
                "high": close + 1,
                "low": np.maximum(close - 1, 0.1),
                "close": close,
            },
            index=idx,
        )
        mgr.inputs.seed_ohlc({symbol: frame})
    return idx


def test_get_market_classifying_features_returns_regime_series() -> None:
    """Market classifying endpoint returns int regimes and can label them."""
    mgr = FeatureDataManager()
    idx = _seed_vix_term_structure(mgr)

    result = mgr.get_market_classifying_features(
        features=["vix_vs_vix3m"],
        start=idx[50],
        end=idx[-1],
        recompute=True,
    )
    assert isinstance(result, FeatureResult)
    assert set(result.series) == {"vix_vs_vix3m_regime"}
    regimes = result.series["vix_vs_vix3m_regime"]
    assert regimes.dtype == np.int16 or np.issubdtype(regimes.dtype, np.integer)
    assert set(regimes.unique()).issubset({-1, 1, 2, 3, 4, 5, 6})
    assert regimes.index.min() >= pd.Timestamp(idx[50]).normalize()

    labeled = mgr.get_market_classifying_features(
        features=["vix_vs_vix3m"],
        start=idx[50],
        end=idx[-1],
        as_labels=True,
    ).series["vix_vs_vix3m_regime"]
    assert labeled.dtype == object
    assert set(labeled.unique()).issubset(set(VixTermStructureRegime))
    assert isinstance(labeled.iloc[0], VixTermStructureRegime)
    assert (regimes == VixTermStructureRegime.NAN).dtype == bool
    assert (labeled == VixTermStructureRegime.NAN).dtype == bool


def test_classifying_reuses_regime_l1_cache() -> None:
    """Second classifying call hits L1 without recomputing regimes."""
    mgr = FeatureDataManager()
    idx = _seed_vix_term_structure(mgr)
    first = mgr.get_market_classifying_features(
        features=["vix_vs_vix3m"],
        end=idx[-1],
        recompute=True,
    )
    clf = get_classifier("vix_vs_vix3m")
    from trade.datamanager.feature.catalog import get_spec

    key = regime_cache_key(
        mgr,
        symbol="__MARKET__",
        source_feature="vix_vs_vix3m",
        classifier_formula_id=clf.formula_id,
        source_formula_id=get_spec("vix_vs_vix3m").formula_id,
    )
    assert mgr._l1.get(key) is not None

    second = mgr.get_market_classifying_features(
        features=["vix_vs_vix3m"],
        end=idx[-1],
    )
    pd.testing.assert_series_equal(
        first.series["vix_vs_vix3m_regime"],
        second.series["vix_vs_vix3m_regime"],
        check_names=False,
    )


def test_classifying_missing_feature_raises() -> None:
    """Explicit unclassified feature raises an informative KeyError."""
    mgr = FeatureDataManager()
    _seed_vix_term_structure(mgr, periods=80)
    with pytest.raises(KeyError, match="No classifier for feature 'not_a_classifier'"):
        mgr.get_market_classifying_features(features=["not_a_classifier"])


def test_classifying_above_sma_boolean() -> None:
    """Boolean above-SMA features classify into TrueFalseRegime ints."""
    from trade.datamanager.feature.classify import TrueFalseRegime

    mgr = FeatureDataManager()
    idx = _seed_vix_term_structure(mgr, periods=300)
    result = mgr.get_market_classifying_features(
        features=["spy_above_sma_200"],
        end=idx[-1],
        recompute=True,
    )
    regimes = result.series["spy_above_sma_200_regime"]
    assert set(regimes.unique()).issubset(
        {TrueFalseRegime.NAN, TrueFalseRegime.FALSE, TrueFalseRegime.TRUE}
    )


def test_classifying_from_ohlcv_drawdown() -> None:
    """Caller-OHLCV classifying path returns asset drawdown regimes."""
    asset = _synth_ohlc("2019-01-01", 400, seed=5)
    spy = _synth_ohlc("2019-01-01", 400, seed=6)
    mgr = FeatureDataManager()
    mgr.inputs.seed_ohlc({"SPY": spy})

    result = mgr.get_classifying_features_from_ohlcv(
        "AAPL",
        asset,
        features=["drawdown_from_252d_high"],
        end=asset.index.max(),
        recompute=True,
    )
    assert set(result.series) == {"drawdown_from_252d_high_regime"}
    regimes = result.series["drawdown_from_252d_high_regime"]
    assert regimes.notna().all()
    assert set(regimes.unique()).issubset({-1, 1, 2, 3, 4, 5, 6})
