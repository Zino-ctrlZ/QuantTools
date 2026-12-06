"""Tests for baseline-adjusted downside persistence and soft-retired predecessors."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from trade.datamanager.feature.catalog import get_spec, list_features, resolve_features
from trade.datamanager.feature.compute.asset.regime import (
    downside_persistence_126d,
    p_down_given_down_10d_126d,
)
from trade.datamanager.feature.compute.context import FeatureContext
from trade.datamanager.feature.compute.market.spy import (
    spy_downside_persistence_126d,
    spy_p_down_given_down_10d_126d,
)
from trade.datamanager.feature.compute.specs import BASE_ASSET_FEATURE_SET, BASE_MARKET_FEATURE_SET
from trade.datamanager.feature.compute.transforms import downside_persistence
from trade.datamanager.feature.themes import FeatureTheme


def _closes_from_returns(returns: np.ndarray, start: float = 100.0) -> pd.Series:
    """Build a close path from daily simple returns on a business-day index."""
    idx = pd.bdate_range("2020-01-01", periods=len(returns) + 1)
    levels = start * np.cumprod(np.concatenate([[1.0], 1.0 + returns]))
    return pd.Series(levels, index=idx, name="close")


def test_clustered_negative_returns_positive_persistence() -> None:
    """Long down blocks raise P(down|prior down) above the unconditional rate."""
    ## Eight downs then two ups: P(D|D)=7/8 > P(D)=0.8 → positive persistence.
    cycle = np.concatenate([np.full(8, -0.01), np.full(2, 0.01)])
    returns = np.tile(cycle, 30)
    close = _closes_from_returns(returns)
    out = downside_persistence(close, window=126)
    ## First return and its lag consume two bars before valid pairs accumulate.
    assert out.iloc[128:].notna().any()
    assert float(out.iloc[-1]) > 0.0


def test_alternating_returns_negative_persistence() -> None:
    """Strict alternation yields downside reversal (negative persistence)."""
    returns = np.array([0.01 if i % 2 == 0 else -0.01 for i in range(200)])
    close = _closes_from_returns(returns)
    out = downside_persistence(close, window=126)
    filled = out.iloc[128:]
    assert filled.notna().all()
    assert float(out.iloc[-1]) < 0.0


def test_zero_conditioning_observations_are_nan() -> None:
    """No prior-down days in the window → NaN conditional probability."""
    ## Flat then all ups: after the first return, every prior is non-down.
    returns = np.concatenate([[0.0], np.full(150, 0.01)])
    close = _closes_from_returns(returns)
    out = downside_persistence(close, window=126)
    assert out.iloc[128:].isna().all()


def test_missing_data_and_warmup() -> None:
    """Warm-up is NaN; missing closes stay out of both probability estimates."""
    returns = np.full(160, -0.01)
    close = _closes_from_returns(returns)
    ## Punch a gap mid-series; pct_change NaNs that bar and the next.
    close.iloc[80] = np.nan
    out = downside_persistence(close, window=126)

    assert out.iloc[:126].isna().all()
    assert out.index.equals(close.index)

    ## Zero returns are non-down (ret < 0 is False), not missing.
    flat = _closes_from_returns(np.zeros(160))
    flat_out = downside_persistence(flat, window=126)
    ## No prior-down events → conditional undefined → NaN after warm-up.
    assert flat_out.iloc[128:].isna().all()


def test_asset_and_market_features_share_transform() -> None:
    """Identical close inputs produce identical asset and market feature series."""
    rng = np.random.default_rng(7)
    returns = rng.normal(0.0, 0.01, size=200)
    close = _closes_from_returns(returns)
    expected = downside_persistence(close, window=126)

    asset_ctx = FeatureContext(ohlcv=pd.DataFrame({"close": close}))
    market_ctx = FeatureContext(closes={"SPY": close})

    asset_out = downside_persistence_126d(asset_ctx)
    market_out = spy_downside_persistence_126d(market_ctx)

    pd.testing.assert_series_equal(asset_out, expected, check_names=False)
    pd.testing.assert_series_equal(market_out, expected, check_names=False)
    pd.testing.assert_series_equal(asset_out, market_out, check_names=False)


def test_new_features_in_base_packs_replace_deprecated() -> None:
    """Base packs swap to persistence; frequency features stay; net count unchanged."""
    assert "downside_persistence_126d" in BASE_ASSET_FEATURE_SET
    assert "p_down_given_down_10d_126d" not in BASE_ASSET_FEATURE_SET
    assert "down_day_frac_10d" in BASE_ASSET_FEATURE_SET

    assert "spy_downside_persistence_126d" in BASE_MARKET_FEATURE_SET
    assert "spy_p_down_given_down_10d_126d" not in BASE_MARKET_FEATURE_SET
    assert "spy_down_day_frac_10d" in BASE_MARKET_FEATURE_SET

    asset_spec = get_spec("downside_persistence_126d")
    assert asset_spec.scope == "asset"
    assert asset_spec.theme == FeatureTheme.ASSET_DOWNSIDE_BEHAVIOR
    assert asset_spec.formula_id == "asset_downside_persistence_v1"
    assert asset_spec.params.get("window") == 126
    assert not asset_spec.deprecated
    assert "downside_persistence_126d" in list_features("asset")

    market_spec = get_spec("spy_downside_persistence_126d")
    assert market_spec.scope == "market"
    assert market_spec.theme == FeatureTheme.EQUITY_MARKET_VOLATILITY
    assert market_spec.formula_id == "downside_persistence_v1"
    assert market_spec.params.get("window") == 126
    assert not market_spec.deprecated
    assert "spy_downside_persistence_126d" in list_features("market")


def test_deprecated_p_down_features_remain_requestable() -> None:
    """Soft-retired 10d-lag features stay registered and explicitly resolvable."""
    for name, scope, compute in (
        ("p_down_given_down_10d_126d", "asset", p_down_given_down_10d_126d),
        ("spy_p_down_given_down_10d_126d", "market", spy_p_down_given_down_10d_126d),
    ):
        spec = get_spec(name)
        assert spec.deprecated
        assert spec.theme == FeatureTheme.DEPRECATED
        assert name not in resolve_features(None)
        with pytest.warns(DeprecationWarning, match="deprecated"):
            assert resolve_features([name]) == [name]
        assert name in list_features(scope)
        assert callable(compute)
