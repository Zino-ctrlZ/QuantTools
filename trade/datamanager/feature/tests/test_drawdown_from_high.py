"""Tests for shared drawdown-from-high transform and base-pack Aroon swap."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from trade.datamanager.feature.catalog import get_spec, list_features, resolve_features
from trade.datamanager.feature.compute.asset.path import aroon_oscillator_20d
from trade.datamanager.feature.compute.asset.vol import drawdown_from_252d_high
from trade.datamanager.feature.compute.context import FeatureContext
from trade.datamanager.feature.compute.market.spy import spy_drawdown_from_252d_high
from trade.datamanager.feature.compute.specs import BASE_ASSET_FEATURE_SET, BASE_MARKET_FEATURE_SET
from trade.datamanager.feature.compute.transforms import drawdown_from_high
from trade.datamanager.feature.themes import FeatureTheme


def _closes_from_returns(returns: np.ndarray, start: float = 100.0) -> pd.Series:
    """Build a close path from daily simple returns on a business-day index."""
    idx = pd.bdate_range("2020-01-01", periods=len(returns) + 1)
    levels = start * np.cumprod(np.concatenate([[1.0], 1.0 + returns]))
    return pd.Series(levels, index=idx, name="close")


def test_drawdown_from_high_matches_hand_formula() -> None:
    """Shared helper equals close / rolling_max - 1 with 252d warm-up NaNs."""
    rng = np.random.default_rng(11)
    close = _closes_from_returns(rng.normal(0.0, 0.01, size=400))
    window = 252

    got = drawdown_from_high(close, window=window)
    expected = close / close.rolling(window).max() - 1.0

    pd.testing.assert_series_equal(got, expected, check_names=False)
    assert got.iloc[: window - 1].isna().all()
    assert got.iloc[window - 1 :].notna().all()
    assert float(got.max()) <= 0.0 + 1e-12


def test_asset_and_spy_features_share_transform() -> None:
    """Identical closes yield identical asset and SPY drawdown series."""
    rng = np.random.default_rng(19)
    close = _closes_from_returns(rng.normal(0.0, 0.012, size=350))
    expected = drawdown_from_high(close, window=252)

    asset_ctx = FeatureContext(ohlcv=pd.DataFrame({"close": close}))
    market_ctx = FeatureContext(closes={"SPY": close})

    asset_out = drawdown_from_252d_high(asset_ctx)
    market_out = spy_drawdown_from_252d_high(market_ctx)

    pd.testing.assert_series_equal(asset_out, expected, check_names=False)
    pd.testing.assert_series_equal(market_out, expected, check_names=False)
    pd.testing.assert_series_equal(asset_out, market_out, check_names=False)


def test_spy_drawdown_registered_and_in_base_market_pack() -> None:
    """SPY drawdown is market-scoped, themed, and in the starter market pack."""
    name = "spy_drawdown_from_252d_high"
    spec = get_spec(name)
    assert spec.scope == "market"
    assert spec.theme == FeatureTheme.EQUITY_MARKET_TREND
    assert spec.formula_id == "drawdown_from_high_v1"
    assert spec.params.get("window") == 252
    assert not spec.deprecated
    assert name in list_features("market")
    assert name in BASE_MARKET_FEATURE_SET
    assert "drawdown_from_252d_high" in BASE_ASSET_FEATURE_SET
    assert not get_spec("drawdown_from_252d_high").deprecated


def test_aroon_soft_retired_replaced_by_spy_drawdown_in_base_packs() -> None:
    """Base packs drop Aroon, add SPY drawdown; net base count stays flat."""
    assert "aroon_oscillator_20d" not in BASE_ASSET_FEATURE_SET
    assert "spy_drawdown_from_252d_high" in BASE_MARKET_FEATURE_SET

    aroon_spec = get_spec("aroon_oscillator_20d")
    assert aroon_spec.deprecated
    assert aroon_spec.theme == FeatureTheme.DEPRECATED
    assert aroon_spec.scope == "asset"
    assert "aroon_oscillator_20d" not in resolve_features(None)
    assert "aroon_oscillator_20d" in list_features("asset")
    assert callable(aroon_oscillator_20d)

    with pytest.warns(DeprecationWarning, match="deprecated"):
        assert resolve_features(["aroon_oscillator_20d"]) == ["aroon_oscillator_20d"]

    ## Aroon removed from asset pack; SPY drawdown remains in market pack.
    assert len(BASE_ASSET_FEATURE_SET) == 14
    assert "spy_drawdown_from_252d_high" in BASE_MARKET_FEATURE_SET
