"""Tests for raw and vol-adjusted relative momentum transforms and catalog."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from trade.datamanager.feature.catalog import get_spec, list_features, resolve_features
from trade.datamanager.feature.compute.specs import BASE_ASSET_FEATURE_SET, BASE_MARKET_FEATURE_SET
from trade.datamanager.feature.compute.transforms import (
    annualized_realized_vol,
    close_vs_sma_vol_adj,
    down_day_fraction,
    relative_momentum,
    vol_adjusted_relative_momentum,
    vol_adjusted_return,
)
from trade.datamanager.feature.themes import FeatureTheme


def _price_path(start: float, shocks: np.ndarray) -> pd.Series:
    """Build a close series from additive shocks on a business-day index."""
    idx = pd.bdate_range("2020-01-01", periods=len(shocks))
    return pd.Series(start + np.cumsum(shocks), index=idx, name="close")


def test_vol_adjusted_relative_momentum_matches_hand_formula() -> None:
    """Vol-adj equals raw relative momentum over relative-return vol * sqrt(h)."""
    rng = np.random.default_rng(0)
    n = 120
    num = _price_path(100.0, rng.normal(0.05, 1.0, size=n))
    den = _price_path(100.0, rng.normal(0.02, 0.8, size=n))
    horizon, vol_window = 20, 60

    got = vol_adjusted_relative_momentum(num, den, horizon=horizon, vol_window=vol_window)
    raw = relative_momentum(num, den, horizon)
    daily_rel = num.pct_change() - den.pct_change()
    vol = daily_rel.rolling(vol_window).std() * np.sqrt(horizon)
    expected = raw / vol.replace(0, np.nan)

    pd.testing.assert_series_equal(got, expected, check_names=False)
    assert got.iloc[: max(horizon, vol_window) - 1].isna().all()


def test_vol_adjusted_relative_momentum_zero_vol_is_nan() -> None:
    """Constant relative path yields NaN after vol window fills."""
    idx = pd.bdate_range("2020-01-01", periods=80)
    ## Identical closes → zero daily relative returns → zero rolling vol.
    num = pd.Series(np.linspace(100.0, 120.0, len(idx)), index=idx)
    den = num.copy()
    out = vol_adjusted_relative_momentum(num, den, horizon=20, vol_window=60)
    assert out.iloc[60:].isna().all()


def test_vol_adjusted_relative_momentum_no_lookahead() -> None:
    """Truncating the series at t does not change the value at t."""
    rng = np.random.default_rng(1)
    n = 100
    num = _price_path(50.0, rng.normal(0, 1.0, size=n))
    den = _price_path(50.0, rng.normal(0, 1.0, size=n))
    full = vol_adjusted_relative_momentum(num, den, horizon=20, vol_window=60)
    t = 75
    truncated = vol_adjusted_relative_momentum(
        num.iloc[: t + 1], den.iloc[: t + 1], horizon=20, vol_window=60
    )
    assert np.isclose(full.iloc[t], truncated.iloc[t], equal_nan=True)


def test_vol_adj_features_registered_with_metadata() -> None:
    """Primary vol-adj names are market-scoped with expected formula_id."""
    name = "iwm_spy_relative_momentum_vol_adj_20d"
    spec = get_spec(name)
    assert spec.scope == "market"
    assert spec.theme == FeatureTheme.EQUITY_MARKET_ROTATION_MOMENTUM
    assert spec.formula_id == "relative_momentum_vol_adj_v1"
    assert spec.params.get("horizon") == 20
    assert spec.params.get("vol_window") == 60
    assert not spec.deprecated
    assert name in list_features("market")


def test_raw_relative_momentum_soft_retired_but_still_resolvable() -> None:
    """Raw names stay registered under deprecated for strategy consumers."""
    name = "iwm_spy_relative_momentum_20d"
    spec = get_spec(name)
    assert spec.deprecated
    assert spec.theme == FeatureTheme.DEPRECATED
    assert name not in resolve_features(None)
    with pytest.warns(DeprecationWarning, match="deprecated"):
        assert resolve_features([name]) == [name]


def test_base_market_pack_uses_vol_adj_not_raw() -> None:
    """Starter pack lists vol-adj momentum and omits raw relative momentum."""
    assert "iwm_spy_relative_momentum_vol_adj_20d" in BASE_MARKET_FEATURE_SET
    assert "xly_xlp_relative_momentum_vol_adj_20d" in BASE_MARKET_FEATURE_SET
    assert "gld_spy_relative_momentum_vol_adj_20d" in BASE_MARKET_FEATURE_SET
    for name in BASE_MARKET_FEATURE_SET:
        if "relative_momentum" in name:
            assert "vol_adj" in name
            assert not get_spec(name).deprecated


def test_asset_spy_vol_adj_registered_and_replaces_raw() -> None:
    """Asset vs SPY vol-adj is primary; raw 60d relative return is soft-retired."""
    name = "asset_spy_relative_momentum_vol_adj_20d"
    spec = get_spec(name)
    assert spec.scope == "asset"
    assert spec.theme == FeatureTheme.ASSET_RELATIVE_STRENGTH
    assert spec.formula_id == "relative_momentum_vol_adj_v1"
    assert spec.params.get("horizon") == 20
    assert spec.params.get("vol_window") == 60
    assert not spec.deprecated
    assert name in list_features("asset")
    assert name in BASE_ASSET_FEATURE_SET

    retired = "asset_vs_spy_ret_60d"
    retired_spec = get_spec(retired)
    assert retired_spec.deprecated
    assert retired_spec.theme == FeatureTheme.DEPRECATED
    assert retired not in BASE_ASSET_FEATURE_SET
    assert retired not in resolve_features(None)
    with pytest.warns(DeprecationWarning, match="deprecated"):
        assert resolve_features([retired]) == [retired]


def test_vol_adjusted_return_matches_hand_formula() -> None:
    """Vol-adj return equals horizon return over daily-return vol * sqrt(h)."""
    rng = np.random.default_rng(2)
    close = _price_path(100.0, rng.normal(0.05, 1.0, size=120))
    horizon, vol_window = 20, 60

    got = vol_adjusted_return(close, horizon=horizon, vol_window=vol_window)
    ret = close.pct_change(horizon)
    vol = close.pct_change().rolling(vol_window).std() * np.sqrt(horizon)
    expected = ret / vol.replace(0, np.nan)

    pd.testing.assert_series_equal(got, expected, check_names=False)


def test_ret_vol_adj_features_in_base_packs_raw_kept() -> None:
    """Base packs use vol-adj 20d returns; raw ret_20d family stays registered."""
    assert "ret_vol_adj_20d" in BASE_ASSET_FEATURE_SET
    assert "ret_20d" not in BASE_ASSET_FEATURE_SET
    assert not get_spec("ret_20d").deprecated
    assert get_spec("ret_vol_adj_20d").formula_id == "return_vol_adj_v1"
    assert get_spec("ret_vol_adj_20d").params.get("vol_window") == 60

    assert "spy_ret_vol_adj_20d" in BASE_MARKET_FEATURE_SET
    assert "spy_ret_20d" not in BASE_MARKET_FEATURE_SET
    assert not get_spec("spy_ret_20d").deprecated

    assert "uup_ret_vol_adj_20d" in BASE_MARKET_FEATURE_SET
    assert "uup_ret_20d" not in BASE_MARKET_FEATURE_SET
    assert not get_spec("uup_ret_20d").deprecated


def test_down_day_fraction_excludes_nan_returns() -> None:
    """NaN returns stay NaN in the mask so rolling.mean does not treat them as up days."""
    idx = pd.bdate_range("2020-01-01", periods=12)
    ## Flat path with one missing close: pct_change is NaN on that bar and the next.
    close = pd.Series(
        [100.0, 101.0, 100.0, np.nan, 99.0, 98.0, 99.0, 98.0, 97.0, 96.0, 95.0, 94.0],
        index=idx,
    )
    out = down_day_fraction(close, window=5)
    returns = close.pct_change(fill_method=None)
    down = (returns < 0).astype(float).where(returns.notna())
    expected = down.rolling(5).mean()
    pd.testing.assert_series_equal(out, expected, check_names=False)
    ## Gap bar itself must not contribute a False/0 "up" observation.
    assert np.isnan(down.loc[idx[3]])


def test_down_day_and_spy_sma_in_base_packs() -> None:
    """Starter packs include down-day fraction and vol-adj close-vs-SMA."""
    assert "down_day_frac_10d" in BASE_ASSET_FEATURE_SET
    assert get_spec("down_day_frac_10d").formula_id == "asset_down_day_frac_v2"

    assert "spy_down_day_frac_10d" in BASE_MARKET_FEATURE_SET
    assert get_spec("spy_down_day_frac_10d").formula_id == "down_day_frac_v2"


def test_close_vs_sma_vol_adj_matches_hand_formula() -> None:
    """Vol-adj close-vs-SMA equals raw distance over annualized 126d vol."""
    rng = np.random.default_rng(3)
    close = _price_path(100.0, rng.normal(0.05, 1.0, size=300))
    got = close_vs_sma_vol_adj(close, sma_window=200, vol_window=126)
    raw = close / close.rolling(200).mean() - 1.0
    vol = annualized_realized_vol(close, 126)
    expected = raw / vol.replace(0, np.nan)
    pd.testing.assert_series_equal(got, expected, check_names=False)


def test_close_vs_sma_vol_adj_in_base_packs_raw_kept() -> None:
    """Base packs use vol-adj close-vs-SMA; raw names stay registered."""
    assert "close_vs_sma_vol_adj_200" in BASE_ASSET_FEATURE_SET
    assert "close_vs_sma_200" not in BASE_ASSET_FEATURE_SET
    assert not get_spec("close_vs_sma_200").deprecated
    assert get_spec("close_vs_sma_vol_adj_200").formula_id == "asset_close_vs_sma_vol_adj_v1"
    assert get_spec("close_vs_sma_vol_adj_200").params.get("vol_window") == 126

    assert "spy_close_vs_sma_vol_adj_200" in BASE_MARKET_FEATURE_SET
    assert "spy_close_vs_sma_200" not in BASE_MARKET_FEATURE_SET
    assert not get_spec("spy_close_vs_sma_200").deprecated
    assert get_spec("spy_close_vs_sma_vol_adj_200").params.get("vol_window") == 126

    assert "uup_close_vs_sma_vol_adj_200" in BASE_MARKET_FEATURE_SET
    assert "uup_close_vs_sma_200" not in BASE_MARKET_FEATURE_SET
    assert not get_spec("uup_close_vs_sma_200").deprecated
