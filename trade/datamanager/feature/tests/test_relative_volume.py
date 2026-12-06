"""Tests for shared relative-volume transform and SPY market mirror."""

from __future__ import annotations

import numpy as np
import pandas as pd

from trade.datamanager.feature.catalog import get_spec, list_features
from trade.datamanager.feature.compute.asset.volume import relative_volume_20d
from trade.datamanager.feature.compute.context import FeatureContext
from trade.datamanager.feature.compute.market.spy import spy_relative_volume_20d
from trade.datamanager.feature.compute.specs import BASE_ASSET_FEATURE_SET, BASE_MARKET_FEATURE_SET
from trade.datamanager.feature.compute.transforms import relative_volume
from trade.datamanager.feature.themes import FeatureTheme


def test_relative_volume_matches_hand_formula() -> None:
    """Shared helper equals volume / prior 20d mean with today excluded."""
    idx = pd.bdate_range("2020-01-01", periods=60)
    volume = pd.Series(np.linspace(1_000_000.0, 2_000_000.0, len(idx)), index=idx)
    window = 20

    got = relative_volume(volume, window=window)
    prior_avg = volume.shift(1).rolling(window, min_periods=window).mean()
    expected = (volume / prior_avg).where(prior_avg > 0, np.nan)

    pd.testing.assert_series_equal(got, expected, check_names=False)
    assert got.iloc[:window].isna().all()
    assert got.iloc[window:].notna().all()


def test_asset_and_spy_features_share_transform() -> None:
    """Identical volume inputs yield identical asset and SPY relative-volume series."""
    idx = pd.bdate_range("2020-01-01", periods=80)
    rng = np.random.default_rng(9)
    volume = pd.Series(
        np.exp(rng.normal(14.0, 0.2, size=len(idx))),
        index=idx,
        name="volume",
    )
    close = pd.Series(100.0, index=idx, name="close")
    frame = pd.DataFrame(
        {
            "high": close + 1.0,
            "low": close - 1.0,
            "close": close,
            "volume": volume,
        }
    )
    expected = relative_volume(volume, window=20)

    asset_ctx = FeatureContext(ohlcv=frame)
    market_ctx = FeatureContext(
        closes={"SPY": close},
        market_ohlcs={"SPY": frame},
    )

    asset_out = relative_volume_20d(asset_ctx)
    market_out = spy_relative_volume_20d(market_ctx)

    pd.testing.assert_series_equal(asset_out, expected, check_names=False)
    pd.testing.assert_series_equal(market_out, expected, check_names=False)
    pd.testing.assert_series_equal(asset_out, market_out, check_names=False)


def test_spy_relative_volume_registered_and_in_base_market_pack() -> None:
    """SPY relative volume is market-scoped, themed, and in the starter market pack."""
    name = "spy_relative_volume_20d"
    spec = get_spec(name)
    assert spec.scope == "market"
    assert spec.theme == FeatureTheme.EQUITY_MARKET_VOLATILITY
    assert spec.formula_id == "relative_volume_v1"
    assert spec.params.get("window") == 20
    assert not spec.deprecated
    assert name in list_features("market")
    assert name in BASE_MARKET_FEATURE_SET
    assert "relative_volume_20d" in BASE_ASSET_FEATURE_SET
    assert not get_spec("relative_volume_20d").deprecated
