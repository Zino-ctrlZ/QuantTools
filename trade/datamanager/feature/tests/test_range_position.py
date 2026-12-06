"""Tests for shared range-position transform and SPY market mirror."""

from __future__ import annotations

import numpy as np
import pandas as pd

from trade.datamanager.feature.catalog import get_spec, list_features
from trade.datamanager.feature.compute.asset.range_ import range_position_20d
from trade.datamanager.feature.compute.context import FeatureContext
from trade.datamanager.feature.compute.market.spy import spy_range_position_20d
from trade.datamanager.feature.compute.specs import BASE_ASSET_FEATURE_SET, BASE_MARKET_FEATURE_SET
from trade.datamanager.feature.compute.transforms import range_position
from trade.datamanager.feature.themes import FeatureTheme


def _ohlc_from_closes(close: pd.Series, width: float = 1.0) -> pd.DataFrame:
    """Build a simple OHLC frame with constant intraday width around close."""
    return pd.DataFrame(
        {
            "high": close + width,
            "low": close - width,
            "close": close,
        },
        index=close.index,
    )


def test_range_position_matches_hand_formula() -> None:
    """Shared helper equals (close - low) / (high - low) over 20d warm-up."""
    idx = pd.bdate_range("2020-01-01", periods=80)
    close = pd.Series(np.linspace(100.0, 120.0, len(idx)), index=idx, name="close")
    high = close + 2.0
    low = close - 3.0
    window = 20

    got = range_position(high, low, close, window=window)
    highest = high.rolling(window, min_periods=window).max()
    lowest = low.rolling(window, min_periods=window).min()
    width = highest - lowest
    expected = (close - lowest) / width
    expected = expected.where(width > 0, np.nan)

    pd.testing.assert_series_equal(got, expected, check_names=False)
    assert got.iloc[: window - 1].isna().all()
    assert got.iloc[window - 1 :].notna().all()


def test_asset_and_spy_features_share_transform() -> None:
    """Identical OHLC inputs yield identical asset and SPY range-position series."""
    idx = pd.bdate_range("2020-01-01", periods=100)
    rng = np.random.default_rng(5)
    close = pd.Series(100.0 * np.cumprod(1.0 + rng.normal(0.0, 0.01, size=len(idx))), index=idx)
    frame = _ohlc_from_closes(close, width=1.5)
    expected = range_position(frame["high"], frame["low"], frame["close"], window=20)

    asset_ctx = FeatureContext(ohlcv=frame)
    market_ctx = FeatureContext(
        closes={"SPY": frame["close"]},
        market_ohlcs={"SPY": frame},
    )

    asset_out = range_position_20d(asset_ctx)
    market_out = spy_range_position_20d(market_ctx)

    pd.testing.assert_series_equal(asset_out, expected, check_names=False)
    pd.testing.assert_series_equal(market_out, expected, check_names=False)
    pd.testing.assert_series_equal(asset_out, market_out, check_names=False)


def test_spy_range_position_registered_and_in_base_market_pack() -> None:
    """SPY range position is market-scoped, themed, and in the starter market pack."""
    name = "spy_range_position_20d"
    spec = get_spec(name)
    assert spec.scope == "market"
    assert spec.theme == FeatureTheme.EQUITY_MARKET_TREND
    assert spec.formula_id == "range_position_v1"
    assert spec.params.get("window") == 20
    assert not spec.deprecated
    assert name in list_features("market")
    assert name in BASE_MARKET_FEATURE_SET
    assert "range_position_20d" in BASE_ASSET_FEATURE_SET
    assert not get_spec("range_position_20d").deprecated
