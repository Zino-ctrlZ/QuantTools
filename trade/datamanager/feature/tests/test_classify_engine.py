"""Tests for hysteresis classify_regime and classifier registry helpers."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from trade.datamanager.feature.classify import (
    CLASSIFIER_SPECS,
    MISSING_STATE,
    DrawdownFromHighRegime,
    VixTermStructureRegime,
    classify_regime,
    get_classifier,
    list_classifiers,
    missing_base_classifiers,
    resolve_classifying_features,
)
from trade.datamanager.feature.classify.registry import regime_series_as_labels
from trade.datamanager.feature.compute.specs import (
    BASE_ASSET_FEATURE_SET,
    BASE_MARKET_FEATURE_SET,
)


def test_classify_regime_plain_thresholds() -> None:
    """Without hysteresis, values land in searchsorted buckets."""
    idx = pd.bdate_range("2020-01-01", periods=6)
    series = pd.Series([-0.25, -0.15, -0.05, 0.05, 0.15, 0.25], index=idx, name="x")
    got = classify_regime(series, boundaries=(-0.20, -0.10, 0.0, 0.10, 0.20))
    assert list(got.to_numpy()) == [1, 2, 3, 4, 5, 6]
    assert got.name == "x_regime"


def test_classify_regime_nan_resets_state() -> None:
    """Non-finite values become -1 and clear hysteresis memory."""
    idx = pd.bdate_range("2020-01-01", periods=4)
    series = pd.Series([0.25, np.nan, 0.25, -0.25], index=idx)
    got = classify_regime(
        series,
        boundaries=(-0.20, -0.10, 0.0, 0.10, 0.20),
        hysteresis=0.02,
    )
    assert list(got.to_numpy()) == [6, MISSING_STATE, 6, 1]


def test_classify_regime_hysteresis_holds_state() -> None:
    """Small moves inside the band do not flip the prior state."""
    idx = pd.bdate_range("2020-01-01", periods=3)
    ## Start in state 4 (0.05), then dip just below 0 without clearing 0.02 band.
    series = pd.Series([0.05, -0.01, -0.03], index=idx)
    got = classify_regime(
        series,
        boundaries=(-0.20, -0.10, 0.0, 0.10, 0.20),
        hysteresis=0.02,
    )
    assert int(got.iloc[0]) == 4
    assert int(got.iloc[1]) == 4
    assert int(got.iloc[2]) == 3


def test_core_classifiers_registered() -> None:
    """Frozen core specs exist and enums use NAN=-1."""
    vix = get_classifier("vix_vs_vix3m")
    assert vix.states is VixTermStructureRegime
    assert int(VixTermStructureRegime.NAN) == MISSING_STATE
    assert vix.regime_name == "vix_vs_vix3m_regime"
    assert vix.hysteresis == 0.02

    dd = get_classifier("drawdown_from_252d_high")
    spy_dd = get_classifier("spy_drawdown_from_252d_high")
    assert dd.states is DrawdownFromHighRegime
    assert dd.boundaries == spy_dd.boundaries
    assert "vix_level" in list_classifiers()
    assert "adx_20d" in CLASSIFIER_SPECS
    assert "kaufman_er_20d" in CLASSIFIER_SPECS


def test_get_classifier_missing_is_informative() -> None:
    """Unknown source feature lists registered names and base gaps."""
    with pytest.raises(KeyError, match="No classifier for feature 'not_a_classifier'"):
        get_classifier("not_a_classifier")
    assert "vix_vs_vix3m" not in missing_base_classifiers()


def test_resolve_classifying_defaults_to_registered_in_pack() -> None:
    """Default pack is BASE ∩ registered; explicit missing still errors."""
    names = resolve_classifying_features(None, pack="base_market")
    assert names
    assert set(names).issubset(set(BASE_MARKET_FEATURE_SET))
    assert set(names).issubset(set(CLASSIFIER_SPECS))
    asset_names = resolve_classifying_features(None, pack="base_asset")
    assert asset_names
    assert set(asset_names).issubset(set(BASE_ASSET_FEATURE_SET))
    with pytest.raises(KeyError, match="No classifier"):
        resolve_classifying_features(["not_a_classifier"], pack="base_all")


def test_base_coverage_complete() -> None:
    """Every BASE feature has a registered classifier."""
    base = set(BASE_ASSET_FEATURE_SET) | set(BASE_MARKET_FEATURE_SET)
    assert missing_base_classifiers() == []
    assert base.issubset(set(CLASSIFIER_SPECS))
    for name in (
        "above_sma_200",
        "spy_above_sma_200",
        "spy_adx_20d",
        "spy_kaufman_er_20d",
        "spy_vol_ratio_20d_vs_126d",
    ):
        assert name in CLASSIFIER_SPECS
        assert get_classifier(name).source_feature == name


def test_true_false_classifier_maps_zero_one() -> None:
    """Boolean above-SMA classifier maps 0→FALSE and 1→TRUE."""
    from trade.datamanager.feature.classify import TrueFalseRegime, classify_regime

    clf = get_classifier("above_sma_200")
    assert clf.states is TrueFalseRegime
    idx = pd.bdate_range("2020-01-01", periods=3)
    series = pd.Series([0, 1, 0], index=idx, name="above_sma_200")
    got = classify_regime(series, clf.boundaries, hysteresis=clf.hysteresis)
    assert list(got.to_numpy()) == [
        TrueFalseRegime.FALSE,
        TrueFalseRegime.TRUE,
        TrueFalseRegime.FALSE,
    ]


def test_regime_series_as_labels() -> None:
    """Integer codes map to DisplayIntEnum members; ints still compare equal."""
    idx = pd.bdate_range("2020-01-01", periods=3)
    series = pd.Series([-1, 1, 6], index=idx, name="vix_vs_vix3m_regime")
    labeled = regime_series_as_labels(series, VixTermStructureRegime)
    assert list(labeled) == [
        VixTermStructureRegime.NAN,
        VixTermStructureRegime.STEEP_CONTANGO,
        VixTermStructureRegime.EXTREME_BACKWARDATION,
    ]
    assert isinstance(labeled.iloc[1], VixTermStructureRegime)
    assert bool((labeled == VixTermStructureRegime.STEEP_CONTANGO).iloc[1])
    assert bool((series == VixTermStructureRegime.STEEP_CONTANGO).iloc[1])
    assert labeled.iloc[1].name == "STEEP_CONTANGO"


def test_display_int_enum_str_repr() -> None:
    """DisplayIntEnum prints names while remaining an int."""
    from trade.datamanager.feature.classify import DisplayIntEnum

    member = VixTermStructureRegime.NORMAL_CONTANGO
    assert isinstance(member, DisplayIntEnum)
    assert isinstance(member, int)
    assert str(member) == "NORMAL_CONTANGO"
    assert repr(member) == "VixTermStructureRegime.NORMAL_CONTANGO"
    assert member == 2
