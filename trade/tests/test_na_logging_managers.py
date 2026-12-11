"""Smoke tests for datamanager NA logging on retrieval APIs."""

from __future__ import annotations

import os
from pathlib import Path
from unittest.mock import patch

import pandas as pd
import pytest

from trade.datamanager.market_data import AtIndexResult, TimeseriesData
from trade.datamanager.result import (
    ModelResultPack,
    OptionSpotResult,
    RatesResult,
    SpotResult,
)
from trade.datamanager.utils.logging import MODEL_NA_LOGGER_NAME
from trade.datamanager.utils.na_logging import (
    _normalize_log_value,
    _timeseries_values_at_index,
    log_retrieval_na,
)
from trade.helpers.Logging import get_logger_base_location


def _log_file_path() -> Path:
    """Return the NA logger file path for the current environment."""
    return get_logger_base_location() / f"{MODEL_NA_LOGGER_NAME}_test.log"


def _count_na_log_lines() -> int:
    """Count lines in the NA log file that mention NA detection."""
    path = _log_file_path()
    if not path.exists():
        return 0
    text = path.read_text()
    return sum(1 for line in text.splitlines() if "NA detected" in line)


@pytest.fixture
def na_log_baseline() -> int:
    """Snapshot NA log line count before each test."""
    return _count_na_log_lines()


def _assert_new_na_log(baseline: int, *, label: str) -> None:
    """Assert at least one new NA log entry was written."""
    current = _count_na_log_lines()
    assert current > baseline, f"Expected new NA log for {label}; baseline={baseline}, current={current}"


def test_log_retrieval_na_result_dispatch(na_log_baseline: int) -> None:
    """Result subclasses route through log_result_na."""
    idx = pd.to_datetime(["2024-01-02"])
    result = SpotResult(
        symbol="TEST",
        timeseries=pd.Series([float("nan")], index=idx, name="spot"),
    )
    log_retrieval_na(result, manager="spot", method="synthetic")
    _assert_new_na_log(na_log_baseline, label="Result dispatch")


def test_log_retrieval_na_model_pack_dispatch(na_log_baseline: int) -> None:
    """ModelResultPack routes through log_model_result_pack_na."""
    idx = pd.to_datetime(["2024-01-02"])
    packet = ModelResultPack(
        spot=SpotResult(
            symbol="TEST",
            timeseries=pd.Series([float("nan")], index=idx, name="spot"),
        ),
        undo_adjust=True,
    )
    log_retrieval_na(packet, manager="model", method="synthetic")
    _assert_new_na_log(na_log_baseline, label="ModelResultPack dispatch")


def test_log_retrieval_na_timeseries_duplicate_index_does_not_raise(na_log_baseline: int) -> None:
    """Duplicate-index spot rows do not crash NA snapshot logging at that date."""
    idx = pd.to_datetime(["2026-06-14", "2026-06-15", "2026-06-15"])
    spot = pd.DataFrame({"close": [100.0, 101.0, 102.0]}, index=idx)
    rates_idx = pd.to_datetime(["2026-06-14", "2026-06-15"])
    rates = pd.Series([0.05, float("nan")], index=rates_idx, name="r")
    data = TimeseriesData(
        spot=spot,
        chain_spot=None,
        dividends=None,
        dividend_yield=None,
        split_factor=None,
        rates=rates,
    )
    log_retrieval_na(data, manager="market_timeseries", method="synthetic", symbol="NVDA")
    _assert_new_na_log(na_log_baseline, label="TimeseriesData duplicate index")


def test_normalize_log_value_duplicate_column_series() -> None:
    """A Series from duplicate column labels unwraps to the last cell."""
    value = pd.Series([float("nan"), 214.95], index=["open", "open"])
    assert _normalize_log_value(value) == 214.95


def test_log_retrieval_na_duplicate_columns_does_not_raise(na_log_baseline: int) -> None:
    """OHLC+quote duplicate column names must not crash option-spot NA logging."""
    idx = pd.to_datetime(["2020-02-04"])
    ts = pd.DataFrame(
        [[float("nan"), 214.95, 8.0, 214.95]],
        index=idx,
        columns=["open", "open", "bid_size", "midpoint"],
    )
    result = OptionSpotResult(symbol="TSLA", timeseries=ts)
    log_retrieval_na(result, manager="option_spot", method="hist")
    _assert_new_na_log(na_log_baseline, label="OptionSpot duplicate columns")
    snapshot = _timeseries_values_at_index(ts, idx[0])
    assert snapshot is not None
    assert snapshot["open"] is None
    assert snapshot["open#2"] == 214.95
    assert snapshot["midpoint"] == 214.95


def test_log_retrieval_na_swallows_snapshot_errors() -> None:
    """Snapshot failures are logged instead of raising into the retrieval path."""
    idx = pd.to_datetime(["2024-01-02"])
    result = SpotResult(
        symbol="TEST",
        timeseries=pd.Series([float("nan")], index=idx, name="spot"),
    )
    with patch(
        "trade.datamanager.utils.na_logging._log_na_snapshots",
        side_effect=RuntimeError("snapshot boom"),
    ):
        log_retrieval_na(result, manager="spot", method="synthetic")


def test_log_retrieval_na_timeseries_data_dispatch(na_log_baseline: int) -> None:
    """TimeseriesData routes through log_timeseries_data_na."""
    idx = pd.to_datetime(["2024-01-02"])
    data = TimeseriesData(
        spot=pd.DataFrame({"close": [float("nan")]}, index=idx),
        chain_spot=None,
        dividends=None,
        dividend_yield=None,
        split_factor=None,
    )
    log_retrieval_na(data, manager="market_timeseries", method="synthetic", symbol="TEST")
    _assert_new_na_log(na_log_baseline, label="TimeseriesData dispatch")


def test_log_retrieval_na_at_index_dispatch(na_log_baseline: int) -> None:
    """AtIndexResult routes through log_at_index_result_na."""
    result = AtIndexResult(
        sym="TEST",
        date="2024-01-02",
        spot=pd.Series({"close": float("nan")}),
        chain_spot=pd.Series({"close": 100.0}),
        dividends=0.0,
        dividend_yield=0.0,
        split_factor=1.0,
        rates=float("nan"),
    )
    log_retrieval_na(result, manager="market_timeseries", method="synthetic")
    _assert_new_na_log(na_log_baseline, label="AtIndexResult dispatch")


def test_at_index_rates_nan_placeholder_not_logged(na_log_baseline: int) -> None:
    """Placeholder rates=np.nan from get_at_index should not trigger NA logging."""
    result = AtIndexResult(
        sym="TEST",
        date="2024-01-02",
        spot=pd.Series({"close": 100.0}),
        chain_spot=pd.Series({"close": 100.0}),
        dividends=0.0,
        dividend_yield=0.0,
        split_factor=1.0,
        rates=float("nan"),
    )
    log_retrieval_na(result, manager="market_timeseries", method="get_at_index")
    assert _count_na_log_lines() == na_log_baseline


def test_log_retrieval_na_series_dispatch(na_log_baseline: int) -> None:
    """Raw Series routes through log_pandas_series_na."""
    idx = pd.to_datetime(["2024-01-02"])
    series = pd.Series([float("nan")], index=idx, name="div_yield")
    log_retrieval_na(series, manager="dividend", method="synthetic")
    _assert_new_na_log(na_log_baseline, label="Series dispatch")


def test_log_retrieval_na_scalar_dispatch(na_log_baseline: int) -> None:
    """Scalar NA routes through log_scalar_na."""
    log_retrieval_na(float("nan"), manager="market_timeseries", method="synthetic")
    _assert_new_na_log(na_log_baseline, label="Scalar dispatch")


def test_log_includes_thetadata_use_v3(na_log_baseline: int) -> None:
    """NA snapshots include THETADATA_USE_V3 from the environment."""
    os.environ["THETADATA_USE_V3"] = "true"
    idx = pd.to_datetime(["2024-01-02"])
    result = RatesResult(timeseries=pd.Series([float("nan")], index=idx, name="r"))
    log_retrieval_na(result, manager="rates", method="env_check")
    _assert_new_na_log(na_log_baseline, label="environment context")
    assert "'thetadata_use_v3': 'true'" in _log_file_path().read_text()


def test_clean_result_does_not_log(na_log_baseline: int) -> None:
    """Clean results should not append NA log entries."""
    idx = pd.to_datetime(["2024-01-02"])
    result = RatesResult(timeseries=pd.Series([0.05], index=idx, name="r"))
    log_retrieval_na(result, manager="rates", method="clean_control")
    assert _count_na_log_lines() == na_log_baseline
