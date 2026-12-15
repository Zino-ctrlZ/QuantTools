"""Regression tests for split-factor load when the equity frame is missing.

Split factor is a column on the equity frame cached as chain_spot. A ticker with no
chain-spot data (for example a fake test symbol) has no split factor to return. The
loader must raise ``YFinanceEmptyData`` with a clear message instead of indexing into
``None`` or inventing a placeholder series.
"""

from __future__ import annotations

import pandas as pd
import pytest

from trade.datamanager.market_data import MarketTimeseries
from trade.helpers.helper import YFinanceEmptyData


def test_missing_chain_spot_raises_clear_error(monkeypatch: pytest.MonkeyPatch) -> None:
    """A missing chain-spot frame raises ``YFinanceEmptyData`` and does not return a fake series."""
    mts = MarketTimeseries(_start="2024-01-02", _end="2024-01-10")
    monkeypatch.setattr(mts, "_load_chain_spot_into_cache", lambda *args, **kwargs: None)

    with pytest.raises(YFinanceEmptyData, match="chain_spot data is missing"):
        mts._load_split_factor_into_cache("TEST", "2024-01-02")


def test_chain_spot_without_split_factor_column_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    """A chain-spot frame that lacks the split_factor column raises the same clear error."""
    mts = MarketTimeseries(_start="2024-01-02", _end="2024-01-10")
    frame = pd.DataFrame(
        {"close": [100.0]},
        index=pd.to_datetime(["2024-01-02"]),
    )
    monkeypatch.setattr(mts, "_load_chain_spot_into_cache", lambda *args, **kwargs: frame)

    with pytest.raises(YFinanceEmptyData, match="no split_factor column"):
        mts._load_split_factor_into_cache("TEST", "2024-01-02")
