"""Shared input bag for feature compute functions.

Every market / asset / hybrid feature receives one ``FeatureContext`` and pulls
what it needs. No per-scope handler signatures.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping, Optional

import pandas as pd


@dataclass
class FeatureContext:
    """Inputs available to one feature compute call.

    Two data worlds live here and must not be confused:

    * **Market catalog** — shared symbols (``SPY``, ``VIX``, …) used by market
      and hybrid features. Stored as ``closes`` (close-only Series) and
      ``market_ohlcs`` (full OHLC frames for the same keys). The manager builds
      both from one pull per symbol: ``closes[sym]`` is
      ``market_ohlcs[sym]["close"]`` reindexed to the compute calendar, so they
      always share the same keys and row index when constructed normally.
    * **Asset under study** — optional ``ohlcv`` frame for the ticker passed to
      the manager (asset / hybrid features). Accessed via ``asset_close`` /
      ``asset_col``, never via ``market_ohlc``.

    Attributes:
        closes: Market symbol → close Series on the compute calendar.
        market_ohlcs: Market symbol → OHLC DataFrame on that same calendar
            (open/high/low/close; used when a feature needs range math such as
            ATR). Same keys as ``closes``.
        ivs: IV key → decimal IV Series (``FXI_IV``, ``EEM_IV``, …).
        ohlcv: Optional normalized **asset** OHLCV frame (lowercase columns)
            for the studied ticker; ``None`` for market-only computes.
    """

    closes: Mapping[str, pd.Series] = field(default_factory=dict)
    market_ohlcs: Mapping[str, pd.DataFrame] = field(default_factory=dict)
    ivs: Mapping[str, pd.Series] = field(default_factory=dict)
    ohlcv: Optional[pd.DataFrame] = None

    def close(self, symbol: str) -> pd.Series:
        """Return a market close Series by symbol key."""
        try:
            return self.closes[symbol]
        except KeyError as exc:
            raise KeyError(f"FeatureContext missing close for {symbol!r}") from exc

    def market_ohlc(self, symbol: str) -> pd.DataFrame:
        """Return a market OHLC frame by symbol key (ATR / range features)."""
        try:
            return self.market_ohlcs[symbol]
        except KeyError as exc:
            raise KeyError(f"FeatureContext missing market OHLC for {symbol!r}") from exc

    def iv(self, key: str) -> pd.Series:
        """Return an IV Series by logical key."""
        try:
            return self.ivs[key]
        except KeyError as exc:
            raise KeyError(f"FeatureContext missing IV for {key!r}") from exc

    def asset_close(self) -> pd.Series:
        """Return the studied asset's close column from ``ohlcv``."""
        if self.ohlcv is None or "close" not in self.ohlcv.columns:
            raise ValueError("FeatureContext.ohlcv with a close column is required")
        return self.ohlcv["close"].astype(float)

    def asset_col(self, name: str) -> pd.Series:
        """Return one studied-asset OHLCV column by lowercase name."""
        if self.ohlcv is None:
            raise ValueError("FeatureContext.ohlcv is required")
        if name not in self.ohlcv.columns:
            raise ValueError(f"FeatureContext.ohlcv missing column {name!r}")
        return self.ohlcv[name].astype(float)
