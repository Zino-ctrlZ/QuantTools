"""Abstract and concrete sources for run-owned equity market data.

Comment density: orchestration

``MarketDataSource`` is an ABC. Tests use ``ScriptedMarketDataSource`` (hand-built
prices in memory, no network). Production runs use ``EquityTimeseriesSource``
over one ``MarketTimeseries`` for the window. Exact-date misses return None;
nothing carries the last price forward.

Core Classes:
    MarketDataSource: Abstract close and split-factor lookups by ticker and date.
    ScriptedMarketDataSource: In-memory frames for harnesses.
    EquityTimeseriesSource: Lazy adapter over the data manager.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Dict, Iterable, Mapping, MutableMapping, Optional, Set, Tuple

import pandas as pd

from trade.backtester_._strategy import StrategyBase
from trade.backtester_.event_driven.enums import EquityPriceSeries
from trade.backtester_.event_driven.ids import StrategyKey
from trade.datamanager.market_data import MarketTimeseries
from trade.helpers.Logging import setup_logger
from trade.helpers.helper import to_datetime

logger = setup_logger(__name__)


class MarketDataSource(ABC):
    """Abstract provider of equity closes and split factors by ticker and date."""

    @abstractmethod
    def close(
        self,
        ticker: str,
        date: pd.Timestamp,
        *,
        series: EquityPriceSeries,
    ) -> Optional[float]:
        """Return the close for ``ticker`` on ``date`` from ``series``, or None.

        Args:
            ticker: Equity ticker.
            date: Exact session date (no carry-forward).
            series: Which close family to read.

        Returns:
            Close price, or None when that exact date is missing.
        """

    @abstractmethod
    def split_factor(self, ticker: str, date: pd.Timestamp) -> Optional[float]:
        """Return the cumulative split factor for ``ticker`` on ``date``, or None.

        Args:
            ticker: Equity ticker.
            date: Exact session date (no carry-forward).

        Returns:
            Split factor, or None when that exact date is missing.
        """


class ScriptedMarketDataSource(MarketDataSource):
    """In-memory source for tests. Records which tickers were asked for.

    Frames are keyed by upper-case ticker. Each frame needs a DatetimeIndex and
    columns ``chain_spot`` and/or ``spot`` (close levels) plus optional
    ``split_factor``. A missing column for the requested series returns None.
    """

    def __init__(
        self,
        frames: Mapping[str, pd.DataFrame],
    ) -> None:
        """Store a copy of each ticker frame and start an empty touch log.

        Args:
            frames: Ticker → DataFrame with pricing columns on a DatetimeIndex.
        """
        self._frames: Dict[str, pd.DataFrame] = {
            str(ticker).upper(): frame.copy() for ticker, frame in frames.items()
        }
        for frame in self._frames.values():
            frame.index = pd.DatetimeIndex(pd.to_datetime(frame.index)).normalize()
        self.touched_tickers: Set[str] = set()

    @classmethod
    def from_strategies(
        cls,
        strategies: Mapping[StrategyKey, StrategyBase] | Iterable[StrategyBase],
    ) -> "ScriptedMarketDataSource":
        """Build a source whose chain_spot and spot both copy strategy closes.

        Used by harness tests so A–G stay unchanged when fills leave strategy
        bars: the numbers match the old strategy-bar fill path.

        Args:
            strategies: Keyed map or iterable of strategy instances.

        Returns:
            Scripted source with matching ``chain_spot`` and ``spot`` columns.
        """
        if isinstance(strategies, Mapping):
            items = list(strategies.values())
        else:
            items = list(strategies)
        frames: Dict[str, pd.DataFrame] = {}
        for strategy in items:
            ticker = str(strategy.ticker).upper()
            index = pd.DatetimeIndex(pd.to_datetime(strategy._index)).normalize()
            closes = [float(strategy._close[i]) for i in range(len(index))]
            frames[ticker] = pd.DataFrame(
                {
                    "chain_spot": closes,
                    "spot": closes,
                    "split_factor": [1.0] * len(index),
                },
                index=index,
            )
        return cls(frames)

    def close(
        self,
        ticker: str,
        date: pd.Timestamp,
        *,
        series: EquityPriceSeries,
    ) -> Optional[float]:
        """Return a scripted close or None when the date or column is missing."""
        key = str(ticker).upper()
        self.touched_tickers.add(key)
        frame = self._frames.get(key)
        if frame is None:
            return None
        column = (
            "chain_spot"
            if series is EquityPriceSeries.CHAIN_SPOT
            else "spot"
        )
        if column not in frame.columns:
            return None
        ts = pd.Timestamp(to_datetime(date)).normalize()
        if ts not in frame.index:
            return None
        value = frame.loc[ts, column]
        if pd.isna(value):
            return None
        return float(value)

    def split_factor(self, ticker: str, date: pd.Timestamp) -> Optional[float]:
        """Return a scripted split factor or None when missing."""
        key = str(ticker).upper()
        self.touched_tickers.add(key)
        frame = self._frames.get(key)
        if frame is None or "split_factor" not in frame.columns:
            return None
        ts = pd.Timestamp(to_datetime(date)).normalize()
        if ts not in frame.index:
            return None
        value = frame.loc[ts, "split_factor"]
        if pd.isna(value):
            return None
        return float(value)


class EquityTimeseriesSource(MarketDataSource):
    """Lazy ``MarketTimeseries`` adapter with exact-date lookups.

    The first request for a ticker loads spot, chain_spot, and split_factor into a
    process-local cache owned by this source instance. Point lookups use
    ``RAISE_ERROR`` semantics: a missing exact date becomes None rather than
    yesterday's close.
    """

    def __init__(
        self,
        market_timeseries: Optional[MarketTimeseries] = None,
        *,
        start: Optional[str] = None,
        end: Optional[str] = None,
    ) -> None:
        """Attach a ``MarketTimeseries`` (or build one for the optional window).

        Args:
            market_timeseries: Existing loader; None builds a fresh instance.
            start: Optional default start passed into ``MarketTimeseries``.
            end: Optional default end passed into ``MarketTimeseries``.
        """
        kwargs = {}
        if start is not None:
            kwargs["_start"] = start
        if end is not None:
            kwargs["_end"] = end
        self._mts = market_timeseries if market_timeseries is not None else MarketTimeseries(**kwargs)
        ## ticker -> (spot close series, chain_spot close series, split_factor series)
        self._cache: MutableMapping[str, Tuple[pd.Series, pd.Series, pd.Series]] = {}
        self.touched_tickers: Set[str] = set()

    def _load(self, ticker: str) -> Tuple[pd.Series, pd.Series, pd.Series]:
        """Load and cache the three series for ``ticker``.

        Args:
            ticker: Upper-case equity ticker.

        Returns:
            Tuple of (spot close, chain_spot close, split_factor) series.
        """
        if ticker in self._cache:
            return self._cache[ticker]
        logger.info("EquityTimeseriesSource loading ticker=%s", ticker)
        spot_ts = self._mts._get_spot_timeseries(ticker)
        chain_ts = self._mts._get_chain_spot_timeseries(ticker)
        split_ts = self._mts._get_split_factor_timeseries(ticker)
        spot_close = spot_ts["close"] if isinstance(spot_ts, pd.DataFrame) else spot_ts
        if isinstance(chain_ts, pd.DataFrame):
            chain_close = chain_ts["close"] if "close" in chain_ts.columns else chain_ts.iloc[:, 0]
        else:
            chain_close = chain_ts
        spot_close = pd.Series(spot_close).copy()
        chain_close = pd.Series(chain_close).copy()
        split_series = pd.Series(split_ts).copy()
        spot_close.index = pd.DatetimeIndex(pd.to_datetime(spot_close.index)).normalize()
        chain_close.index = pd.DatetimeIndex(pd.to_datetime(chain_close.index)).normalize()
        split_series.index = pd.DatetimeIndex(pd.to_datetime(split_series.index)).normalize()
        self._cache[ticker] = (spot_close, chain_close, split_series)
        return self._cache[ticker]

    @staticmethod
    def _at_date(series: pd.Series, date: pd.Timestamp) -> Optional[float]:
        """Exact-date lookup with no carry-forward.

        Args:
            series: Price or factor series.
            date: Session date.

        Returns:
            Float value or None when the date is absent or NaN.
        """
        ts = pd.Timestamp(to_datetime(date)).normalize()
        if ts not in series.index:
            return None
        value = series.loc[ts]
        if isinstance(value, pd.Series):
            value = value.iloc[0]
        if pd.isna(value):
            return None
        return float(value)

    def close(
        self,
        ticker: str,
        date: pd.Timestamp,
        *,
        series: EquityPriceSeries,
    ) -> Optional[float]:
        """Return spot or chain_spot close for an exact date."""
        key = str(ticker).upper()
        self.touched_tickers.add(key)
        try:
            spot_close, chain_close, _split = self._load(key)
        except Exception as exc:  # noqa: BLE001 — missing ticker becomes None for the run
            logger.warning(
                "EquityTimeseriesSource close load failed ticker=%s error=%s",
                key,
                exc,
            )
            return None
        chosen = (
            chain_close
            if series is EquityPriceSeries.CHAIN_SPOT
            else spot_close
        )
        return self._at_date(chosen, date)

    def split_factor(self, ticker: str, date: pd.Timestamp) -> Optional[float]:
        """Return split factor for an exact date."""
        key = str(ticker).upper()
        self.touched_tickers.add(key)
        try:
            _spot, _chain, split_series = self._load(key)
        except Exception as exc:  # noqa: BLE001 — missing ticker becomes None for the run
            logger.warning(
                "EquityTimeseriesSource split_factor load failed ticker=%s error=%s",
                key,
                exc,
            )
            return None
        return self._at_date(split_series, date)
