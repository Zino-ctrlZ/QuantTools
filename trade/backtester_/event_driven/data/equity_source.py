"""Abstract and concrete sources for run-owned equity market data.

Comment density: orchestration

``EquityMarketDataSource`` extends ``BaseMarketDataSource`` (shared ``load`` /
``get_at_time`` / ``close``) and adds equity-only ``split_factor``. Keys stay
**tickers**. Tests use ``ScriptedEquityMarketDataSource``; production uses
``EquityTimeseriesSource``. Exact-date misses return None.

Core Classes:
    EquityMarketDataSource: Equity key narrowing + split-factor abstract.
    ScriptedEquityMarketDataSource: In-memory frames for harnesses.
    EquityTimeseriesSource: Lazy adapter over the data manager.
"""

from __future__ import annotations

from abc import abstractmethod
from typing import Dict, Iterable, Mapping, MutableMapping, Optional, Set, Tuple

import pandas as pd

from trade.backtester_._strategy import StrategyBase
from trade.backtester_.event_driven.data.base import BaseMarketDataSource
from trade.backtester_.event_driven.data.cache import EQUITY_TIMESERIES, get_registry
from trade.backtester_.event_driven.dataclasses.timeseries import AtTimeEquity
from trade.backtester_.event_driven.enums import EquityPriceSeries
from trade.backtester_.event_driven.ids import StrategyKey, TradeID
from trade.datamanager.market_data import MarketTimeseries
from trade.helpers.Logging import setup_logger
from trade.helpers.helper import to_datetime

logger = setup_logger(__name__)


class EquityMarketDataSource(BaseMarketDataSource):
    """Equity source: ticker keys, shared session APIs, plus split factors."""

    @abstractmethod
    def load(self, ticker: str) -> bool:
        """Ensure the equity dataset for ``ticker`` is available on this source.

        First call for a ticker materializes the run-owned series/frame. Later
        calls are cache hits. Session lookups must call ``load`` before reading.

        Args:
            ticker: Equity ticker.

        Returns:
            True when ticker data is available (may still miss a given date);
            False when the ticker cannot be loaded.
        """

    def get_at_time(self, ticker: str, date: pd.Timestamp) -> Optional[AtTimeEquity]:
        """Assemble ``AtTimeEquity`` from spot and chain_spot closes.

        ``close`` on the snapshot prefers spot when present, else chain_spot.
        ``BacktestMarketData`` may still rebuild with the run ``price_series``.

        Args:
            ticker: Equity ticker.
            date: Exact session date (no carry-forward).

        Returns:
            Frozen equity snapshot, or None when both close families miss.
        """
        key = str(ticker).upper()
        session = pd.Timestamp(to_datetime(date)).normalize()
        spot = self.close(key, session, series=EquityPriceSeries.SPOT)
        chain_spot = self.close(key, session, series=EquityPriceSeries.CHAIN_SPOT)
        if spot is None and chain_spot is None:
            return None
        if spot is not None:
            run_close = float(spot)
            price_series = EquityPriceSeries.SPOT
        else:
            run_close = float(chain_spot)
            price_series = EquityPriceSeries.CHAIN_SPOT
        return AtTimeEquity(
            trade_id=TradeID.for_equity(key),
            date=session,
            close=run_close,
            use_price="close",
            price_series=price_series,
            spot=None if spot is None else float(spot),
            chain_spot=None if chain_spot is None else float(chain_spot),
        )

    @abstractmethod
    def close(
        self,
        ticker: str,
        date: pd.Timestamp,
        *,
        series: EquityPriceSeries = EquityPriceSeries.SPOT,
    ) -> Optional[float]:
        """Return the close for ``ticker`` on ``date`` from ``series``, or None.

        ``series`` defaults to spot so the shared base ``close(key, date)``
        contract stays callable; ``BacktestMarketData`` always passes the run
        series explicitly.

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


class ScriptedEquityMarketDataSource(EquityMarketDataSource):
    """In-memory source for tests. Records which tickers were asked for.

    Frames are keyed by upper-case ticker. Each frame needs a DatetimeIndex and
    columns ``chain_spot`` and/or ``spot`` (close levels) plus optional
    ``split_factor``. A missing column for the requested series returns None.
    ``load`` marks a ticker ready once; ``close`` / ``split_factor`` call it first.
    """

    def __init__(
        self,
        frames: Mapping[str, pd.DataFrame],
    ) -> None:
        """Store a copy of each ticker frame and start an empty touch log.

        Args:
            frames: Ticker → DataFrame with pricing columns on a DatetimeIndex.
        """
        self._frames: Dict[str, pd.DataFrame] = {str(ticker).upper(): frame.copy() for ticker, frame in frames.items()}
        for frame in self._frames.values():
            frame.index = pd.DatetimeIndex(pd.to_datetime(frame.index)).normalize()
        self._loaded: Set[str] = set()
        self.load_count: int = 0
        self.touched_tickers: Set[str] = set()

    @classmethod
    def from_strategies(
        cls,
        strategies: Mapping[StrategyKey, StrategyBase] | Iterable[StrategyBase],
    ) -> "ScriptedEquityMarketDataSource":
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

    def load(self, ticker: str) -> bool:
        """Mark the ticker frame ready; count only the first ensure per ticker."""
        key = str(ticker).upper()
        self.touched_tickers.add(key)
        if key in self._loaded:
            return key in self._frames
        self._loaded.add(key)
        self.load_count += 1
        available = key in self._frames
        logger.debug(
            "ScriptedEquityMarketDataSource.load ticker=%s available=%s",
            key,
            available,
        )
        return available

    def close(
        self,
        ticker: str,
        date: pd.Timestamp,
        *,
        series: EquityPriceSeries = EquityPriceSeries.SPOT,
    ) -> Optional[float]:
        """Return a scripted close or None when the date or column is missing."""
        key = str(ticker).upper()
        if not self.load(key):
            return None
        frame = self._frames.get(key)
        if frame is None:
            return None
        column = "chain_spot" if series is EquityPriceSeries.CHAIN_SPOT else "spot"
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
        if not self.load(key):
            return None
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


class EquityTimeseriesSource(EquityMarketDataSource):
    """Lazy ``MarketTimeseries`` adapter with exact-date lookups.

    ``load(ticker)`` pulls spot, chain_spot, and split_factor into the shared
    registry ``equity_timeseries`` cache (memory by default). Point lookups
    use exact-date semantics: a missing date becomes None rather than
    yesterday's close.
    """

    def __init__(
        self,
        market_timeseries: Optional[MarketTimeseries] = None,
        *,
        start: Optional[str] = None,
        end: Optional[str] = None,
        series_cache: Optional[MutableMapping[str, Tuple[pd.Series, pd.Series, pd.Series]]] = None,
    ) -> None:
        """Attach a ``MarketTimeseries`` (or build one for the optional window).

        Args:
            market_timeseries: Existing loader; None builds a fresh instance.
            start: Optional default start passed into ``MarketTimeseries``.
            end: Optional default end passed into ``MarketTimeseries``.
            series_cache: Ticker → series triple store. None → shared registry
                ``equity_timeseries`` (memory).
        """
        kwargs = {}
        if start is not None:
            kwargs["_start"] = start
        if end is not None:
            kwargs["_end"] = end
        self._mts = market_timeseries if market_timeseries is not None else MarketTimeseries(**kwargs)
        ## Shared memory by default; tests may inject an isolated mapping.
        self._cache: MutableMapping[str, Tuple[pd.Series, pd.Series, pd.Series]] = (
            series_cache if series_cache is not None else get_registry().get(EQUITY_TIMESERIES)
        )
        ## Tickers that failed to load (in-memory; do not retry every close).
        self._failed: Set[str] = set()
        self.load_count: int = 0
        self.touched_tickers: Set[str] = set()
        logger.info(
            "EquityTimeseriesSource init series_cache_injected=%s",
            series_cache is not None,
        )

    def load(self, ticker: str) -> bool:
        """Ensure spot / chain_spot / split series for ``ticker`` are cached.

        Args:
            ticker: Equity ticker.

        Returns:
            True when the three series are available; False on load failure.
        """
        key = str(ticker).upper()
        self.touched_tickers.add(key)
        if key in self._cache:
            return True
        if key in self._failed:
            return False
        try:
            logger.info("EquityTimeseriesSource.load ticker=%s", key)
            spot_ts = self._mts._get_spot_timeseries(key)
            chain_ts = self._mts._get_chain_spot_timeseries(key)
            split_ts = self._mts._get_split_factor_timeseries(key)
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
            self._cache[key] = (spot_close, chain_close, split_series)
            self.load_count += 1
            return True
        except Exception as exc:  # noqa: BLE001 — missing ticker becomes unavailable
            self._failed.add(key)
            logger.warning(
                "EquityTimeseriesSource.load failed ticker=%s error=%s",
                key,
                exc,
            )
            return False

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
        series: EquityPriceSeries = EquityPriceSeries.SPOT,
    ) -> Optional[float]:
        """Return spot or chain_spot close for an exact date."""
        key = str(ticker).upper()
        if not self.load(key):
            return None
        spot_close, chain_close, _split = self._cache[key]
        chosen = chain_close if series is EquityPriceSeries.CHAIN_SPOT else spot_close
        return self._at_date(chosen, date)

    def split_factor(self, ticker: str, date: pd.Timestamp) -> Optional[float]:
        """Return split factor for an exact date."""
        key = str(ticker).upper()
        if not self.load(key):
            return None
        _spot, _chain, split_series = self._cache[key]
        return self._at_date(split_series, date)
