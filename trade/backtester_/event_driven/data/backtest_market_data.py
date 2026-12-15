"""Run-owned market data facade for fills, marks, and later option loads.

Comment density: orchestration

``BacktestMarketData`` is what fills and marks ask for equity prices. By default
it builds an ``EquityTimeseriesSource`` on init. Tests (and special runs) can
pass a different ``MarketDataSource``. Option loaders will join the same object
in Step 7. Strategy bars stay on ``load_strategy_bars``.

The equity series and source may change before a run and after it ends. They
are locked only while ``begin_run`` … ``end_run`` is active (the calendar walk).

Core Classes:
    BacktestMarketData: Lazy, run-scoped close and split-factor lookups.
"""

from __future__ import annotations

from typing import ClassVar, Dict, Optional, Tuple

import pandas as pd

from trade.backtester_.event_driven.data.source import EquityTimeseriesSource, MarketDataSource
from trade.backtester_.event_driven.enums import (
    EquityPriceSeries,
    require_supported_equity_price_series,
)
from trade.helpers.Logging import setup_logger
from trade.helpers.helper import to_datetime

logger = setup_logger(__name__)


class BacktestMarketData:
    """Run-owned market data keyed by ticker and date.

    ``price_series`` and the underlying source are free to change when no run is
    active. ``begin_run`` locks them for the calendar walk; ``end_run`` unlocks
    so a later run (or a reuse of this object) can switch series.
    """

    ## Attributes that must not change between begin_run and end_run.
    _LOCKED_ATTRS: ClassVar[frozenset[str]] = frozenset(
        {"_source", "_price_series", "_locked"}
    )

    _locked: bool
    _source: MarketDataSource
    _price_series: EquityPriceSeries
    _close_cache: Dict[Tuple[str, pd.Timestamp], Optional[float]]
    _split_cache: Dict[Tuple[str, pd.Timestamp], Optional[float]]

    def __init__(
        self,
        source: Optional[MarketDataSource] = None,
        *,
        price_series: EquityPriceSeries = EquityPriceSeries.SPOT,
        start: Optional[str] = None,
        end: Optional[str] = None,
    ) -> None:
        """Build or attach the equity data source for this run.

        When ``source`` is omitted, an ``EquityTimeseriesSource`` is created for
        the optional ``start``/``end`` window. Pass a scripted (or other) source
        only when the caller owns the data path. The object starts unlocked.
        ``CHAIN_SPOT`` is rejected until stock corporate events exist.

        Args:
            source: Optional concrete ``MarketDataSource``. None → equity default.
            price_series: Which equity close family fills and marks use.
            start: Optional window start for the default equity source.
            end: Optional window end for the default equity source.

        Raises:
            NotImplementedError: When ``price_series`` is ``CHAIN_SPOT``.
        """
        require_supported_equity_price_series(price_series)
        ## Unlocked until the engine calls begin_run for the calendar walk.
        locked: bool = False
        close_cache: Dict[Tuple[str, pd.Timestamp], Optional[float]] = {}
        split_cache: Dict[Tuple[str, pd.Timestamp], Optional[float]] = {}
        if source is None:
            source = EquityTimeseriesSource(start=start, end=end)
        object.__setattr__(self, "_locked", locked)
        object.__setattr__(self, "_source", source)
        object.__setattr__(self, "_price_series", price_series)
        ## (ticker, normalized date) -> close; separate map for split factors.
        object.__setattr__(self, "_close_cache", close_cache)
        object.__setattr__(self, "_split_cache", split_cache)
        logger.info(
            "BacktestMarketData init price_series=%s source=%s",
            price_series.value,
            type(source).__name__,
        )

    def __setattr__(self, name: str, value: object) -> None:
        """Block changes to the price series or source while a run is active.

        Raises:
            AttributeError: When ``price_series`` or ``source`` would change mid-run.
        """
        if name in type(self)._LOCKED_ATTRS and getattr(self, "_locked", False):
            raise AttributeError(
                f"Cannot modify {name!r} on BacktestMarketData during a run; "
                "wait until the run ends (end_run) or build a new EngineConfig / "
                "BacktestMarketData for the next run."
            )
        super().__setattr__(name, value)

    def begin_run(self) -> None:
        """Lock series and source for the calendar walk."""
        object.__setattr__(self, "_locked", True)
        logger.info(
            "BacktestMarketData.begin_run price_series=%s",
            self._price_series.value,
        )

    def end_run(self) -> None:
        """Unlock series and source after the calendar walk finishes."""
        object.__setattr__(self, "_locked", False)
        logger.info("BacktestMarketData.end_run")

    @property
    def price_series(self) -> EquityPriceSeries:
        """Equity close series for fills and marks."""
        return self._price_series

    @price_series.setter
    def price_series(self, value: EquityPriceSeries) -> None:
        """Set the equity price series when no run is active.

        Clears the close cache when the series actually changes so later
        lookups do not reuse the wrong family.

        Args:
            value: New ``EquityPriceSeries``.

        Raises:
            AttributeError: When called while a run is active.
        """
        if self._locked:
            raise AttributeError(
                "Cannot change BacktestMarketData.price_series during a run; "
                "call end_run first or use a new BacktestMarketData for the next run."
            )
        require_supported_equity_price_series(value)
        if value != self._price_series:
            object.__setattr__(self, "_price_series", value)
            self._close_cache.clear()
            logger.info("BacktestMarketData.price_series set to %s", value.value)

    @property
    def source(self) -> MarketDataSource:
        """Underlying source (tests may inspect touch logs)."""
        return self._source

    @source.setter
    def source(self, value: MarketDataSource) -> None:
        """Replace the market data source when no run is active.

        Clears both caches so lookups do not mix vendors.

        Args:
            value: New ``MarketDataSource``.

        Raises:
            AttributeError: When called while a run is active.
        """
        if self._locked:
            raise AttributeError(
                "Cannot change BacktestMarketData.source during a run; "
                "call end_run first or use a new BacktestMarketData for the next run."
            )
        object.__setattr__(self, "_source", value)
        self._close_cache.clear()
        self._split_cache.clear()
        logger.info("BacktestMarketData.source set to %s", type(value).__name__)

    def close(self, ticker: str, date: pd.Timestamp) -> Optional[float]:
        """Return the configured close for ``ticker`` on ``date``, or None.

        Args:
            ticker: Equity ticker.
            date: Exact session date.

        Returns:
            Close from ``price_series``, or None when missing.
        """
        key = (str(ticker).upper(), pd.Timestamp(to_datetime(date)).normalize())
        if key not in self._close_cache:
            value = self._source.close(key[0], key[1], series=self._price_series)
            self._close_cache[key] = value
            logger.debug(
                "BacktestMarketData.close ticker=%s date=%s series=%s value=%s",
                key[0],
                key[1].date(),
                self._price_series.value,
                value,
            )
        return self._close_cache[key]

    def split_factor(self, ticker: str, date: pd.Timestamp) -> Optional[float]:
        """Return the split factor for ``ticker`` on ``date``, or None.

        Args:
            ticker: Equity ticker.
            date: Exact session date.

        Returns:
            Cumulative split factor, or None when missing.
        """
        key = (str(ticker).upper(), pd.Timestamp(to_datetime(date)).normalize())
        if key not in self._split_cache:
            value = self._source.split_factor(key[0], key[1])
            self._split_cache[key] = value
        return self._split_cache[key]
