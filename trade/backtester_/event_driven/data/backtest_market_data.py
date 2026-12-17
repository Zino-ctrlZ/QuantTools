"""Run-owned market data facade for fills, marks, and option package loads.

Comment density: orchestration

``BacktestMarketData`` is what fills and marks ask for prices. By default it
builds ``EquityTimeseriesSource`` and ``OptionTimeseriesSource`` on init.
Tests (and special runs) can inject scripted sources. Strategy bars stay on
``load_strategy_bars``.

When ``option_source`` is omitted, BMD builds an ``OptionTimeseriesSource``
with the same ``start``/``end`` window and ``option_use_price``. Lookups take
a ``TradeID`` (or bare equity ticker shim). ``close`` is the fast path
(equity series cache; option package close cache via ``equity_source.close`` /
``option_source.close``). ``get_at_time`` builds/caches the richer snapshot.
Run close/AtTime maps come from ``CacheRegistry.create`` (isolated memory per
BMD). ``TradeID`` strings are interned on the ``TradeID`` class itself.

The equity series, equity source, and option source may change before a run and
after it ends. They are locked only while ``begin_run`` … ``end_run`` is active.

Core Classes:
    BacktestMarketData: Lazy, run-scoped close, split-factor, and AtTime lookups.
"""

from __future__ import annotations

from typing import ClassVar, MutableMapping, Optional, Tuple, Union

import pandas as pd

from trade.backtester_.event_driven.data.cache import (
    AT_TIME,
    EQUITY_CLOSE,
    EQUITY_SPLIT,
    OPTION_CLOSE,
    get_registry,
)
from trade.backtester_.event_driven.data.option_source import (
    OptionMarketDataSource,
    OptionTimeseriesSource,
)
from trade.backtester_.event_driven.data.equity_source import EquityMarketDataSource, EquityTimeseriesSource
from trade.backtester_.event_driven.dataclasses.timeseries import (
    AtTimeBase,
    AtTimeEquity,
    AtTimePosition,
)
from trade.backtester_.event_driven.enums import (
    EquityPriceSeries,
    OptionUsePrice,
    require_supported_equity_price_series,
)
from trade.backtester_.event_driven.ids import TradeID
from trade.helpers.Logging import setup_logger
from trade.helpers.helper import to_datetime

logger = setup_logger(__name__)

TradeIdLike = Union[TradeID, str]


class BacktestMarketData:
    """Run-owned market data keyed by instrument id and date.

    ``price_series``, the equity source, and the option source are free to
    change when no run is active. ``begin_run`` locks them for the calendar
    walk; ``end_run`` unlocks so a later run can switch series or sources.
    """

    ## Attributes that must not change between begin_run and end_run.
    _LOCKED_ATTRS: ClassVar[frozenset[str]] = frozenset(
        {"_equity_source", "_price_series", "_option_source", "_locked"}
    )

    _locked: bool
    _equity_source: EquityMarketDataSource
    _option_source: Optional[OptionMarketDataSource]
    _price_series: EquityPriceSeries
    _close_cache: MutableMapping[Tuple[str, pd.Timestamp], Optional[float]]
    _split_cache: MutableMapping[Tuple[str, pd.Timestamp], Optional[float]]
    _option_close_cache: MutableMapping[Tuple[str, pd.Timestamp], Optional[float]]
    _at_time_cache: MutableMapping[Tuple[str, pd.Timestamp], Optional[AtTimeBase]]

    def __init__(
        self,
        equity_source: Optional[EquityMarketDataSource] = None,
        *,
        price_series: EquityPriceSeries = EquityPriceSeries.SPOT,
        start: Optional[str] = None,
        end: Optional[str] = None,
        option_source: Optional[OptionMarketDataSource] = None,
        option_use_price: OptionUsePrice = OptionUsePrice.MIDPOINT,
    ) -> None:
        """Build or attach equity and option data sources.

        When ``equity_source`` is omitted, an ``EquityTimeseriesSource`` is
        created for the optional ``start``/``end`` window. When
        ``option_source`` is omitted, an ``OptionTimeseriesSource`` is created
        with the same window and ``option_use_price``. Pass a scripted (or
        other) source only when the caller owns the data path. Option loads
        stay lazy until the first option ``TradeID`` ask. The object starts
        unlocked. ``CHAIN_SPOT`` is rejected until stock corporate events exist.

        Args:
            equity_source: Optional concrete ``EquityMarketDataSource``.
                None → equity default.
            price_series: Which equity close family fills and marks use.
            start: Optional window start for default equity/option sources.
            end: Optional window end for default equity/option sources.
            option_source: Optional package source. None →
                ``OptionTimeseriesSource`` default.
            option_use_price: Quote field for the default option source
                (ignored when ``option_source`` is injected).

        Raises:
            NotImplementedError: When ``price_series`` is ``CHAIN_SPOT``.
        """
        require_supported_equity_price_series(price_series)
        ## Unlocked until the engine calls begin_run for the calendar walk.
        locked: bool = False
        ## Isolated memory caches per BMD (tracked via registry.create).
        registry = get_registry()
        close_cache = registry.create(name=EQUITY_CLOSE)
        split_cache = registry.create(name=EQUITY_SPLIT)
        option_close_cache = registry.create(name=OPTION_CLOSE)
        at_time_cache = registry.create(name=AT_TIME)
        if equity_source is None:
            equity_source = EquityTimeseriesSource(start=start, end=end)
        if option_source is None:
            ## Same window as equity; packages load only on first option ask.
            option_source = OptionTimeseriesSource(
                start=start,
                end=end,
                use_price=option_use_price,
            )
        object.__setattr__(self, "_locked", locked)
        object.__setattr__(self, "_equity_source", equity_source)
        object.__setattr__(self, "_option_source", option_source)
        object.__setattr__(self, "_price_series", price_series)
        ## (ticker, normalized date) -> close; separate map for split factors.
        object.__setattr__(self, "_close_cache", close_cache)
        object.__setattr__(self, "_split_cache", split_cache)
        ## (str(TradeID), date) -> option package close (fast path).
        object.__setattr__(self, "_option_close_cache", option_close_cache)
        ## (str(TradeID), date) -> AtTime snapshot or None after a miss.
        object.__setattr__(self, "_at_time_cache", at_time_cache)
        logger.info(
            "BacktestMarketData init price_series=%s equity_source=%s "
            "option_source=%s option_use_price=%s",
            price_series.value,
            type(equity_source).__name__,
            type(option_source).__name__,
            option_use_price.value,
        )

    def __setattr__(self, name: str, value: object) -> None:
        """Block changes to the price series or source while a run is active.

        Raises:
            AttributeError: When ``price_series`` or ``equity_source`` would change mid-run.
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

        Clears price and AtTime caches when the series actually changes so later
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
            self._at_time_cache.clear()
            logger.info("BacktestMarketData.price_series set to %s", value.value)

    @property
    def equity_source(self) -> EquityMarketDataSource:
        """Underlying equity source (tests may inspect touch logs)."""
        return self._equity_source

    @equity_source.setter
    def equity_source(self, value: EquityMarketDataSource) -> None:
        """Replace the equity market data source when no run is active.

        Clears price and AtTime caches so lookups do not mix vendors.

        Args:
            value: New ``EquityMarketDataSource``.

        Raises:
            AttributeError: When called while a run is active.
        """
        if self._locked:
            raise AttributeError(
                "Cannot change BacktestMarketData.equity_source during a run; "
                "call end_run first or use a new BacktestMarketData for the next run."
            )
        object.__setattr__(self, "_equity_source", value)
        self._close_cache.clear()
        self._split_cache.clear()
        self._at_time_cache.clear()
        logger.info("BacktestMarketData.equity_source set to %s", type(value).__name__)

    @property
    def option_source(self) -> Optional[OptionMarketDataSource]:
        """Optional option package source (None on stock-only runs)."""
        return self._option_source

    @option_source.setter
    def option_source(self, value: Optional[OptionMarketDataSource]) -> None:
        """Replace the option source when no run is active.

        Clears option close and AtTime caches so lookups do not mix fixtures.

        Args:
            value: New ``OptionMarketDataSource``, or None to detach.

        Raises:
            AttributeError: When called while a run is active.
        """
        if self._locked:
            raise AttributeError(
                "Cannot change BacktestMarketData.option_source during a run; "
                "call end_run first or use a new BacktestMarketData for the next run."
            )
        object.__setattr__(self, "_option_source", value)
        self._option_close_cache.clear()
        self._at_time_cache.clear()
        logger.info(
            "BacktestMarketData.option_source set to %s",
            type(value).__name__ if value is not None else None,
        )

    def resolve_trade_id(self, trade_id: TradeIdLike) -> TradeID:
        """Normalize a caller id to an interned ``TradeID``.

        Bare equity tickers (no leading ``&``) are shims for ``TradeID.for_equity``.
        Interning lives on ``TradeID`` itself so every caller shares instances.

        Args:
            trade_id: ``TradeID``, trade-id string, or bare equity ticker.

        Returns:
            Interned ``TradeID`` for the resolved id string.
        """
        if isinstance(trade_id, TradeID):
            return trade_id
        raw = str(trade_id).strip()
        if not raw:
            raise ValueError("trade_id must be non-empty")
        if not raw.startswith("&"):
            ## Section 2 ticker shim so existing close("AAA", …) callers keep working.
            return TradeID.for_equity(raw)
        return TradeID(raw)

    def close(
        self,
        trade_id: TradeIdLike,
        date: Union[pd.Timestamp, str],
    ) -> Optional[float]:
        """Return the session close for ``trade_id`` without requiring AtTime.

        Equity ids (and bare ticker shims) read the configured equity series
        through the close cache. Option packages use the option close cache and
        ``option_source.close`` (or a warm AtTime hit).

        Args:
            trade_id: ``TradeID``, trade-id string, or bare equity ticker.
            date: Exact session date.

        Returns:
            Close price, or None when missing / product not wired.
        """
        tid = self.resolve_trade_id(trade_id)
        session = pd.Timestamp(to_datetime(date)).normalize()
        if tid.is_equity:
            ticker = tid.equity_ticker
            if ticker is None:
                return None
            return self._equity_close(ticker, session)
        return self._option_close(tid, session)

    def get_at_time(
        self,
        trade_id: TradeIdLike,
        date: Union[pd.Timestamp, str],
    ) -> Optional[AtTimeBase]:
        """Return the AtTime snapshot for ``trade_id`` on ``date``, or None.

        Builds and caches equity or option AtTime on first ask. Prefer
        ``close`` when only the price is needed.

        Args:
            trade_id: ``TradeID``, trade-id string, or bare equity ticker.
            date: Exact session date.

        Returns:
            ``AtTimeEquity`` / ``AtTimePosition``, or None on miss / no source.
        """
        tid = self.resolve_trade_id(trade_id)
        session = pd.Timestamp(to_datetime(date)).normalize()
        cache_key = (str(tid), session)
        if cache_key in self._at_time_cache:
            return self._at_time_cache[cache_key]
        if tid.is_equity:
            snap: Optional[AtTimeBase] = self._build_equity_at_time(tid, session)
        else:
            snap = self._build_option_at_time(tid, session)
        self._at_time_cache[cache_key] = snap
        return snap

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
            value = self._equity_source.split_factor(key[0], key[1])
            self._split_cache[key] = value
        return self._split_cache[key]

    def equity_at_time(
        self,
        ticker: str,
        date: Union[pd.Timestamp, str],
    ) -> Optional[AtTimeEquity]:
        """Build equity AtTime for a bare ticker (shim over ``get_at_time``).

        Args:
            ticker: Equity ticker.
            date: Exact session date.

        Returns:
            ``AtTimeEquity``, or None when the configured close is missing.
        """
        snap = self.get_at_time(ticker, date)
        if snap is None:
            return None
        if not isinstance(snap, AtTimeEquity):
            return None
        return snap

    def _equity_close(self, ticker: str, session: pd.Timestamp) -> Optional[float]:
        """Cached equity close for the run ``price_series`` (fast path)."""
        key = (str(ticker).upper(), session)
        if key not in self._close_cache:
            value = self._equity_source.close(key[0], key[1], series=self._price_series)
            self._close_cache[key] = value
            logger.debug(
                "BacktestMarketData._equity_close ticker=%s date=%s series=%s value=%s",
                key[0],
                key[1].date(),
                self._price_series.value,
                value,
            )
        return self._close_cache[key]

    def _build_equity_at_time(
        self,
        trade_id: TradeID,
        session: pd.Timestamp,
    ) -> Optional[AtTimeEquity]:
        """Assemble ``AtTimeEquity`` after a fast close lookup."""
        ticker = trade_id.equity_ticker
        if ticker is None:
            return None
        run_close = self._equity_close(ticker, session)
        if run_close is None:
            logger.debug(
                "BacktestMarketData._build_equity_at_time miss ticker=%s date=%s",
                ticker,
                session.date(),
            )
            return None
        spot = self._equity_source.close(ticker, session, series=EquityPriceSeries.SPOT)
        chain_spot = self._equity_source.close(ticker, session, series=EquityPriceSeries.CHAIN_SPOT)
        return AtTimeEquity(
            trade_id=trade_id,
            date=session,
            close=float(run_close),
            use_price="close",
            price_series=self._price_series,
            spot=None if spot is None else float(spot),
            chain_spot=None if chain_spot is None else float(chain_spot),
        )

    def _option_close(
        self,
        trade_id: TradeID,
        session: pd.Timestamp,
    ) -> Optional[float]:
        """Cached option package close (fast path; may reuse warm AtTime)."""
        cache_key = (str(trade_id), session)
        if cache_key in self._option_close_cache:
            return self._option_close_cache[cache_key]
        ## Prefer a warm AtTime so close does not re-enter the source.
        if cache_key in self._at_time_cache:
            snap = self._at_time_cache[cache_key]
            value: Optional[float]
            if isinstance(snap, AtTimePosition):
                ## Honor stamped use_price (bid/ask/mid/close), not raw .close.
                value = float(snap.get_price())
            else:
                value = None
            self._option_close_cache[cache_key] = value
            return value
        source = self._option_source
        if source is None:
            logger.debug(
                "BacktestMarketData._option_close no option_source trade_id=%s date=%s",
                trade_id,
                session.date(),
            )
            self._option_close_cache[cache_key] = None
            return None
        value = source.close(trade_id, session)
        self._option_close_cache[cache_key] = value
        logger.debug(
            "BacktestMarketData._option_close trade_id=%s date=%s value=%s",
            trade_id,
            session.date(),
            value,
        )
        return value

    def _build_option_at_time(
        self,
        trade_id: TradeID,
        session: pd.Timestamp,
    ) -> Optional[AtTimePosition]:
        """Load package AtTime from the option source, or None when unwired."""
        source = self._option_source
        if source is None:
            logger.debug(
                "BacktestMarketData._build_option_at_time no option_source trade_id=%s date=%s",
                trade_id,
                session.date(),
            )
            return None
        snap = source.get_at_time(trade_id, session)
        if snap is None:
            logger.debug(
                "BacktestMarketData._build_option_at_time miss trade_id=%s date=%s",
                trade_id,
                session.date(),
            )
            return None
        ## Keep fast close aligned with get_price / use_price on this snapshot.
        self._option_close_cache[(str(trade_id), session)] = float(snap.get_price())
        return snap
