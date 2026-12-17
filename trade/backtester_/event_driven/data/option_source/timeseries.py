"""Real option package adapter over leg loaders and registry caches.

Comment density: orchestration

Default ``load(trade_id)`` builds a net package DataFrame with
``legs.load_position_data_new`` per option leg. Leg frames go through the
shared ``processed_option_data`` disk cache; net packages through
``position_data``. Long legs add; short legs subtract after bid/ask swap.
``frame_loader`` is a test-only override. ``get_at_time`` maps an exact
session row plus TradeID leg meta into ``AtTimePosition``; ``close`` picks
the run quote via ``premium_from_row`` without building AtTime. Vendor
premiums/Greeks are scaled by ``CONTRACT_MULTIPLIER`` on those paths;
spot stays unscaled.

Processing Flow:
    1. ``load`` — cache hit, ``frame_loader``, or ``_build_package_frame``.
    2. ``get_at_time`` — exact session row → ``_map_package_row`` (+ legs).
    3. ``close`` — same row → ``premium_from_row`` × contract multiplier.

Core Classes:
    OptionTimeseriesSource: Production package frame loader.
"""

from __future__ import annotations

from typing import List, MutableMapping, Optional, Set

import pandas as pd

from trade.backtester_.event_driven.data.cache import (
    POSITION_DATA,
    PROCESSED_OPTION_DATA,
    get_registry,
)
from trade.backtester_.event_driven.data.option_source.legs import load_position_data_new
from trade.backtester_.event_driven.data.option_source.base import OptionMarketDataSource
from trade.backtester_.event_driven.data.option_source.rows import (
    OptionPackageFrameLoader,
    cell_float,
    premium_from_row,
    row_at_session,
    scale_contract_unit,
    session_close_from_row,
)
from trade.backtester_.event_driven.dataclasses.timeseries import AtTimeOption, AtTimePosition
from trade.backtester_.event_driven.enums import OptionUsePrice
from trade.backtester_.event_driven.ids import TradeID
from trade.helpers.Logging import setup_logger
from trade.helpers.helper import parse_option_tick, to_datetime

logger = setup_logger(__name__)


class OptionTimeseriesSource(OptionMarketDataSource):
    """Option package frame adapter over real leg loaders + registry caches."""

    def __init__(
        self,
        *,
        start: Optional[str] = None,
        end: Optional[str] = None,
        use_price: OptionUsePrice = OptionUsePrice.MIDPOINT,
        frame_loader: Optional[OptionPackageFrameLoader] = None,
        options_cache: Optional[MutableMapping[str, pd.DataFrame]] = None,
        position_cache: Optional[MutableMapping[str, pd.DataFrame]] = None,
    ) -> None:
        """Attach the load window, quote policy, caches, and optional loader.

        Args:
            start: Window start for real ``load_position_data_new`` calls.
            end: Window end for real ``load_position_data_new`` calls.
            use_price: Which quote field fills/marks use (default midpoint).
            frame_loader: Test override ``trade_id -> DataFrame | None``. When
                set, the real builder is skipped. Production leaves this None.
            options_cache: Leg-frame store. None → shared registry
                ``processed_option_data`` (disk).
            position_cache: Net package store. None → shared registry
                ``position_data`` (disk).
        """
        self._start = start
        self._end = end
        self._use_price = OptionUsePrice(use_price)
        self._frame_loader = frame_loader
        registry = get_registry()
        ## Shared disk by default; tests pass MemoryCache instances.
        self._leg_cache: MutableMapping[str, pd.DataFrame] = (
            options_cache
            if options_cache is not None
            else registry.get(PROCESSED_OPTION_DATA)
        )
        self._cache: MutableMapping[str, pd.DataFrame] = (
            position_cache
            if position_cache is not None
            else registry.get(POSITION_DATA)
        )
        ## Packages that failed to load (in-memory; do not retry every ask).
        self._failed: Set[str] = set()
        self.load_count: int = 0
        self.at_time_count: int = 0
        self.close_count: int = 0
        self.touched_ids: Set[str] = set()
        logger.info(
            "OptionTimeseriesSource init start=%s end=%s use_price=%s "
            "frame_loader=%s options_cache=%s position_cache=%s",
            start,
            end,
            self._use_price.value,
            frame_loader is not None,
            options_cache is not None,
            position_cache is not None,
        )

    def _build_package_frame(self, trade_id: TradeID) -> Optional[pd.DataFrame]:
        """Load each option leg and net them into one package DataFrame.

        Uses ``load_position_data_new`` with ``self._leg_cache`` (shared disk
        options cache by default). Requires ``start`` and ``end``. Equity
        TradeIDs return None.

        Args:
            trade_id: Non-equity package id.

        Returns:
            Non-empty net package frame, or None when no option legs resolve.

        Raises:
            ValueError: When ``start`` or ``end`` is missing for a real load.
        """
        if trade_id.is_equity:
            logger.warning(
                "OptionTimeseriesSource._build_package_frame equity id trade_id=%s",
                trade_id,
            )
            return None
        if self._start is None or self._end is None:
            raise ValueError(
                "OptionTimeseriesSource requires start= and end= to load "
                "real package frames"
            )

        long_frames: List[pd.DataFrame] = []
        short_frames: List[pd.DataFrame] = []
        for side, token in trade_id.legs:
            if str(token).upper().startswith("EQ:"):
                continue
            logger.info(
                "OptionTimeseriesSource leg load trade_id=%s side=%s opttick=%s "
                "start=%s end=%s",
                trade_id,
                side,
                token,
                self._start,
                self._end,
            )
            leg = load_position_data_new(
                opttick=token,
                processed_option_data=self._leg_cache,
                start=self._start,
                end=self._end,
            )
            if leg is None or leg.empty:
                logger.warning(
                    "OptionTimeseriesSource empty leg trade_id=%s opttick=%s",
                    trade_id,
                    token,
                )
                return None
            ## Copy before netting so shared disk frames stay read-only.
            data = leg.copy()
            if side == "S":
                ## Legacy: short holder sees bid/ask swapped before netting.
                if "Closeask" in data.columns and "Closebid" in data.columns:
                    ask = data["Closeask"]
                    bid = data["Closebid"]
                    data["Closeask"] = bid
                    data["Closebid"] = ask
                short_frames.append(data)
            else:
                long_frames.append(data)

        if not long_frames and not short_frames:
            return None
        if long_frames:
            position_data = sum(long_frames)
            if short_frames:
                position_data = position_data - sum(short_frames)
        else:
            position_data = -sum(short_frames)

        position_data = position_data[~position_data.index.duplicated(keep="first")]
        if "Closeask" in position_data.columns and "Closebid" in position_data.columns:
            position_data["spread"] = position_data["Closeask"] - position_data["Closebid"]
        return position_data

    def load(self, trade_id: TradeID) -> bool:
        """Ensure the package frame for ``trade_id`` is in the position cache.

        Uses ``frame_loader`` when injected; otherwise ``_build_package_frame``.
        First successful materialization increments ``load_count``. Cache hits
        skip the builder. Failures stick in ``_failed`` (in-memory).

        Args:
            trade_id: Non-equity instrument id.

        Returns:
            True when a non-empty frame is cached; False when unavailable.
        """
        key = str(trade_id)
        self.touched_ids.add(key)
        if key in self._cache:
            return True
        if key in self._failed:
            return False
        try:
            logger.info("OptionTimeseriesSource.load trade_id=%s", key)
            if self._frame_loader is not None:
                frame = self._frame_loader(trade_id)
            else:
                frame = self._build_package_frame(trade_id)
            if frame is None or frame.empty:
                self._failed.add(key)
                logger.warning(
                    "OptionTimeseriesSource.load empty frame trade_id=%s",
                    key,
                )
                return False
            owned = frame.copy()
            owned.index = pd.DatetimeIndex(pd.to_datetime(owned.index)).normalize()
            self._cache[key] = owned
            self.load_count += 1
            logger.info(
                "OptionTimeseriesSource.load ok trade_id=%s rows=%s cols=%s",
                key,
                len(owned),
                list(owned.columns),
            )
            return True
        except Exception as exc:  # noqa: BLE001 — missing package becomes unavailable
            self._failed.add(key)
            logger.warning(
                "OptionTimeseriesSource.load failed trade_id=%s error=%s",
                key,
                exc,
            )
            return False

    def _leg_snapshot(
        self,
        trade_id: TradeID,
        side: str,
        opttick: str,
        session: pd.Timestamp,
    ) -> AtTimeOption:
        """Build one leg AtTime from TradeID meta and an optional cached leg row.

        Strike / expiry always come from ``parse_option_tick``. Quotes and
        Greeks come from the leg frame in ``_leg_cache`` when that session
        exists; otherwise those fields stay None.

        Args:
            trade_id: Parent package id (stored on the leg snapshot).
            side: ``L`` or ``S``.
            opttick: Option tick token.
            session: Normalized session date.

        Returns:
            Frozen ``AtTimeOption`` (may have None quotes when the leg row
            is missing).
        """
        meta = parse_option_tick(opttick)
        strike = float(meta["strike"])
        expiry = pd.Timestamp(to_datetime(meta["exp_date"])).normalize()
        close = bid = ask = midpoint = delta = gamma = vega = theta = None
        leg_frame = self._leg_cache.get(opttick)
        if leg_frame is not None:
            owned = leg_frame
            if not isinstance(owned.index, pd.DatetimeIndex):
                owned = owned.copy()
                owned.index = pd.DatetimeIndex(pd.to_datetime(owned.index)).normalize()
            leg_row = row_at_session(owned, session)
            if leg_row is not None:
                ## Vendor row is per-share; scale premiums + Greeks to per-contract.
                close = scale_contract_unit(session_close_from_row(leg_row))
                midpoint = scale_contract_unit(cell_float(leg_row, "Midpoint", "midpoint"))
                if midpoint is None and close is not None:
                    midpoint = float(close)
                bid = scale_contract_unit(
                    cell_float(leg_row, "Closebid", "closebid", "Bid", "bid")
                )
                ask = scale_contract_unit(
                    cell_float(leg_row, "Closeask", "closeask", "Ask", "ask")
                )
                delta = scale_contract_unit(cell_float(leg_row, "Delta", "delta"))
                gamma = scale_contract_unit(cell_float(leg_row, "Gamma", "gamma"))
                vega = scale_contract_unit(cell_float(leg_row, "Vega", "vega"))
                theta = scale_contract_unit(cell_float(leg_row, "Theta", "theta"))
        return AtTimeOption(
            trade_id=trade_id,
            date=session,
            close=0.0 if close is None else float(close),
            bid=bid,
            ask=ask,
            midpoint=midpoint,
            use_price=self._use_price.value,
            opttick=opttick,
            side=side,
            strike=strike,
            expiry=expiry,
            delta=delta,
            gamma=gamma,
            vega=vega,
            theta=theta,
        )

    def _map_package_row(
        self,
        trade_id: TradeID,
        session: pd.Timestamp,
        row: pd.Series,
    ) -> Optional[AtTimePosition]:
        """Map one net package row (+ TradeID legs) to ``AtTimePosition``.

        Requires a finite Midpoint (or Close) for the required ``.close``
        field. Stamps ``use_price`` from the source config.

        Args:
            trade_id: Package id.
            session: Normalized session date.
            row: Net package frame row.

        Returns:
            Frozen package snapshot, or None when the session print is missing.
        """
        ## Vendor premiums/Greeks are per-share; stamp per-contract on AtTime.
        close = scale_contract_unit(session_close_from_row(row))
        if close is None:
            logger.debug(
                "OptionTimeseriesSource map miss premium trade_id=%s date=%s",
                trade_id,
                session.date(),
            )
            return None
        midpoint = scale_contract_unit(cell_float(row, "Midpoint", "midpoint"))
        if midpoint is None:
            midpoint = float(close)
        bid = scale_contract_unit(cell_float(row, "Closebid", "closebid", "Bid", "bid"))
        ask = scale_contract_unit(cell_float(row, "Closeask", "closeask", "Ask", "ask"))
        ## Underlier prints stay in dollars per share (not × CONTRACT_MULTIPLIER).
        spot = cell_float(row, "S", "s", "s0_close", "spot")
        chain_spot = cell_float(row, "chain_spot", "Chain_spot")
        legs: List[AtTimeOption] = []
        for side, token in trade_id.legs:
            if str(token).upper().startswith("EQ:"):
                continue
            legs.append(self._leg_snapshot(trade_id, side, token, session))
        return AtTimePosition(
            trade_id=trade_id,
            date=session,
            close=float(close),
            bid=bid,
            ask=ask,
            midpoint=float(midpoint),
            use_price=self._use_price.value,
            delta=scale_contract_unit(cell_float(row, "Delta", "delta")),
            gamma=scale_contract_unit(cell_float(row, "Gamma", "gamma")),
            vega=scale_contract_unit(cell_float(row, "Vega", "vega")),
            theta=scale_contract_unit(cell_float(row, "Theta", "theta")),
            spot=spot,
            chain_spot=chain_spot,
            legs=tuple(legs),
        )

    def get_at_time(
        self,
        trade_id: TradeID,
        date: pd.Timestamp,
    ) -> Optional[AtTimePosition]:
        """Load the package frame, then map the exact session row to AtTime.

        Args:
            trade_id: Non-equity instrument id.
            date: Exact session date (no carry-forward).

        Returns:
            Frozen ``AtTimePosition``, or None when the package/date/premium
            is missing.
        """
        session = pd.Timestamp(to_datetime(date)).normalize()
        self.at_time_count += 1
        if not self.load(trade_id):
            logger.debug(
                "OptionTimeseriesSource get_at_time unavailable trade_id=%s date=%s",
                trade_id,
                session.date(),
            )
            return None
        frame = self._cache.get(str(trade_id))
        if frame is None:
            return None
        row = row_at_session(frame, session)
        if row is None:
            logger.debug(
                "OptionTimeseriesSource get_at_time miss date trade_id=%s date=%s",
                trade_id,
                session.date(),
            )
            return None
        return self._map_package_row(trade_id, session, row)

    def close(
        self,
        trade_id: TradeID,
        date: pd.Timestamp,
    ) -> Optional[float]:
        """Load the package frame, then return the run's quote without AtTime.

        Uses ``premium_from_row`` with ``self._use_price``. Does not
        increment ``at_time_count`` or build leg snapshots.

        Args:
            trade_id: Non-equity instrument id.
            date: Exact session date (no carry-forward).

        Returns:
            Chosen premium in per-contract dollars, or None when missing.
        """
        session = pd.Timestamp(to_datetime(date)).normalize()
        self.close_count += 1
        if not self.load(trade_id):
            logger.debug(
                "OptionTimeseriesSource close unavailable trade_id=%s date=%s",
                trade_id,
                session.date(),
            )
            return None
        frame = self._cache.get(str(trade_id))
        if frame is None:
            return None
        row = row_at_session(frame, session)
        if row is None:
            logger.debug(
                "OptionTimeseriesSource close miss date trade_id=%s date=%s",
                trade_id,
                session.date(),
            )
            return None
        premium = scale_contract_unit(premium_from_row(row, self._use_price))
        if premium is None:
            logger.debug(
                "OptionTimeseriesSource close miss field trade_id=%s date=%s "
                "use_price=%s",
                trade_id,
                session.date(),
                self._use_price.value,
            )
            return None
        return float(premium)
