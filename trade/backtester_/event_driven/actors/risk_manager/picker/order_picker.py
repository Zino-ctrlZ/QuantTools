"""One order picker: routes stock vs options from ``request.product``.

``pick`` always returns a cleaned ``Order``. Stock builds an equity
``TradeID`` with empty close/qty placeholders. Options use either a scripted
table (tests) or the lifted scoring builder in this package (path B — no
EventDriven ``OrderPicker``). RiskManager calls the same instance again after
a stock fallback flip.

Comment density: orchestration

Processing Flow (options scoring):
    1. Resolve the request into a ``ScoringRequest`` (right, chain spot).
    2. Return a registered preset package when signal id + date match.
    3. Deep-copy ``ScoringConfigs``; cap ``mid_upper_limit`` at budget / 100.
    4. ``order_builder`` → EVD-shaped order dict.
    5. On a miss with ``hybrid_strategy_enabled``, retry once with the other
       strategy (vertical ↔ naked).
    6. Stamp ids / date / placeholder qty; convert via ``from_picker_dict``.

Core Classes:
    OrderPicker: Product-aware ``OrderRequest`` → ``Order``.

Core Functions:
    from_picker_dict: EVD-shaped picker dict → cleaned ``Order``.
    to_scoring_request: Event-driven ``OrderRequest`` → ``ScoringRequest``.
"""

from __future__ import annotations

from copy import deepcopy
from datetime import date
from typing import Any, Dict, List, Literal, Optional, Tuple, Union

import pandas as pd

from trade.backtester_.event_driven.actors.risk_manager.picker.base import OrderPickerBase
from trade.backtester_.event_driven.actors.risk_manager.picker.builder import order_builder
from trade.backtester_.event_driven.config.scoring import ScoringConfigs
from trade.backtester_.event_driven.actors.risk_manager.picker.core import (
    ScoringRequest,
    _order_formatting,
    order_failed,
)
from trade.backtester_.event_driven.dataclasses.order import (
    Metrics,
    Order,
    OrderData,
    Scores,
    order_data_from_trade_id,
)
from trade.backtester_.event_driven.dataclasses.order_request import OrderRequest
from trade.backtester_.event_driven.enums import Product, ResultsEnum, SignalTypes
from trade.backtester_.event_driven.ids import TradeID
from trade.helpers.Logging import setup_logger
from trade.helpers.helper import to_datetime

logger = setup_logger(__name__)

## Key = symbol, or (symbol, normalized session date) for scripted options.
ScriptKey = Union[str, Tuple[str, pd.Timestamp]]


def _coerce_results(value: Any) -> ResultsEnum:
    """Map a picker result string / enum to ``ResultsEnum``."""
    raw = value.value if isinstance(value, ResultsEnum) else str(value)
    try:
        return ResultsEnum(raw)
    except ValueError:
        logger.warning("OrderPicker unknown result=%r; using UNSUCCESSFUL", raw)
        return ResultsEnum.UNSUCCESSFUL


def _coerce_trade_id(raw: Any) -> Optional[TradeID]:
    """Build a ``TradeID`` from picker order data, or None when missing/invalid."""
    if raw is None or (isinstance(raw, float) and pd.isna(raw)):
        return None
    text = str(raw).strip()
    if not text or text.lower() == "none":
        return None
    try:
        return TradeID(text)
    except ValueError:
        logger.warning("OrderPicker invalid trade_id=%r", raw)
        return None


def _tuple_legs(raw: Any) -> tuple[str, ...]:
    """Normalize long/short leg lists to a string tuple."""
    if raw is None:
        return ()
    if isinstance(raw, str):
        return (raw,)
    try:
        return tuple(str(x) for x in raw if x is not None)
    except TypeError:
        return ()


def _opt_float(mapping: Dict[str, Any], key: str) -> Optional[float]:
    """Read an optional float (NaN → None) from a mapping."""
    value = mapping.get(key)
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _opt_int(mapping: Dict[str, Any], key: str) -> Optional[int]:
    """Read an optional int (NaN → None) from a mapping."""
    value = _opt_float(mapping, key)
    return None if value is None else int(value)


def from_picker_dict(payload: Dict[str, Any]) -> Order:
    """Convert an EVD-shaped picker order dict to the cleaned ``Order``.

    The lifted builder and preset path both emit
    ``{"result", "data", "metrics", "scores", "signal_id", "map_signal_id", "date"}``
    dicts; this is the single boundary into the frozen event-driven types.
    Missing / NaN fields become None; unknown result strings become
    ``UNSUCCESSFUL``.

    Args:
        payload: Picker order dict (``data`` may be None on a miss).

    Returns:
        Frozen event-driven ``Order``.
    """
    data = payload.get("data") or {}
    metrics_raw = payload.get("metrics")
    scores_raw = payload.get("scores")
    raw_date = payload.get("date")
    signal_id = payload.get("signal_id")
    map_signal_id = payload.get("map_signal_id")

    close = _opt_float(data, "close")
    try:
        quantity = int(data.get("quantity", 0) or 0)
    except (TypeError, ValueError):
        quantity = 0

    order_date: Optional[date] = None
    if raw_date is not None:
        order_date = pd.Timestamp(to_datetime(raw_date)).date()

    metrics: Optional[Metrics] = None
    if metrics_raw:
        metrics = Metrics(
            spread_pct_ratio=_opt_float(metrics_raw, "spread_pct_ratio"),
            spread_oi=_opt_float(metrics_raw, "spread_oi"),
            min_dte=_opt_int(metrics_raw, "min_dte"),
            max_dte=_opt_int(metrics_raw, "max_dte"),
            min_moneyness=_opt_float(metrics_raw, "min_moneyness"),
            max_moneyness=_opt_float(metrics_raw, "max_moneyness"),
        )

    scores: Optional[Scores] = None
    if scores_raw:
        scores = Scores(
            moneyness_score=_opt_float(scores_raw, "moneyness_score"),
            dte_score=_opt_float(scores_raw, "dte_score"),
            mid_score=_opt_float(scores_raw, "mid_score"),
            pct_spread_score=_opt_float(scores_raw, "pct_spread_score"),
            oi_score=_opt_float(scores_raw, "oi_score"),
            theta_burden_score=_opt_float(scores_raw, "theta_burden_score"),
        )

    return Order(
        result=_coerce_results(payload.get("result")),
        data=OrderData(
            trade_id=_coerce_trade_id(data.get("trade_id")),
            long=_tuple_legs(data.get("long")),
            short=_tuple_legs(data.get("short")),
            close=close,
            quantity=quantity,
        ),
        signal_id=None if signal_id is None else str(signal_id),
        map_signal_id=None if map_signal_id is None else str(map_signal_id),
        date=order_date,
        metrics=metrics,
        scores=scores,
    )


def to_scoring_request(request: OrderRequest) -> ScoringRequest:
    """Resolve an event-driven ``OrderRequest`` into the builder's chain query.

    Unset ``option_type`` defaults from direction (LONG → calls, SHORT →
    puts; direction falls back to ``side`` sign). Unset ``chain_spot`` falls
    back to ``spot``.

    Args:
        request: Cash-approved open intent after request hooks.

    Returns:
        Frozen ``ScoringRequest``.
    """
    is_short = request.direction is SignalTypes.SHORT or (
        request.direction is None and int(request.side) < 0
    )
    option_type = request.option_type or ("p" if is_short else "c")
    chain_spot = request.chain_spot if request.chain_spot is not None else request.spot
    return ScoringRequest(
        date=pd.Timestamp(request.date),
        symbol=request.symbol,
        option_type=option_type,
        chain_spot=None if chain_spot is None else float(chain_spot),
        signal_id=None if request.signal_id is None else str(request.signal_id),
    )


class OrderPicker(OrderPickerBase):
    """Product-aware picker: stock equity id or options package in one place.

    ``request.product`` (stamped by RiskManager) chooses the branch. Stock
    always succeeds with an equity ``TradeID`` and empty close/qty. Options use
    a scripted table (tests) or the lifted scoring builder when a date window
    is configured.
    """

    def __init__(
        self,
        start_date: Optional[Union[str, pd.Timestamp, date]] = None,
        end_date: Optional[Union[str, pd.Timestamp, date]] = None,
        *,
        scoring: Optional[ScoringConfigs] = None,
        mapping: Optional[Dict[ScriptKey, TradeID]] = None,
        default: Optional[TradeID] = None,
        fail: bool = False,
        fail_result: ResultsEnum = ResultsEnum.NO_CONTRACTS_FOUND,
    ) -> None:
        """Configure stock routing plus optional options backend.

        Pass ``start_date`` and ``end_date`` for scoring options. Pass
        ``mapping`` / ``default`` / ``fail`` for scripted options harnesses.
        With neither, options picks return a typed miss. Misses carry
        ``ResultsEnum`` only — no free-form fail-reason channel.

        Args:
            start_date: Scoring window start; with ``end_date`` turns on scoring.
            end_date: Scoring window end.
            scoring: ``ScoringConfigs`` for the scoring builder (defaults used
                when None). Copied per request, never mutated.
            mapping: Symbol or (symbol, date) → package id (scripted options).
            default: Fallback package id for scripted options.
            fail: Force every options pick to miss (scripted harness).
            fail_result: ``ResultsEnum`` stamped on scripted misses.

        Raises:
            ValueError: Both scoring dates and scripted inputs were given.
        """
        self.calls: List[OrderRequest] = []
        self.last_order: Optional[Order] = None
        self._fail_result = fail_result
        self._fail = bool(fail)
        self._mapping: Dict[ScriptKey, TradeID] = dict(mapping or {})
        self._default = default
        self.start_date = start_date
        self.end_date = end_date
        self._scoring: Optional[ScoringConfigs] = None
        ## signal_id → preset package (scoring mode); checked before the builder.
        self._presets: Dict[str, Dict[str, Any]] = {}

        use_scoring = start_date is not None and end_date is not None
        use_scripted = mapping is not None or default is not None or fail
        if use_scoring and use_scripted:
            raise ValueError(
                "OrderPicker: pass either scoring dates or scripted mapping/fail, not both"
            )
        if use_scoring:
            self._scoring = scoring if scoring is not None else ScoringConfigs()
            self._options_mode: Optional[str] = "scoring"
        elif use_scripted:
            self._options_mode = "scripted"
        else:
            self._options_mode = None

        logger.info(
            "OrderPicker ready options_mode=%s n_map=%s fail=%s strategy=%s hybrid=%s",
            self._options_mode,
            len(self._mapping),
            self._fail,
            None if self._scoring is None else self._scoring.strategy,
            None if self._scoring is None else self._scoring.hybrid_strategy_enabled,
        )

    @property
    def can_pick_options(self) -> bool:
        """True when an options backend (scoring or scripted) is configured."""
        return self._options_mode is not None

    @property
    def scoring_config(self) -> Optional[ScoringConfigs]:
        """Shared ``ScoringConfigs`` in scoring mode; else None.

        Edits apply to later picks (each pick deep-copies it first).
        """
        return self._scoring

    def register_preset_order(
        self,
        signal_id: str,
        trade_id: Union[str, TradeID],
        date: Union[str, pd.Timestamp, date],
        close_price: float = float("nan"),
        dir: Literal["long", "short"] = "long",
    ) -> None:
        """Force a package for one signal on one session (scoring mode only).

        The preset wins over the builder when both ``signal_id`` and session
        date match the request. Useful for replaying known fills.

        Args:
            signal_id: Signal id the preset matches.
            trade_id: Package id string or ``TradeID``.
            date: Session date the preset is valid for.
            close_price: Optional per-share close stamped into order data.
            dir: Structure direction; sets the formatted quantity sign
                (the picker still returns placeholder quantity 1).

        Raises:
            RuntimeError: Options backend is not scoring.
        """
        if self._options_mode != "scoring":
            raise RuntimeError(
                "register_preset_order requires OrderPicker scoring mode (start_date/end_date)"
            )
        self._presets[str(signal_id)] = {
            "trade_id": TradeID(str(trade_id)),
            "date": pd.Timestamp(to_datetime(date)).date(),
            "close_price": close_price,
            "dir": dir,
        }
        logger.info(
            "OrderPicker preset registered signal_id=%s trade_id=%s date=%s",
            signal_id,
            trade_id,
            self._presets[str(signal_id)]["date"],
        )

    def clear_preset_orders(self) -> None:
        """Drop all registered presets."""
        self._presets = {}

    def pick(self, request: OrderRequest) -> Order:
        """Route by ``request.product`` to stock or options selection.

        Args:
            request: Cash-approved open intent after request hooks.

        Returns:
            Cleaned ``Order`` (success or typed miss).
        """
        self.calls.append(request)
        product = request.product if request.product is not None else Product.STOCK
        if product is Product.STOCK:
            order = self._pick_stock(request)
        else:
            order = self._pick_options(request)
        self.last_order = order
        return order

    def _pick_stock(self, request: OrderRequest) -> Order:
        """Equity ``TradeID`` with empty close/qty placeholders."""
        trade_id = TradeID.for_equity(request.symbol)
        order = Order(
            result=ResultsEnum.SUCCESSFUL,
            data=OrderData(
                trade_id=trade_id,
                long=(),
                short=(),
                close=None,
                quantity=0,
            ),
            signal_id=str(request.signal_id) if request.signal_id is not None else None,
            map_signal_id=str(request.signal_id) if request.signal_id is not None else None,
            date=pd.Timestamp(request.date).date(),
        )
        logger.info(
            "OrderPicker stock symbol=%s trade_id=%s date=%s",
            request.symbol,
            trade_id,
            order.date,
        )
        return order

    def _pick_options(self, request: OrderRequest) -> Order:
        """Scripted table, scoring builder, or typed miss when unconfigured."""
        if self._options_mode == "scripted":
            return self._pick_options_scripted(request)
        if self._options_mode == "scoring":
            return self._pick_options_scoring(request)
        return self._options_miss(request, result=ResultsEnum.UNSUCCESSFUL)

    def _pick_options_scripted(self, request: OrderRequest) -> Order:
        """Table-driven options package for harnesses."""
        if self._fail:
            return self._options_miss(request)

        session = pd.Timestamp(request.date).normalize()
        dated_key: ScriptKey = (request.symbol, session)
        if dated_key in self._mapping:
            return self._options_hit(request, self._mapping[dated_key], how="dated")
        if request.symbol in self._mapping:
            return self._options_hit(request, self._mapping[request.symbol], how="symbol")
        if self._default is not None:
            return self._options_hit(request, self._default, how="default")
        return self._options_miss(request)

    def _preset_payload(self, req: ScoringRequest) -> Optional[Dict[str, Any]]:
        """Return the preset order dict for ``req`` when signal id and date match."""
        if req.signal_id is None:
            return None
        preset = self._presets.get(req.signal_id)
        if preset is None or preset["date"] != req.date.date():
            return None
        trade_id: TradeID = preset["trade_id"]
        data = _order_formatting(
            trade_id=trade_id,
            legs=trade_id.legs,
            close=preset["close_price"],
            dir=preset["dir"],
        )
        return {"result": ResultsEnum.SUCCESSFUL.value, "data": data}

    def _score_once(
        self,
        req: ScoringRequest,
        budget: float,
        strategy: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Run the builder once on a private config copy.

        Args:
            req: Resolved chain query.
            budget: Dollar budget; per-share mid cap is ``budget / 100``.
            strategy: Override ``vertical`` / ``naked`` for a hybrid retry.

        Returns:
            EVD-shaped order dict from ``order_builder``.
        """
        assert self._scoring is not None
        configs = deepcopy(self._scoring)
        ## Never consider structures priced above what the budget can buy.
        configs.mid_upper_limit = float(budget) / 100.0
        if strategy is not None:
            configs.strategy = strategy
        return order_builder(req=req, configs=configs)

    def _pick_options_scoring(self, request: OrderRequest) -> Order:
        """Preset or lifted scoring builder → cleaned ``Order``."""
        assert self._scoring is not None
        req = to_scoring_request(request)

        # --- preset short-circuit ---
        payload = self._preset_payload(req)
        if payload is not None:
            logger.info(
                "OrderPicker preset hit symbol=%s signal_id=%s trade_id=%s",
                req.symbol,
                req.signal_id,
                payload["data"]["trade_id"],
            )
            payload["data"]["quantity"] = 1
        else:
            logger.info(
                "OrderPicker scoring symbol=%s date=%s option_type=%s budget=%s strategy=%s",
                req.symbol,
                req.date.date(),
                req.option_type,
                request.budget,
                self._scoring.strategy,
            )
            try:
                payload = self._score_once(req, request.budget)
                # --- hybrid fallback: one retry with the other structure ---
                if order_failed(payload) and self._scoring.hybrid_strategy_enabled:
                    reverse = "naked" if self._scoring.strategy == "vertical" else "vertical"
                    logger.warning(
                        "OrderPicker primary strategy=%s missed result=%s; retrying with %s",
                        self._scoring.strategy,
                        payload.get("result"),
                        reverse,
                    )
                    payload = self._score_once(req, request.budget, strategy=reverse)
            except Exception as exc:  # noqa: BLE001 — selection failure becomes typed miss
                logger.warning(
                    "OrderPicker scoring raised symbol=%s error=%s",
                    request.symbol,
                    exc,
                )
                return self._options_miss(request, result=ResultsEnum.UNSUCCESSFUL)
            ## Placeholder qty; RiskManager sizing owns the real count.
            if not order_failed(payload):
                payload["data"]["quantity"] = 1

        payload["signal_id"] = req.signal_id
        payload["map_signal_id"] = req.signal_id
        payload["date"] = req.date.date()
        order = from_picker_dict(payload)
        logger.info(
            "OrderPicker scoring result=%s trade_id=%s ok=%s",
            order.result.value,
            order.data.trade_id,
            order.ok,
        )
        return order

    def _options_hit(self, request: OrderRequest, trade_id: TradeID, *, how: str) -> Order:
        """Successful scripted options ``Order``."""
        order = Order(
            result=ResultsEnum.SUCCESSFUL,
            data=order_data_from_trade_id(trade_id, quantity=1),
            signal_id=str(request.signal_id) if request.signal_id is not None else None,
            map_signal_id=str(request.signal_id) if request.signal_id is not None else None,
            date=pd.Timestamp(request.date).date(),
        )
        logger.info(
            "OrderPicker scripted hit how=%s symbol=%s trade_id=%s",
            how,
            request.symbol,
            trade_id,
        )
        return order

    def _options_miss(
        self,
        request: OrderRequest,
        *,
        result: Optional[ResultsEnum] = None,
    ) -> Order:
        """Typed options miss ``Order`` (``ResultsEnum`` is the reason)."""
        miss_result = result if result is not None else self._fail_result
        order = Order(
            result=miss_result,
            data=OrderData(),
            signal_id=str(request.signal_id) if request.signal_id is not None else None,
            map_signal_id=str(request.signal_id) if request.signal_id is not None else None,
            date=pd.Timestamp(request.date).date(),
        )
        logger.info(
            "OrderPicker options miss symbol=%s date=%s result=%s",
            request.symbol,
            pd.Timestamp(request.date).date(),
            order.result.value,
        )
        return order
