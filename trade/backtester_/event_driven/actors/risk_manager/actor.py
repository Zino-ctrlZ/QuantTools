"""Bus actor: SignalEvent → OrderEvent via request + PositionAnalyzer hooks.

Open path is always the same route regardless of sleeve:

``OrderRequest`` → ``OrderPicker.pick`` → ``Order`` / ``OrderData`` →
(``on_failed_order`` on miss) → close → ``NewPositionState`` →
``on_new_position`` → ``OrderEvent``.

One ``OrderPicker`` routes stock vs options from ``request.product``. Failed
picks run ``_handle_failed_order`` outside the pick; optional stock retry via
``fallback_to_stock`` or a cog flipping ``request.product`` to STOCK (same
picker, stock branch).

Core Classes:
    RiskManager: ``SignalEvent`` listener; owns the shared open shell.
"""

from __future__ import annotations

import math
from typing import Iterator, List, Optional, Type, Union

from trade.backtester_.event_driven.actors.base import RiskManagerBase, RunContext
from trade.backtester_.event_driven.actors.risk_manager.analyzer import PositionAnalyzer
from trade.backtester_.event_driven.actors.risk_manager.order_planner import OrderPlanner
from trade.backtester_.event_driven.actors.risk_manager.picker.base import OrderPickerBase
from trade.backtester_.event_driven.actors.risk_manager.picker.order_picker import OrderPicker
from trade.backtester_.event_driven.cash import SharedCash
from trade.backtester_.event_driven.data import BacktestMarketData
from trade.backtester_.event_driven.dataclasses.new_position import NewPositionState
from trade.backtester_.event_driven.dataclasses.order import Order
from trade.backtester_.event_driven.dataclasses.order_request import OrderRequest
from trade.backtester_.event_driven.enums import (
    ErrorPolicy,
    FillDirection,
    PositionEffect,
    Product,
    SignalTypes,
)
from trade.backtester_.event_driven.events import Event, OrderEvent, SignalEvent
from trade.backtester_.event_driven.ids import StrategyKey, TradeID
from trade.backtester_.event_driven.market_data import MarketData
from trade.backtester_.event_driven.portfolio import Portfolio, PortfolioView
from trade.helpers.Logging import setup_logger

logger = setup_logger(__name__)


class RiskManager(RiskManagerBase):
    """Turn due signals into orders through the shared open shell.

    Every open goes through one ``OrderPicker``. ``product`` is stamped onto
    each ``OrderRequest`` so the picker can route stock vs options. Empty
    analyzer keeps SharedCash ``budget`` as the open notional (stock) or
    whole-package size after per-leg commission (options).
    """

    def __init__(
        self,
        cash: SharedCash,
        portfolio: Union[Portfolio, PortfolioView],
        market: MarketData,
        market_data: BacktestMarketData,
        analyzer: Optional[PositionAnalyzer] = None,
        *,
        product: Product = Product.STOCK,
        picker: Optional[OrderPickerBase] = None,
        option_commission_per_leg: float = 0.65,
        error_policy: ErrorPolicy = ErrorPolicy.STOP,
        fallback_to_stock: bool = False,
    ) -> None:
        """Wire cash, views, bars, closes, analyzer, and picker.

        Args:
            cash: Shared cash door for sizing / skip journal.
            portfolio: Live portfolio or read-only view.
            market: Read-only strategy bars (admit checks).
            market_data: Run-owned closes by ``TradeID``.
            analyzer: Open-path analyzer; None builds an empty ``PositionAnalyzer``.
            product: Default sleeve (config, not the signal). Stamped onto each
                ``OrderRequest``; cogs may flip it after a failed pick.
                Engine compose passes ``EngineConfig.product``.
            picker: Product-aware picker. Defaults to ``OrderPicker()`` (stock
                branch). Engine compose builds a scoring picker when
                ``EngineConfig.product`` is ``OPTIONS``; tests may still pass a
                scripted or preset picker explicitly.
            option_commission_per_leg: Flat dollars per contract per option leg
                used when sizing whole packages (must match ``FillBroker``).
            error_policy: On a missing market close, ``STOP`` raises and
                ``LOG_AND_CONTINUE`` journals a skip (mirrors ``FillBroker``).
            fallback_to_stock: When True, a failed options pick retries once
                through the same picker on the stock branch after
                ``on_failed_order`` cogs run. Engine compose passes
                ``EngineConfig.fallback_to_stock``. Off by default.

        Raises:
            ValueError: Options product without an options-capable picker, or
                negative commission.
        """
        if option_commission_per_leg < 0:
            raise ValueError("option_commission_per_leg must be >= 0")
        resolved: OrderPickerBase = picker if picker is not None else OrderPicker()
        if product is Product.OPTIONS:
            can_options = getattr(resolved, "can_pick_options", True)
            if not can_options:
                raise ValueError(
                    "product=OPTIONS requires an OrderPicker configured for options "
                    "(scoring dates or scripted mapping)"
                )
        self._cash = cash
        self._planner = OrderPlanner(cash, portfolio, market)
        self._portfolio = portfolio if isinstance(portfolio, PortfolioView) else PortfolioView(portfolio)
        self._market_data = market_data
        self._analyzer = analyzer if analyzer is not None else PositionAnalyzer()
        self._product = product
        self._picker = resolved
        self._option_commission_per_leg = float(option_commission_per_leg)
        self._error_policy = error_policy
        self._fallback_to_stock = bool(fallback_to_stock)
        logger.info(
            "RiskManager ready product=%s planner=%s analyzer_cogs=%s picker=%s "
            "option_commission_per_leg=%s error_policy=%s fallback_to_stock=%s",
            product.value,
            type(self._planner).__name__,
            len(self._analyzer.cogs),
            type(self._picker).__name__,
            self._option_commission_per_leg,
            error_policy.value,
            self._fallback_to_stock,
        )

    @property
    def analyzer(self) -> PositionAnalyzer:
        """Position analyzer used on the open path."""
        return self._analyzer

    @property
    def product(self) -> Product:
        """Configured default product sleeve for open resolve."""
        return self._product

    @property
    def picker(self) -> OrderPickerBase:
        """Primary picker used on every open."""
        return self._picker

    @property
    def fallback_to_stock(self) -> bool:
        """Whether failed options picks retry as stock after failed-order cogs."""
        return self._fallback_to_stock

    def listens_to(self) -> List[Type[Event]]:
        """Handle signal events."""
        return [SignalEvent]

    def on_event(self, event: Event, ctx: RunContext) -> Optional[Iterator[OrderEvent]]:
        """Route a signal into ``analyze_signal``."""
        if not isinstance(event, SignalEvent):
            return None
        return self.analyze_signal(event, ctx)

    def analyze_signal(self, signal: SignalEvent, ctx: RunContext) -> Iterator[OrderEvent]:
        """Admit, hook, pick, size, and emit for one signal.

        Args:
            signal: Due open or close intent.
            ctx: Run context for today.

        Yields:
            Zero or one ``OrderEvent``.
        """
        if signal.pos_effect is PositionEffect.CLOSE:
            yield from self._planner.plan_close(signal, ctx)
            return

        ## 1–2 admit + build OrderRequest (cash / side / caps)
        request = self._planner.build_request(signal, ctx)
        if request is None:
            return

        ## Stamp sleeve so cogs / failed-order retry can read and flip it.
        if request.product is None:
            request.product = self._product

        ## Fill EVD-shaped optionals when options (picker may read them later).
        self._stamp_option_request_fields(request)

        ## 3 shared hook (EVD PositionAnalyzer contract)
        request = self._analyzer.on_new_order_request(request)
        if float(request.budget) <= 0:
            logger.info(
                "RiskManager skip open after request hooks budget=%s key=%s",
                request.budget,
                request.strategy_key,
            )
            return

        ## 4 always: OrderRequest → picker → Order / OrderData
        picked = self._picker.pick(request)
        if not picked.ok or picked.data.trade_id is None:
            ## Failed-order path lives outside pick; may retry as stock.
            picked_or_none = self._handle_failed_order(request, picked, ctx)
            if picked_or_none is None:
                return
            picked = picked_or_none

        trade_id = picked.data.trade_id
        assert trade_id is not None  ## guarded by ok / handle retry
        logger.info(
            "RiskManager resolved key=%s trade_id=%s result=%s product=%s",
            request.strategy_key,
            trade_id,
            picked.result.value,
            self._effective_product(request).value,
        )

        ## 5 close print for sizing (engine re-reads BMD; ignore picker placeholder qty)
        close = self._market_data.close(trade_id, ctx.today)
        if close is None:
            ## Exact-date miss: never invent a price. Policy chooses raise vs skip.
            message = (
                f"Missing market close for {request.symbol!r} on {ctx.today.date()} "
                f"(strategy {request.strategy_key!r})"
            )
            if self._error_policy is ErrorPolicy.STOP:
                raise KeyError(message)
            self._journal_skip(
                ctx,
                request,
                reason="missing market close",
                requested_notional=float(request.budget),
            )
            logger.info(
                "RiskManager skip open missing close trade_id=%s date=%s",
                trade_id,
                ctx.today.date(),
            )
            return
        if float(close) <= 0:
            self._journal_skip(
                ctx,
                request,
                reason="non-positive market close",
                requested_notional=float(request.budget),
            )
            logger.info(
                "RiskManager skip open non-positive close trade_id=%s close=%s date=%s",
                trade_id,
                close,
                ctx.today.date(),
            )
            return

        ## 6–7 NewPositionState + shared sizing hook
        state = NewPositionState(
            trade_id=trade_id,
            request=request,
            close=float(close),
            portfolio=self._portfolio,
            quantity=0.0,
            notional=0.0,
            symbol=request.symbol,
        )
        state = self._analyzer.on_new_position(state)
        self._apply_default_size(state)
        if float(state.notional) <= 0 and float(state.quantity) <= 0:
            logger.info(
                "RiskManager skip open zero size key=%s trade_id=%s",
                request.strategy_key,
                trade_id,
            )
            return

        ## 8 emit
        yield OrderEvent(
            event_id=ctx.alloc_id(),
            parent_event_id=signal.event_id,
            datetime=ctx.today,
            strategy_key=request.strategy_key,
            ticker=signal.ticker,
            direction=FillDirection.BUY,
            quantity=float(state.quantity),
            notional=float(state.notional),
            pos_effect=PositionEffect.OPEN,
            side=signal.side,
            signal_id=signal.signal_id,
            multiplier=signal.multiplier,
            bar_index=signal.bar_index,
            trade_id=trade_id,
        )

    def _handle_failed_order(
        self,
        request: OrderRequest,
        order: Order,
        ctx: RunContext,
    ) -> Optional[Order]:
        """Run failed-order cogs, optionally retry as stock, else journal skip.

        Lives outside the picker call so cogs can flip ``request.product`` to
        ``Product.STOCK`` (or ``fallback_to_stock`` can force that retry) without
        nesting retry logic inside ``pick``.

        Args:
            request: Open intent that failed selection (mutable).
            order: Failed primary picker ``Order``.
            ctx: Run context for the skip journal date.

        Returns:
            A successful retry ``Order``, or None after journaling a skip.
        """
        primary_product = self._effective_product(request)
        ## Typed miss reason only — ResultsEnum on the Order, not a free-form string.
        reason = order.result.value

        ## Cog hook before any retry / journal (may flip request.product).
        self._analyzer.on_failed_order(request, order)

        want_stock_retry = (
            primary_product is Product.OPTIONS
            and (
                self._fallback_to_stock
                or request.product is Product.STOCK
            )
        )
        if want_stock_retry:
            request.product = Product.STOCK
            ## Same picker; product stamp selects the stock branch.
            retry = self._picker.pick(request)
            if retry.ok and retry.data.trade_id is not None:
                logger.info(
                    "RiskManager stock fallback after options miss key=%s "
                    "symbol=%s prior_reason=%s trade_id=%s",
                    request.strategy_key,
                    request.symbol,
                    reason,
                    retry.data.trade_id,
                )
                return retry
            reason = f"{reason}; stock fallback also failed ({retry.result.value})"

        self._journal_skip(
            ctx,
            request,
            reason=str(reason),
            requested_notional=float(request.budget),
        )
        logger.info(
            "RiskManager skip open picker miss key=%s symbol=%s reason=%s "
            "metrics=%s scores=%s",
            request.strategy_key,
            request.symbol,
            reason,
            order.metrics,
            order.scores,
        )
        return None

    def _effective_product(self, request: OrderRequest) -> Product:
        """Sleeve for this open: request stamp, else RiskManager default."""
        if request.product is not None:
            return request.product
        return self._product

    def _stamp_option_request_fields(self, request: OrderRequest) -> None:
        """Set direction / option_type / spots on options opens when still unset."""
        if self._effective_product(request) is not Product.OPTIONS:
            return
        if request.direction is None:
            request.direction = SignalTypes.LONG if int(request.side) > 0 else SignalTypes.SHORT
        if request.option_type is None:
            ## Long thesis → call package; short thesis → put package (EVD convention).
            request.option_type = "c" if int(request.side) > 0 else "p"
        ## EVD scoring needs chain_spot; stamp equity close when still missing.
        if request.spot is None or request.chain_spot is None:
            equity_close = self._market_data.close(
                TradeID.for_equity(request.symbol),
                request.date,
            )
            if equity_close is not None:
                if request.spot is None:
                    request.spot = float(equity_close)
                if request.chain_spot is None:
                    request.chain_spot = float(equity_close)

    def _journal_skip(
        self,
        ctx: RunContext,
        request: OrderRequest,
        *,
        reason: str,
        requested_notional: float,
    ) -> None:
        """Record an open skip on the shared cash account."""
        self._cash.account.record_skip(
            ctx.today,
            StrategyKey(request.strategy_key),
            requested_notional=requested_notional,
            filled_notional=0.0,
            reason=reason,
        )

    def _apply_default_size(self, state: NewPositionState) -> None:
        """Fill notional / quantity when cogs left size unset.

        Stock: budget dollars as notional (broker derives fractional shares).
        Options: largest whole package count that fits budget after per-leg
        commission (premium is already per-contract from the option source).
        Sleeve comes from ``state.request.product`` (supports stock fallback).
        """
        product = self._effective_product(state.request)
        if float(state.notional) > 0 and float(state.quantity) > 0:
            return
        if float(state.quantity) > 0 and float(state.notional) <= 0:
            state.notional = float(state.quantity) * float(state.close)
            return
        if float(state.notional) > 0 and float(state.quantity) <= 0:
            if product is Product.OPTIONS:
                ## Broker will floor notional/close; stamp whole qty here too.
                qty = math.floor(float(state.notional) / float(state.close)) if state.close else 0
                state.quantity = float(qty)
                state.notional = float(qty) * float(state.close)
            return

        budget = float(state.request.budget)
        if product is not Product.OPTIONS:
            ## Default stock: SharedCash budget is the open notional.
            state.notional = budget
            return

        ## Options: floor(budget / (close + commission_per_package)).
        close = float(state.close)
        legs = int(state.trade_id.option_leg_count)
        cost_per = close + self._option_commission_per_leg * float(legs)
        if cost_per <= 0:
            state.quantity = 0.0
            state.notional = 0.0
            return
        qty = int(math.floor(budget / cost_per))
        state.quantity = float(qty)
        state.notional = float(qty) * close
        logger.info(
            "RiskManager option size qty=%s notional=%s close=%s cost_per=%s budget=%s",
            qty,
            state.notional,
            close,
            cost_per,
            budget,
        )
