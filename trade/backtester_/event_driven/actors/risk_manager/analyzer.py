"""Open-path ``PositionAnalyzer``: fan-out to cogs (EVD contract, new types).

Orchestrates ``on_new_order_request``, ``on_failed_order``, and
``on_new_position``. Held-lot ``analyze`` is S8.6.

Core Classes:
    PositionAnalyzer: Registers cogs and runs open hooks in registration order.
"""

from __future__ import annotations

from typing import Dict, Iterable, List

from trade.backtester_.event_driven.actors.risk_manager.base_cog import BaseCog
from trade.backtester_.event_driven.dataclasses.new_position import NewPositionState
from trade.backtester_.event_driven.dataclasses.order import Order
from trade.backtester_.event_driven.dataclasses.order_request import OrderRequest
from trade.helpers.Logging import setup_logger

logger = setup_logger(__name__)


class PositionAnalyzer:
    """Run enabled cogs on new order requests, failed picks, and new positions.

    Cogs mutate the passed objects in place. Registration order is call order.
    Duplicate cog names raise at construction / ``add_cog``.
    """

    def __init__(self, cogs: Iterable[BaseCog] = ()) -> None:
        """Register zero or more cogs.

        Args:
            cogs: Initial cog instances (unique ``name`` each).

        Raises:
            TypeError: A member is not a ``BaseCog``.
            ValueError: Duplicate cog name.
        """
        self._cogs: Dict[str, BaseCog] = {}
        for cog in cogs:
            self.add_cog(cog)
        logger.info(
            "PositionAnalyzer ready n_cogs=%s names=%s",
            len(self._cogs),
            list(self._cogs.keys()),
        )

    @property
    def cogs(self) -> List[BaseCog]:
        """Registered cogs in registration order."""
        return list(self._cogs.values())

    def add_cog(self, cog: BaseCog) -> None:
        """Register one cog.

        Args:
            cog: Cog to add.

        Raises:
            TypeError: ``cog`` is not a ``BaseCog``.
            ValueError: Name already registered.
        """
        if not isinstance(cog, BaseCog):
            raise TypeError(f"All cogs must subclass BaseCog; got {type(cog)!r}")
        if cog.name in self._cogs:
            raise ValueError(f"Duplicate cog name detected: {cog.name}")
        self._cogs[cog.name] = cog
        logger.info("PositionAnalyzer registered cog=%s enabled=%s", cog.name, cog.enabled)

    def remove_cog(self, cog_name: str) -> None:
        """Drop a cog by name.

        Args:
            cog_name: Registry key.

        Raises:
            KeyError: Unknown name.
        """
        if cog_name not in self._cogs:
            raise KeyError(f"Cog with name {cog_name} not found.")
        del self._cogs[cog_name]
        logger.info("PositionAnalyzer removed cog=%s", cog_name)

    def clear_cogs(self) -> None:
        """Remove every registered cog."""
        self._cogs.clear()
        logger.info("PositionAnalyzer cleared all cogs")

    def _iter_active_cogs(self) -> Iterable[BaseCog]:
        """Yield enabled cogs in registration order."""
        for cog in self._cogs.values():
            if cog.enabled:
                yield cog

    def on_new_order_request(self, request: OrderRequest) -> OrderRequest:
        """Fan out to enabled cogs before instrument resolve.

        Args:
            request: Mutable open intent.

        Returns:
            The same ``request`` after all active cogs ran.
        """
        for cog in self._iter_active_cogs():
            cog.on_new_order_request(request)
        return request

    def on_failed_order(self, request: OrderRequest, order: Order) -> OrderRequest:
        """Fan out to enabled cogs when picker selection fails.

        Called from RiskManager ``_handle_failed_order`` (outside ``pick``).
        Cogs may flip ``request.product`` to ``Product.STOCK`` to request a
        stock retry; otherwise RiskManager journals a skip (unless
        ``fallback_to_stock`` is on).

        Args:
            request: Open intent that failed selection (mutable).
            order: Failed picker ``Order`` (typed ``result``, optional metrics).

        Returns:
            The same ``request`` after all active cogs ran.
        """
        for cog in self._iter_active_cogs():
            cog.on_failed_order(request, order)
        logger.info(
            "PositionAnalyzer on_failed_order result=%s signal_id=%s n_cogs=%s",
            order.result.value,
            order.signal_id,
            sum(1 for _ in self._iter_active_cogs()),
        )
        return request

    def on_new_position(self, state: NewPositionState) -> NewPositionState:
        """Fan out to enabled cogs after close is known.

        Args:
            state: Mutable sized open state.

        Returns:
            The same ``state`` after all active cogs ran.
        """
        for cog in self._iter_active_cogs():
            cog.on_new_position(state)
        return state
