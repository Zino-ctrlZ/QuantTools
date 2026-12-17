"""Order-picker protocol: ``OrderRequest`` → cleaned picker ``Order``.

Core Classes:
    OrderPickerBase: Abstract picker; one concrete ``OrderPicker`` routes by product.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

from trade.backtester_.event_driven.dataclasses.order import Order
from trade.backtester_.event_driven.dataclasses.order_request import OrderRequest


class OrderPickerBase(ABC):
    """Select an instrument for an open request (stock or options).

    Concrete ``OrderPicker`` routes on ``request.product``. Always returns a
    cleaned ``Order``. RiskManager opens only when ``order.ok``; discard
    placeholder ``data.quantity`` / ``data.close``. On failure,
    ``_handle_failed_order`` runs outside ``pick``.
    """

    @abstractmethod
    def pick(self, request: OrderRequest) -> Order:
        """Resolve selection for ``request`` (product-aware).

        Args:
            request: Cash-approved open intent (after ``on_new_order_request``).

        Returns:
            ``Order`` with ``ok`` True on success, or a typed miss.
        """
