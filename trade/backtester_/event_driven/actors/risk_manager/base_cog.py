"""Minimal cog base for open-path hooks (EVD ``BaseCog`` gist).

Cogs mutate ``OrderRequest`` / ``NewPositionState`` in place. ``on_failed_order``
runs when the picker returns a non-ok ``Order``, before ``NewPositionState``.
Held-lot review ``analyze`` lands in S8.6.

Not an ``ABC``: every hook has a usable no-op default, so subclasses are not
forced to override anything (Ruff B024).

Core Classes:
    BaseCog: Named, enable-flagged hook with no-op open methods.
"""

from __future__ import annotations

from trade.backtester_.event_driven.dataclasses.new_position import NewPositionState
from trade.backtester_.event_driven.dataclasses.order import Order
from trade.backtester_.event_driven.dataclasses.order_request import OrderRequest


class BaseCog:
    """One analysis unit registered on ``PositionAnalyzer``.

    Args used at init are stored for the run. Subclasses override the open
    hooks to adjust budget or size; disabled cogs are skipped by the analyzer.
    """

    def __init__(self, name: str, *, enabled: bool = True) -> None:
        """Store cog identity and enable flag.

        Args:
            name: Unique name inside one analyzer.
            enabled: When False, the analyzer skips this cog.
        """
        self._name = name
        self._enabled = bool(enabled)

    @property
    def name(self) -> str:
        """Stable cog id used as the analyzer registry key."""
        return self._name

    @property
    def enabled(self) -> bool:
        """Whether the analyzer should call this cog."""
        return self._enabled

    def on_new_order_request(self, request: OrderRequest) -> None:
        """Adjust ``request`` in place before trade-id resolve (default: no-op).

        Args:
            request: Mutable open intent; cogs may change ``budget`` and peers.
        """
        return None

    def on_failed_order(self, request: OrderRequest, order: Order) -> None:
        """React to a failed picker ``Order`` before position state (default: no-op).

        Called when ``Order.ok`` is False, via RiskManager ``_handle_failed_order``
        (outside the pick itself). Cogs may flip ``request.product`` to
        ``Product.STOCK`` to ask for a stock retry, or leave the request alone
        for a skip. When ``fallback_to_stock`` is on, RiskManager retries stock
        even without a cog change.

        Args:
            request: Open intent that failed selection (mutable).
            order: Failed picker result (``result`` / metrics for debug).
        """
        return None

    def on_new_position(self, state: NewPositionState) -> None:
        """Adjust ``state`` in place after close is known (default: no-op).

        Args:
            state: Mutable sized open; cogs may change ``quantity`` / ``notional``.
        """
        return None
