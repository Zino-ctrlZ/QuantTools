"""Mutable post-resolve open state sized by ``PositionAnalyzer`` cogs.

Built after ``TradeID`` resolve and a market ``close`` print; cogs adjust
``quantity`` / ``notional`` in ``on_new_position`` before ``OrderEvent`` emit.

Core Dataclasses:
    NewPositionState: Request + trade id + close + sized open fields.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from trade.backtester_.event_driven.dataclasses.order_request import OrderRequest
from trade.backtester_.event_driven.ids import TradeID
from trade.backtester_.event_driven.portfolio import PortfolioView
from trade.helpers.helper_types import DataclassAssignmentValidationMixin


@dataclass
class NewPositionState(DataclassAssignmentValidationMixin):
    """Open candidate after instrument resolve, before ``OrderEvent``.

    Optional ``symbol`` / ``limits`` stay for EVD-shaped adapter compatibility;
    the stock open path does not require them.

    Attributes:
        trade_id: Resolved instrument (equity id or option package).
        request: The (possibly cog-mutated) ``OrderRequest``.
        close: Session print used for sizing (equity or option).
        portfolio: Same read-only view as on the request (cog convenience).
        quantity: Package or share quantity; 0 means broker sizes from notional.
        notional: Dollar size for the open; stock default uses ``request.budget``.
        symbol: Optional display ticker (defaults unset; use ``request.symbol``).
        limits: Optional entry-limit bag (review / options later).
    """

    trade_id: TradeID
    request: OrderRequest
    close: float
    portfolio: PortfolioView
    quantity: float = 0.0
    notional: float = 0.0
    ## --- EVD-shaped optionals (compat; stock path leaves unset) ---
    symbol: Optional[str] = None
    limits: Optional[object] = None
