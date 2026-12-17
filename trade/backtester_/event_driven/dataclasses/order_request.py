"""Mutable open-intent record passed through ``PositionAnalyzer`` cogs.

Built before instrument resolve; adjusted by ``on_new_order_request``.

Core Dataclasses:
    OrderRequest: Budget, side, ids, and a portfolio view for one pending open.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Optional, Union

import pandas as pd

from trade.backtester_.event_driven.enums import Product, SignalTypes
from trade.backtester_.event_driven.ids import SignalID
from trade.backtester_.event_driven.portfolio import PortfolioView
from trade.helpers.helper_types import DataclassAssignmentValidationMixin


@dataclass
class OrderRequest(DataclassAssignmentValidationMixin):
    """Cash-approved open intent before trade-id resolve and sizing.

    Cogs may mutate fields in place during ``on_new_order_request`` (for example
    ``budget``). ``portfolio`` is read-only context for occupancy / equity checks.

    Optional EVD-shaped fields (``direction``, ``option_type``, spots, …) stay
    for adapter / cog compatibility; the stock open path does not fill them yet.

    Attributes:
        date: Session date for the open.
        symbol: Underlier / ticker.
        strategy_key: Portfolio child id.
        side: +1 long / -1 short (same as ``SignalEvent.side``).
        budget: Approved dollar size after buying-power rules.
        signal_id: Signal id for the open.
        multiplier: Strategy size multiplier.
        bar_index: Strategy bar index on the signal date.
        parent_event_id: Originating ``SignalEvent`` id.
        portfolio: Read-only portfolio view for cog decisions.
        product: Sleeve for this open (stamped from RiskManager; cogs may flip
            to ``Product.STOCK`` after a failed options pick to request retry).
        direction: Optional LONG/SHORT thesis (EVD compat; unset on stock path).
        option_type: Optional ``c`` / ``p`` (options / picker later).
        max_close: Optional premium ceiling (options / picker).
        spot: Optional underlier print.
        chain_spot: Optional chain spot.
        is_tick_cash_scaled: Whether budget was scaled by contract size.
        delta_lmt: Optional delta cap for sizing cogs.
    """

    date: pd.Timestamp
    symbol: str
    strategy_key: str
    side: int
    budget: float
    signal_id: Optional[Union[SignalID, str]]
    multiplier: float
    bar_index: int
    parent_event_id: Optional[int]
    portfolio: PortfolioView
    ## --- sleeve + EVD-shaped optionals ---
    product: Optional[Product] = None
    direction: Optional[SignalTypes] = None
    option_type: Optional[Literal["c", "p"]] = None
    max_close: Optional[float] = None
    spot: Optional[float] = None
    chain_spot: Optional[float] = None
    is_tick_cash_scaled: bool = False
    delta_lmt: Optional[float] = None
