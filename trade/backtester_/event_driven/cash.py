"""Shared cash door for the event-driven backtester.

``SharedCash`` wraps the simulator ``Account`` so sizing and cash mutation stay
in one place. ``cash_flow`` is the only function that applies direction sign and
contract size to a fill.

Core Classes:
    SharedCash: Single cash ledger over one simulator Account.

Core Dataclasses:
    CashEntry: One cash-ledger row (design map name: CashLedger entry).

Core Functions:
    cash_flow: Signed cash change for a fill.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

import pandas as pd

from trade.backtester_.event_driven.enums import CashReason, Direction
from trade.backtester_.simulator.broker.account import Account
from trade.backtester_.simulator.core import BuyingPowerPolicy, PendingOrder
from trade.helpers.Logging import setup_logger
from trade.helpers.helper_types import FrozenTypeValidationMixin

logger = setup_logger(__name__)


def cash_flow(
    direction: Direction,
    quantity: float,
    price: float,
    contract_size: float = 1.0,
) -> float:
    """Return the signed cash change for a fill.

    Buys remove cash (negative); sells add cash (positive). This is the only
    place direction sign and contract size are applied to cash maths.

    Args:
        direction: Buy or sell.
        quantity: Absolute units filled (always positive).
        price: Fill price per unit.
        contract_size: Multiplier on notional (stocks default to 1).

    Returns:
        Signed dollars to add to the cash ledger (negative for buys).
    """
    sign = -1.0 if direction is Direction.BUY else 1.0
    return sign * float(quantity) * float(price) * float(contract_size)


@dataclass(frozen=True)
class CashEntry(FrozenTypeValidationMixin):
    """One row in the cash ledger (CLASS_DESIGN ``CashLedger`` entry).

    Every debit or credit through ``SharedCash`` appends one of these so you
    can audit why cash moved (fill buy/sell now; commission, dividend, and
    other reasons later) without reading the live Account balance alone.

    Attributes:
        date: When the cash moved.
        amount: Signed dollars (negative = outflow).
        reason: Why the row was written.
        strategy_key: Strategy that caused the movement.
    """

    date: pd.Timestamp
    amount: float
    reason: CashReason
    strategy_key: str


class SharedCash:
    """The only door that changes cash for a run.

    Wraps a simulator ``Account`` for sizing rules and the live balance, and
    keeps a parallel ``CashEntry`` ledger for auditability.
    """

    def __init__(self, account: Account) -> None:
        """Attach to an Account and start an empty ledger.

        Args:
            account: Simulator account that owns the live cash balance.
        """
        self._account = account
        self._ledger: List[CashEntry] = []
        logger.info(
            "SharedCash init capital=%s trade_size=%s",
            account.initial_capital,
            account.trade_size,
        )

    @property
    def account(self) -> Account:
        """Underlying simulator account (sizing rules and skip list)."""
        return self._account

    @property
    def total_cash(self) -> float:
        """Live cash balance."""
        return float(self._account.cash)

    @property
    def ledger(self) -> List[CashEntry]:
        """Copy of cash ledger rows in write order."""
        return list(self._ledger)

    def reset(self) -> None:
        """Restore account cash and clear the ledger."""
        self._account.reset()
        self._ledger = []

    def resolve_notional(self, equity: float, multiplier: float = 1.0) -> float:
        """Target dollar size before buying-power caps.

        Args:
            equity: Current portfolio equity.
            multiplier: Signal leverage multiplier.

        Returns:
            Dollar notional to attempt.
        """
        return self._account.resolve_notional(equity, multiplier)

    def transaction_costs(self, notional: float) -> tuple[float, float]:
        """Commission and slippage dollars for a fill notional.

        Args:
            notional: Absolute dollar size of the fill.

        Returns:
            ``(commission, slippage)`` cash costs (not yet debited).
        """
        return self._account.transaction_costs(notional)

    def apply_buying_power(
        self,
        order: PendingOrder,
        ts: pd.Timestamp,
        notional: float,
        *,
        equity: float,
        gross_exposure: float,
    ) -> float:
        """Fit an open inside Account capital limits.

        Args:
            order: Pending open being sized.
            ts: Fill date.
            notional: Requested dollar size.
            equity: Current equity.
            gross_exposure: Current gross position size.

        Returns:
            Allowed notional, or 0.0 when skipped.
        """
        return self._account.apply_buying_power(
            order, ts, notional, equity=equity, gross_exposure=gross_exposure
        )

    def debit(
        self,
        amount: float,
        *,
        date: pd.Timestamp,
        reason: CashReason,
        strategy_key: str,
    ) -> None:
        """Remove dollars from cash and append a ledger row.

        Args:
            amount: Positive dollars to remove.
            date: Movement date.
            reason: Ledger reason.
            strategy_key: Strategy that caused the debit.
        """
        self._account.debit(float(amount))
        self._ledger.append(
            CashEntry(date=date, amount=-float(amount), reason=reason, strategy_key=strategy_key)
        )

    def credit(
        self,
        amount: float,
        *,
        date: pd.Timestamp,
        reason: CashReason,
        strategy_key: str,
    ) -> None:
        """Add dollars to cash and append a ledger row.

        Args:
            amount: Positive dollars to add.
            date: Movement date.
            reason: Ledger reason.
            strategy_key: Strategy that caused the credit.
        """
        self._account.credit(float(amount))
        self._ledger.append(
            CashEntry(date=date, amount=float(amount), reason=reason, strategy_key=strategy_key)
        )

    def apply_cash_flow(
        self,
        flow: float,
        *,
        date: pd.Timestamp,
        reason: CashReason,
        strategy_key: str,
    ) -> None:
        """Apply a signed ``cash_flow`` result to the account and ledger.

        Args:
            flow: Signed dollars from ``cash_flow`` (negative = buy).
            date: Movement date.
            reason: Ledger reason.
            strategy_key: Strategy that caused the flow.
        """
        if flow < 0:
            self.debit(-flow, date=date, reason=reason, strategy_key=strategy_key)
        elif flow > 0:
            self.credit(flow, date=date, reason=reason, strategy_key=strategy_key)


def build_shared_cash(
    *,
    initial_cash: float,
    trade_size: Optional[float] = None,
    percent_of_capital: Optional[float] = None,
    min_cash: Optional[float] = 0.0,
    buying_power_policy: BuyingPowerPolicy = BuyingPowerPolicy.SKIP,
    commission_pct: float = 0.0,
    slippage_pct: float = 0.0,
) -> SharedCash:
    """Build a SharedCash over a fresh Account.

    Args:
        initial_cash: Starting capital.
        trade_size: Fixed dollar size, or None when using percent.
        percent_of_capital: Fraction of equity, or None when using trade_size.
        min_cash: Cash floor after longs.
        buying_power_policy: Skip or scale opens that breach limits.
        commission_pct: Commission as a fraction of fill notional.
        slippage_pct: Slippage cost as a fraction of fill notional.

    Returns:
        Ready-to-use SharedCash.
    """
    account = Account(
        initial_cash,
        trade_size=trade_size,
        percent_of_capital=percent_of_capital,
        min_cash=min_cash,
        buying_power_policy=buying_power_policy,
        commission_pct=commission_pct,
        slippage_pct=slippage_pct,
    )
    return SharedCash(account)
