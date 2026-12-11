"""Portfolio state for the event-driven walking skeleton.

``Portfolio`` owns positions and applies fills. ``TradeLedger`` stores simulator
``TradeRecord`` rows. Cash moves only through ``SharedCash``.

Core Classes:
    Portfolio: Positions, marks, fills, and book checks.
    TradeLedger: Open/close TradeRecord book.
    PortfolioInvariantError: Raised when a book rule fails.

Core Dataclasses:
    Position: One open lot for a strategy key.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Dict, FrozenSet, List, Optional

import pandas as pd

from trade.backtester_.event_driven.cash import SharedCash, cash_flow
from trade.backtester_.event_driven.enums import CashReason, CloseReason, Direction
from trade.backtester_.event_driven.ids import SignalID, StrategyKey
from trade.backtester_.simulator.core import (
    MarkPoint,
    PortfolioContext,
    TradeRecord,
    extremes_from_mark_path,
)
from trade.helpers.Logging import setup_logger
from trade.helpers.helper_types import DataclassAssignmentValidationMixin

if TYPE_CHECKING:
    from trade.backtester_.event_driven.events import FillEvent

logger = setup_logger(__name__)


class PortfolioInvariantError(Exception):
    """Raised when a portfolio book rule fails."""


@dataclass
class Position(DataclassAssignmentValidationMixin):
    """One open lot for a strategy key (one lot is enough until rolls exist).

    Attributes:
        strategy_key: Portfolio child id.
        ticker: Traded symbol.
        units: Positive unit count.
        entry_price: Fill price at open.
        entry_date: Fill date at open.
        signal_id: Signal that opened the lot.
        multiplier: Signal leverage multiplier.
        last_price: Latest mark price.
        entry_index: Strategy bar index at open.
        last_index: Strategy bar index of the latest mark.
        return_path: Daily unlevered mark path.
        side: +1 long (Step 1 is long-only).
    """

    strategy_key: str
    ticker: str
    units: float
    entry_price: float
    entry_date: pd.Timestamp
    signal_id: Optional[SignalID]
    multiplier: float
    last_price: float
    entry_index: int
    last_index: int
    return_path: List[MarkPoint] = field(default_factory=list)
    side: int = 1

    @property
    def market_value(self) -> float:
        """Signed market value at the last mark."""
        return float(self.side) * float(self.units) * float(self.last_price)

    @property
    def unrealized_pnl(self) -> float:
        """Unrealized dollar PnL at the last mark (price only)."""
        return float(self.side) * float(self.units) * (float(self.last_price) - float(self.entry_price))


class TradeLedger:
    """Appends TradeRecord on open and replaces it on close (list, not DataFrame)."""

    def __init__(self) -> None:
        """Start with an empty per-key trade book."""
        self._trades: Dict[StrategyKey, List[TradeRecord]] = {}

    @property
    def trades(self) -> Dict[StrategyKey, List[TradeRecord]]:
        """Per-strategy TradeRecord lists."""
        return self._trades

    def reset(self) -> None:
        """Clear all trade records."""
        self._trades = {}

    def record_open(self, record: TradeRecord) -> None:
        """Append an open TradeRecord under its strategy key.

        Args:
            record: Open (still-open) trade row.
        """
        key = StrategyKey(record.strategy_key)
        self._trades.setdefault(key, []).append(record)

    def record_close(self, key: StrategyKey, closed: TradeRecord) -> None:
        """Replace the last open record for ``key`` with the closed row.

        Args:
            key: Strategy key.
            closed: Completed round-trip record.

        Raises:
            PortfolioInvariantError: If there is no open record to replace.
        """
        key = StrategyKey(key)
        rows = self._trades.get(key)
        if not rows:
            raise PortfolioInvariantError(f"no open trade to close for {key}")
        rows[-1] = closed


class Portfolio:
    """Writable portfolio: positions, marks, fills, and always-true book checks.

    Cash changes go through ``SharedCash``. Trade rows go through ``TradeLedger``.
    """

    def __init__(
        self,
        cash: SharedCash,
        ledger: TradeLedger,
        *,
        initial_capital: float,
        strategy_keys: List[StrategyKey],
    ) -> None:
        """Wire cash and the trade ledger.

        Args:
            cash: Shared cash door.
            ledger: Trade record book.
            initial_capital: Starting capital (for equity ratios on TradeRecord).
            strategy_keys: Keys expected in daily PnL maps.
        """
        self._cash = cash
        self._ledger = ledger
        self.initial_capital = float(initial_capital)
        self.strategy_keys = [StrategyKey(k) for k in strategy_keys]
        self._positions: Dict[StrategyKey, Position] = {}
        self.realized_pnl: Dict[StrategyKey, float] = {k: 0.0 for k in self.strategy_keys}
        logger.info("Portfolio init capital=%s keys=%s", self.initial_capital, len(self.strategy_keys))

    @property
    def cash(self) -> float:
        """Live cash balance."""
        return self._cash.total_cash

    @property
    def positions(self) -> Dict[StrategyKey, Position]:
        """Open positions by strategy key."""
        return self._positions

    @property
    def trades(self) -> Dict[StrategyKey, List[TradeRecord]]:
        """Trade ledger view."""
        return self._ledger.trades

    def context(self, ts: pd.Timestamp) -> PortfolioContext:
        """Read-only portfolio snapshot for book hooks.

        Args:
            ts: Current bar date.

        Returns:
            ``PortfolioContext`` matching ``Simulator``'s ``Broker.context``.
        """
        by_ticker: Dict[str, List[StrategyKey]] = {}
        for key, pos in self._positions.items():
            by_ticker.setdefault(pos.ticker, []).append(key)
        return PortfolioContext(
            date=ts,
            equity=self.equity,
            cash=self.cash,
            gross_exposure=self.gross_exposure,
            open_keys=tuple(self._positions),
            open_by_ticker={t: tuple(k) for t, k in by_ticker.items()},
        )

    @property
    def market_value(self) -> float:
        """Sum of signed position market values."""
        return float(sum(pos.market_value for pos in self._positions.values()))

    @property
    def equity(self) -> float:
        """Cash plus market value."""
        return float(self.cash + self.market_value)

    @property
    def gross_exposure(self) -> float:
        """Sum of absolute position market values."""
        return float(sum(abs(pos.market_value) for pos in self._positions.values()))

    @property
    def net_exposure(self) -> float:
        """Signed net exposure (same as market value for long-only)."""
        return self.market_value

    @property
    def long_exposure(self) -> float:
        """Dollars in longs."""
        return float(sum(max(pos.market_value, 0.0) for pos in self._positions.values()))

    @property
    def short_exposure(self) -> float:
        """Dollars in shorts (0.0 in Step 1)."""
        return float(sum(max(-pos.market_value, 0.0) for pos in self._positions.values()))

    @property
    def n_open(self) -> int:
        """Number of open positions."""
        return len(self._positions)

    def running_pnl(self, key: StrategyKey) -> float:
        """Realized plus unrealized dollars for one strategy key."""
        key = StrategyKey(key)
        realized = float(self.realized_pnl.get(key, 0.0))
        pos = self._positions.get(key)
        unrealized = float(pos.unrealized_pnl) if pos is not None else 0.0
        return realized + unrealized

    def reset(self) -> None:
        """Clear positions and trade rows; restore cash."""
        self._cash.reset()
        self._ledger.reset()
        self._positions = {}
        self.realized_pnl = {k: 0.0 for k in self.strategy_keys}

    def mark(self, ts: pd.Timestamp, marks: Dict[StrategyKey, tuple[float, int]]) -> None:
        """Update last prices and append mark-path points.

        Args:
            ts: Mark date.
            marks: Strategy key → (price, bar_index) for keys that have a bar today.
        """
        for key, (price, index) in marks.items():
            key = StrategyKey(key)
            pos = self._positions.get(key)
            if pos is None:
                continue
            pos.last_price = float(price)
            pos.last_index = int(index)
            cum = (
                (pos.last_price - pos.entry_price) / pos.entry_price * pos.side
                if pos.entry_price
                else 0.0
            )
            pos.return_path.append(MarkPoint(date=ts, index=int(index), cum_return_pct=float(cum)))

    def apply_fill(self, fill: "FillEvent", *, entry_info: Optional[Dict[str, Any]] = None) -> None:
        """Apply one fill: move cash, open or close the position, update the trade ledger.

        Args:
            fill: Fill to apply.
            entry_info: Optional strategy extras on open.

        Raises:
            PortfolioInvariantError: On oversell, duplicate open, or non-positive units.
        """
        if fill.direction is Direction.BUY:
            self._apply_open(fill, entry_info=entry_info or {})
        else:
            self._apply_close(fill)

    def close_all_prices(
        self,
        ts: pd.Timestamp,
        *,
        reason: CloseReason,
        exit_info_by_key: Optional[Dict[StrategyKey, Dict[str, Any]]] = None,
    ) -> None:
        """Force-close every open position at its last mark.

        Args:
            ts: Close date.
            reason: Close reason written on each TradeRecord.
            exit_info_by_key: Optional per-key exit extras.
        """
        exit_info_by_key = exit_info_by_key or {}
        for key in list(self._positions):
            pos = self._positions[key]
            from trade.backtester_.event_driven.events import FillEvent

            fill = FillEvent(
                event_id=0,
                parent_event_id=None,
                datetime=ts,
                strategy_key=str(key),
                ticker=pos.ticker,
                direction=Direction.SELL,
                quantity=pos.units,
                price=pos.last_price,
                commission=0.0,
                slippage=0.0,
                signal_id=pos.signal_id,
                multiplier=pos.multiplier,
                bar_index=pos.last_index,
                close_reason=reason,
            )
            self._apply_close(fill, exit_info=exit_info_by_key.get(key, {}))

    def check_books(self) -> None:
        """Enforce always-true portfolio rules.

        Raises:
            PortfolioInvariantError: When a rule fails.
        """
        for key, pos in self._positions.items():
            if pos.units <= 0:
                raise PortfolioInvariantError(f"non-positive units for {key}")
        if len(self._positions) != len(set(self._positions)):
            raise PortfolioInvariantError("duplicate strategy keys in positions")
        ## equity = cash + market value (identity by construction; guard float drift).
        expected_equity = self.cash + self.market_value
        if abs(self.equity - expected_equity) > 1e-6:
            raise PortfolioInvariantError("equity != cash + market value")
        ## cash = initial + ledger sum.
        ledger_sum = sum(entry.amount for entry in self._cash.ledger)
        if abs(self.cash - (self.initial_capital + ledger_sum)) > 1e-6:
            raise PortfolioInvariantError("cash != initial + ledger sum")

    def _apply_open(self, fill: "FillEvent", *, entry_info: Dict[str, Any]) -> None:
        """Open a long from a buy fill."""
        key = StrategyKey(fill.strategy_key)
        if key in self._positions:
            raise PortfolioInvariantError(f"already open: {key}")
        if fill.quantity <= 0:
            raise PortfolioInvariantError("open quantity must be positive")
        flow = cash_flow(Direction.BUY, fill.quantity, fill.price)
        self._cash.apply_cash_flow(
            flow, date=fill.datetime, reason=CashReason.FILL_BUY, strategy_key=str(key)
        )
        ## Fees are separate ledger rows (same as simulator charge_costs).
        self._debit_fill_costs(fill, strategy_key=str(key))
        pos = Position(
            strategy_key=str(key),
            ticker=fill.ticker,
            units=float(fill.quantity),
            entry_price=float(fill.price),
            entry_date=fill.datetime,
            signal_id=fill.signal_id,
            multiplier=float(fill.multiplier),
            last_price=float(fill.price),
            entry_index=int(fill.bar_index),
            last_index=int(fill.bar_index),
            return_path=[MarkPoint(date=fill.datetime, index=int(fill.bar_index), cum_return_pct=0.0)],
            side=1,
        )
        self._positions[key] = pos
        notional = float(fill.quantity) * float(fill.price)
        self._ledger.record_open(
            TradeRecord(
                strategy_key=key,
                ticker=fill.ticker,
                side=1,
                signal_id=fill.signal_id,
                entry_date=fill.datetime,
                entry_price=float(fill.price),
                entry_index=int(fill.bar_index),
                entry_equity=self.equity / self.initial_capital,
                units=float(fill.quantity),
                notional=notional,
                multiplier=float(fill.multiplier),
                entry_commission=float(fill.commission),
                entry_slippage=float(fill.slippage),
                entry_info=dict(entry_info),
            )
        )

    def _apply_close(self, fill: "FillEvent", *, exit_info: Optional[Dict[str, Any]] = None) -> None:
        """Close an open long from a sell fill."""
        key = StrategyKey(fill.strategy_key)
        pos = self._positions.get(key)
        if pos is None:
            raise PortfolioInvariantError(f"no position to close for {key}")
        if fill.quantity > pos.units + 1e-12:
            raise PortfolioInvariantError(f"oversell on {key}")
        if fill.quantity <= 0:
            raise PortfolioInvariantError("close quantity must be positive")
        ## Always close the full lot on this path.
        flow = cash_flow(Direction.SELL, pos.units, fill.price)
        self._cash.apply_cash_flow(
            flow, date=fill.datetime, reason=CashReason.FILL_SELL, strategy_key=str(key)
        )
        self._debit_fill_costs(fill, strategy_key=str(key))
        opened = self._ledger.trades[key][-1]
        pnl = (
            pos.side * pos.units * (float(fill.price) - pos.entry_price)
            - opened.entry_commission
            - opened.entry_slippage
            - float(fill.commission)
            - float(fill.slippage)
        )
        self.realized_pnl[key] = float(self.realized_pnl.get(key, 0.0)) + float(pnl)
        del self._positions[key]
        return_pct = (
            (float(fill.price) - pos.entry_price) / pos.entry_price * pos.side if pos.entry_price else 0.0
        )
        extremes = extremes_from_mark_path(pos.return_path, pos.entry_index)
        entry_notional = pos.units * pos.entry_price
        reason = fill.close_reason.value if fill.close_reason is not None else CloseReason.SIGNAL.value
        closed = replace(
            opened,
            exit_date=fill.datetime,
            exit_price=float(fill.price),
            exit_index=int(fill.bar_index),
            exit_equity=self.equity / self.initial_capital,
            return_pct=float(return_pct),
            pnl=float(pnl),
            levered_return_pct=(float(pnl) / entry_notional * pos.multiplier) if entry_notional else 0.0,
            close_reason=reason,
            mae=extremes.mae,
            mfe=extremes.mfe,
            days_to_mae=extremes.days_to_mae,
            days_to_mfe=extremes.days_to_mfe,
            mae_date=extremes.mae_date,
            mfe_date=extremes.mfe_date,
            trade_returns=extremes.trade_returns,
            trade_return_dates=extremes.trade_return_dates,
            exit_commission=float(fill.commission),
            exit_slippage=float(fill.slippage),
            exit_info=dict(exit_info or {}),
        )
        self._ledger.record_close(key, closed)

    def _debit_fill_costs(self, fill: "FillEvent", *, strategy_key: str) -> None:
        """Debit commission and slippage as separate cash-ledger rows.

        Args:
            fill: Fill carrying fee dollars.
            strategy_key: Strategy that caused the fill.
        """
        if fill.commission:
            self._cash.debit(
                float(fill.commission),
                date=fill.datetime,
                reason=CashReason.COMMISSION,
                strategy_key=strategy_key,
            )
        if fill.slippage:
            self._cash.debit(
                float(fill.slippage),
                date=fill.datetime,
                reason=CashReason.SLIPPAGE,
                strategy_key=strategy_key,
            )


class PortfolioView:
    """Read-only face of ``Portfolio`` handed to every actor except ``PortfolioManager``.

    Enforces read-only access at runtime: only allow-listed read attributes are
    exposed, dict views are wrapped in ``MappingProxyType``, and any attempt to
    set or delete an attribute raises ``AttributeError``.
    """

    _ALLOWED: FrozenSet[str] = frozenset(
        {
            "initial_capital",
            "strategy_keys",
            "cash",
            "equity",
            "market_value",
            "gross_exposure",
            "net_exposure",
            "long_exposure",
            "short_exposure",
            "leverage",
            "n_open",
            "positions",
            "trades",
            "realized_pnl",
            "running_pnl",
            "context",
        }
    )

    def __init__(self, portfolio: Portfolio) -> None:
        """Wrap ``portfolio`` so callers can read without mutating.

        Args:
            portfolio: Underlying writable portfolio.
        """
        object.__setattr__(self, "_portfolio", portfolio)

    def __getattr__(self, name: str) -> Any:
        """Expose allow-listed read attributes; block everything else."""
        if name not in self._ALLOWED:
            raise AttributeError(f"PortfolioView has no read-only attribute {name!r}")
        portfolio: Portfolio = object.__getattribute__(self, "_portfolio")
        if name == "positions":
            return MappingProxyType(portfolio.positions)
        if name == "trades":
            return MappingProxyType({k: tuple(v) for k, v in portfolio.trades.items()})
        if name == "realized_pnl":
            return MappingProxyType(portfolio.realized_pnl)
        if name == "n_open":
            return len(portfolio.positions)
        if name == "long_exposure":
            return float(sum(p.market_value for p in portfolio.positions.values() if p.market_value > 0))
        if name == "short_exposure":
            return float(sum(abs(p.market_value) for p in portfolio.positions.values() if p.market_value < 0))
        if name == "net_exposure":
            return float(portfolio.market_value)
        if name == "leverage":
            eq = portfolio.equity
            return float(portfolio.gross_exposure / eq) if eq > 0 else 0.0
        return getattr(portfolio, name)

    def __setattr__(self, name: str, value: Any) -> None:
        """Block all attribute mutation on the read-only view."""
        raise AttributeError(f"PortfolioView is read-only; cannot set {name!r}")

    def __delattr__(self, name: str) -> None:
        """Block all attribute deletion on the read-only view."""
        raise AttributeError(f"PortfolioView is read-only; cannot delete {name!r}")
