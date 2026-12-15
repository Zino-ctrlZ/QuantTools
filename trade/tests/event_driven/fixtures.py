"""Shared datasets and scripted strategies for event-driven harness tests.

Pulled out of ``test_simulator.py`` so cases A–G and Simulator cross-checks
use the same builders. Scripted strategies take explicit open and close bar
lists, plus ``tplusn``, a multiplier, and a side.

Core Classes:
    ScriptedStrategy: Open and close on fixed bar indices.

Core Functions:
    make_dataset: Minimal OHLCV ``PTDataset`` on business days from 2020-01-01.
"""

from __future__ import annotations

from typing import Iterable, Optional, Union

import pandas as pd

## TradeDecision still type-checks against EventDriven.types; convert to
## event_driven enums only when building package events (see BookSignalSource).
from EventDriven.types import PositionEffect, SignalID
from trade.backtester_._strategy import StrategyBase, TradeDecision
from trade.backtester_._types import SideInt
from trade.backtester_.data import PTDataset
from trade.backtester_.event_driven.data import ScriptedMarketDataSource

## Harness default: copy strategy closes into both chain_spot and spot so A–G
## parity stays on the old fill numbers after accounting leaves strategy bars.
SCRIPT_ACCOUNTING_FACTORY = ScriptedMarketDataSource.from_strategies


def make_dataset(closes: list[float], ticker: str = "TEST") -> PTDataset:
    """Build a minimal OHLCV dataset on business days from 2020-01-01.

    Args:
        closes: Close prices (also used for open/high/low).
        ticker: Dataset and default strategy ticker name.

    Returns:
        A ``PTDataset`` with unit volume and a business-day index.
    """
    dates = pd.date_range("2020-01-01", periods=len(closes), freq="B")
    frame = pd.DataFrame(
        {"Open": closes, "High": closes, "Low": closes, "Close": closes, "Volume": 1_000},
        index=dates,
    )
    return PTDataset(ticker, frame)


class ScriptedStrategy(StrategyBase):
    """Open and close long or short positions on fixed bar indices.

    ``bt_params`` includes ``opens``, ``closes``, ``multiplier``, and ``side``
    so the class can also be used as a ``Sleeve.strategy_class``.
    """

    bt_params = {"opens": (), "closes": (), "multiplier": 1.0, "side": int(SideInt.BUY)}

    def __init__(
        self,
        data: PTDataset,
        start_trading_date: Optional[str] = None,
        ticker: Optional[str] = None,
        tplusn: int = 0,
        *,
        opens: Iterable[int] = (),
        closes: Iterable[int] = (),
        multiplier: float = 1.0,
        side: Union[int, SideInt] = SideInt.BUY,
    ) -> None:
        """Store the scripted bar indices and initialize the base strategy.

        Args:
            data: Price history for this child.
            start_trading_date: Optional first trade date (YYYY-MM-DD).
            ticker: Optional ticker override; defaults to ``data.name``.
            tplusn: Bars between signal and fill (0 = same bar).
            opens: Bar indices that emit an open when flat.
            closes: Bar indices that emit a close when in a position.
            multiplier: Size multiplier on open decisions.
            side: ``SideInt.BUY`` (1) or ``SideInt.SELL`` (-1) for opens.
        """
        ## Public attrs match ``bt_params`` so ``as_book`` / ``get_bt_params`` can rebuild.
        self.opens = tuple(int(i) for i in opens)
        self.closes = tuple(int(i) for i in closes)
        self.multiplier = float(multiplier)
        self.side = int(side)
        self._signal_id = SignalID("test::USO20200101LONG" if self.side > 0 else "test::USO20200101SHORT")
        super().__init__(data, start_trading_date=start_trading_date, ticker=ticker or data.name, tplusn=tplusn)

    def setup(self) -> None:
        """No indicators required for scripted tests."""

    def open_action(self, *, signal_id=None, entry_price=None, side=None, date=None, index=None) -> None:
        """Record position info via the base implementation."""
        super().open_action(signal_id=signal_id, entry_price=entry_price, side=side, date=date, index=index)

    def close_action(self, *, date=None, index=None) -> None:
        """Clear position info via the base implementation."""
        super().close_action(date=date, index=index)

    def is_open_signal(self, *, date: pd.Timestamp = None, index: int = None) -> bool:
        """Return True on scripted open bars."""
        idx, _ = self._resolve(date=date, index=index)
        return idx in self.opens

    def is_close_signal(self, *, date: pd.Timestamp = None, index: int = None) -> bool:
        """Return True on scripted close bars."""
        idx, _ = self._resolve(date=date, index=index)
        return idx in self.closes

    def should_open(self, *, date: pd.Timestamp = None, index: int = None) -> TradeDecision:
        """Open on scripted bars when flat."""
        if not self.is_open_signal(date=date, index=index) or self.position_open:
            return TradeDecision(ok=False, side=0)
        return TradeDecision(
            ok=True,
            side=self.side,
            pos_effect=PositionEffect.OPEN,
            signal_id=self._signal_id,
            multiplier=self.multiplier,
        )

    def should_close(self, *, date: pd.Timestamp = None, index: int = None) -> TradeDecision:
        """Close on scripted bars when in a position."""
        if not self.position_open or not self.is_close_signal(date=date, index=index):
            return TradeDecision(ok=False, side=0)
        return TradeDecision(
            ok=True,
            side=self.side,
            pos_effect=PositionEffect.CLOSE,
            signal_id="N/A",
        )
