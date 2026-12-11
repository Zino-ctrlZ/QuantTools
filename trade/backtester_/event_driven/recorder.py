"""Daily snapshots that read the event-driven portfolio.

Subclass of simulator ``DayRecorder`` so ``ResultBuilder`` still expands rows
the same way, but ``snapshot`` takes our ``Portfolio`` instead of the simulator
broker.

Core Classes:
    ViewDayRecorder: DayRecorder that photographs an event-driven Portfolio.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import pandas as pd

from trade.backtester_.simulator.core import DailySnapshot
from trade.backtester_.simulator.recorder import DayRecorder
from trade.helpers.Logging import setup_logger

if TYPE_CHECKING:
    from trade.backtester_.event_driven.portfolio import Portfolio

logger = setup_logger(__name__)


class ViewDayRecorder(DayRecorder):
    """Collect daily snapshots from an event-driven ``Portfolio``."""

    def snapshot(self, ts: pd.Timestamp, portfolio: "Portfolio") -> DailySnapshot:
        """Build one day's snapshot by reading the portfolio.

        Args:
            ts: Date for the row.
            portfolio: Live event-driven portfolio.

        Returns:
            Frozen ``DailySnapshot`` ready to append or replace.
        """
        equity = float(portfolio.equity)
        gross = float(portfolio.gross_exposure)
        strategy_pnl = {str(key): float(portfolio.running_pnl(key)) for key in self.strategy_keys}
        if not self.track_exposure:
            return DailySnapshot(
                date=ts,
                equity=equity,
                cash=float(portfolio.cash),
                gross_exposure=gross,
                strategy_pnl=strategy_pnl,
            )
        strategy_exposure = {
            str(key): float(portfolio.positions[key].market_value) if key in portfolio.positions else 0.0
            for key in self.strategy_keys
        }
        return DailySnapshot(
            date=ts,
            equity=equity,
            cash=float(portfolio.cash),
            gross_exposure=gross,
            strategy_pnl=strategy_pnl,
            net_exposure=float(portfolio.net_exposure),
            long_exposure=float(portfolio.long_exposure),
            short_exposure=float(portfolio.short_exposure),
            n_open=int(portfolio.n_open),
            leverage=(gross / equity) if equity > 0 else float("nan"),
            strategy_exposure=strategy_exposure,
        )

    def record(self, ts: pd.Timestamp, portfolio: "Portfolio") -> None:
        """Append today's portfolio snapshot."""
        self.rows.append(self.snapshot(ts, portfolio))

    def replace_last(self, ts: pd.Timestamp, portfolio: "Portfolio") -> None:
        """Rewrite the last row after finalize flattens the book."""
        if not self.rows:
            self.record(ts, portfolio)
            return
        self.rows[-1] = self.snapshot(ts, portfolio)
