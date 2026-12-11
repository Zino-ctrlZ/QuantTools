"""Portfolio-book-gated signal routing (``BookFillRouter`` counterpart).

Comment density: orchestration

Core Classes:
    BookRouting: Gates closes and opens through ``PortfolioBook`` hooks.

Processing Flow:
    1. For each close in ``items``, call ``book.should_close`` with a fresh
       ``PortfolioContext``; yield approved closes one at a time so each fill
       frees cash and slots before opens run.
    2. Build ``OpenCandidate`` entries for pending opens, call
       ``book.rank_opens`` once, and record skips for dropped candidates.
    3. Walk ranked opens one at a time, calling ``book.should_open`` with a
       fresh ``PortfolioContext`` after each drained fill.
"""

from __future__ import annotations

from typing import Dict, Iterator, List, Optional, Union

import numpy as np
import pandas as pd

from EventDriven.types import PositionEffect as SimPositionEffect
from trade.backtester_._strategy import StrategyBase, TradeDecision
from trade.backtester_.event_driven.actors.base import RunContext
from trade.backtester_.event_driven.cash import SharedCash
from trade.backtester_.event_driven.delay import PendingSignal
from trade.backtester_.event_driven.enums import PositionEffect
from trade.backtester_.event_driven.events import Event, SignalEvent
from trade.backtester_.event_driven.ids import SignalID, StrategyKey
from trade.backtester_.event_driven.market_data import MarketData
from trade.backtester_.event_driven.portfolio import Portfolio
from trade.backtester_.event_driven.routing.base import SignalRouting
from trade.backtester_.simulator.core import (
    BookHookError,
    OpenCandidate,
    Veto,
    normalize_book_verdict,
)
from trade.backtester_.systematic.book import PortfolioBook
from trade.helpers.Logging import setup_logger

logger = setup_logger(__name__)


def _package_signal_id(raw: object) -> Optional[Union[SignalID, str]]:
    """Coerce a book-returned signal_id to ``SignalID``, ``"N/A"``, or None."""
    if raw is None or raw == "N/A":
        return "N/A" if raw == "N/A" else None
    return SignalID(str(raw))


class BookRouting(SignalRouting):
    """Gate every close and open through a ``PortfolioBook`` before emitting signals."""

    def __init__(
        self,
        book: PortfolioBook,
        strategies: Dict[StrategyKey, StrategyBase],
        market: MarketData,
        portfolio: Portfolio,
        cash: SharedCash,
    ) -> None:
        """Wire the book, strategies, market data, portfolio, and skip sink.

        Args:
            book: Portfolio book with ``should_close``, ``rank_opens``, ``should_open``.
            strategies: Live child strategies keyed by ``StrategyKey``.
            market: Read-only market data for bar index lookups.
            portfolio: Live portfolio used to build fresh ``PortfolioContext`` snapshots.
            cash: Shared cash door whose account records book skip rows.
        """
        self._book = book
        self._strategies = strategies
        self._market = market
        self._portfolio = portfolio
        self._cash = cash

    def route_batch(
        self,
        items: List[PendingSignal],
        ctx: RunContext,
    ) -> Iterator[Event]:
        """Approve closes, rank opens, then yield approved opens one by one.

        Args:
            items: Pending signals due today.
            ctx: Live run context.

        Yields:
            Approved ``SignalEvent``s.
        """
        yield from self._route_closes(items, ctx)
        yield from self._route_opens(items, ctx)

    def _skip_by_book(self, ts: pd.Timestamp, key: StrategyKey, reason: str) -> None:
        """Record a book rejection next to capital-limit skips."""
        self._cash.account.record_skip(
            ts,
            StrategyKey(key),
            requested_notional=np.nan,
            filled_notional=0.0,
            reason=f"book: {reason}",
        )

    def _route_closes(
        self,
        items: List[PendingSignal],
        ctx: RunContext,
    ) -> Iterator[Event]:
        """Ask the book to approve each close and yield survivors."""
        book_name = type(self._book).__name__
        for item in items:
            if item.pos_effect is not PositionEffect.CLOSE:
                continue
            key = StrategyKey(item.key)
            if key not in self._portfolio.positions:
                continue
            fill_i = self._market.bar_index(key, ctx.today)
            if fill_i is None:
                logger.info("BookRouting drop close no bar key=%s date=%s", key, ctx.today.date())
                continue
            pos = self._portfolio.positions[key]
            proposed = TradeDecision(
                ok=True,
                side=int(pos.side),
                pos_effect=SimPositionEffect.CLOSE,
                signal_id=str(pos.signal_id) if pos.signal_id is not None else "N/A",
            )
            out = self._book.should_close(key, proposed, self._portfolio.context(ctx.today))
            verdict = normalize_book_verdict(
                book_name,
                "should_close",
                ctx.today,
                key,
                out,
                SimPositionEffect.CLOSE,
            )
            if isinstance(verdict, Veto):
                self._skip_by_book(ctx.today, key, verdict.reason)
                continue
            yield SignalEvent(
                event_id=ctx.alloc_id(),
                parent_event_id=None,
                datetime=ctx.today,
                strategy_key=str(key),
                ticker=item.ticker,
                pos_effect=PositionEffect.CLOSE,
                side=item.side,
                signal_id=item.signal_id,
                multiplier=item.multiplier,
                bar_index=int(fill_i),
            )

    def _route_opens(
        self,
        items: List[PendingSignal],
        ctx: RunContext,
    ) -> Iterator[Event]:
        """Build open candidates, let the book rank and approve, then yield one by one."""
        opens: Dict[StrategyKey, PendingSignal] = {}
        for item in items:
            if item.pos_effect is PositionEffect.OPEN:
                opens.setdefault(StrategyKey(item.key), item)

        candidates: List[OpenCandidate] = []
        bar_indices: Dict[StrategyKey, int] = {}
        for key, item in opens.items():
            fill_i = self._market.bar_index(key, ctx.today)
            if key in self._portfolio.positions or fill_i is None:
                continue
            strategy = self._strategies[key]
            decision = TradeDecision(
                ok=True,
                side=item.side,
                pos_effect=SimPositionEffect.OPEN,
                signal_id=str(item.signal_id) if item.signal_id is not None else None,
                multiplier=item.multiplier,
            )
            bar_indices[key] = int(fill_i)
            candidates.append(
                OpenCandidate(
                    key=key,
                    ticker=strategy.ticker,
                    decision=decision,
                    strategy=strategy,
                    index=int(fill_i),
                )
            )
        if not candidates:
            return

        book_name = type(self._book).__name__
        ranked = self._book.rank_opens(list(candidates), self._portfolio.context(ctx.today))
        by_key = {c.key: c for c in candidates}
        ranked_keys = [getattr(c, "key", None) for c in ranked] if isinstance(ranked, list) else None
        if ranked_keys is None or any(k not in by_key for k in ranked_keys) or len(set(ranked_keys)) != len(ranked_keys):
            raise BookHookError(
                book_name,
                "rank_opens",
                date=ctx.today,
                key=None,
                problem=f"must return a list of the given candidates without duplicates; got {ranked!r}",
            )

        kept = set(ranked_keys)
        for candidate in candidates:
            if candidate.key not in kept:
                self._skip_by_book(ctx.today, candidate.key, "dropped by rank_opens")

        ## Fresh PortfolioContext per candidate because the engine drains each yield before asking for the next.
        for key in ranked_keys:
            out = self._book.should_open(by_key[key], self._portfolio.context(ctx.today))
            verdict = normalize_book_verdict(
                book_name,
                "should_open",
                ctx.today,
                key,
                out,
                SimPositionEffect.OPEN,
            )
            if isinstance(verdict, Veto):
                self._skip_by_book(ctx.today, key, verdict.reason)
                continue
            item = opens[key]
            yield SignalEvent(
                event_id=ctx.alloc_id(),
                parent_event_id=None,
                datetime=ctx.today,
                strategy_key=str(key),
                ticker=item.ticker,
                pos_effect=PositionEffect.OPEN,
                side=int(verdict.side),
                signal_id=_package_signal_id(verdict.signal_id),
                multiplier=float(verdict.multiplier if verdict.multiplier is not None else 1.0),
                bar_index=bar_indices[key],
            )
