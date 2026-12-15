"""Step 4 hardening tests: error policy, PortfolioView, missing marks, determinism, invariants."""

from __future__ import annotations

import random
from typing import Iterator, List, Optional, Type

import pandas as pd
import pytest

from trade.backtester_.event_driven import (
    EngineConfig,
    ErrorPolicy,
    EventDrivenBacktest,
    EventDrivenResult,
    MissingMarkPolicy,
    PipelineSpec,
    PortfolioView,
)
from trade.backtester_.event_driven.actors.base import Actor, RunContext
from trade.backtester_.event_driven.cash import build_shared_cash
from trade.backtester_.event_driven.enums import FillDirection
from trade.backtester_.event_driven.events import Event, FillEvent, SignalEvent
from trade.backtester_.event_driven.ids import StrategyKey, TradeID
from trade.backtester_.event_driven.portfolio import Portfolio, TradeLedger
from trade.tests.event_driven.cases import case_a, case_f
from trade.tests.event_driven.cross_check import assert_close_results
from trade.tests.event_driven.fixtures import SCRIPT_ACCOUNTING_FACTORY, ScriptedStrategy, make_dataset


class _ExplodingActor(Actor):
    """Extra actor that raises on the first SignalEvent."""

    def listens_to(self) -> List[Type[Event]]:
        return [SignalEvent]

    def on_event(self, event: Event, ctx: RunContext) -> Optional[Iterator[Event]]:
        raise ValueError("boom from exploding actor")


def test_error_policy_stop_raises_with_chain() -> None:
    """ErrorPolicy.STOP (default) re-raises with actor name and event chain."""
    bundle = case_a()
    cfg = EngineConfig(
        initial_cash=bundle.sim_kwargs["capital"],
        trade_size=bundle.sim_kwargs["trade_size"],
        error_policy=ErrorPolicy.STOP,
    )
    spec = PipelineSpec(extras=(_ExplodingActor(),))
    with pytest.raises(RuntimeError, match="_ExplodingActor.*SignalEvent#"):
        EventDrivenBacktest(
            bundle.source, cfg, pipeline=spec, market_data_factory=SCRIPT_ACCOUNTING_FACTORY
        ).run()


def test_error_policy_log_and_continue_records_error() -> None:
    """ErrorPolicy.LOG_AND_CONTINUE records the error and finishes the run."""
    bundle = case_a()
    cfg = EngineConfig(
        initial_cash=bundle.sim_kwargs["capital"],
        trade_size=bundle.sim_kwargs["trade_size"],
        error_policy=ErrorPolicy.LOG_AND_CONTINUE,
    )
    spec = PipelineSpec(extras=(_ExplodingActor(),))
    result = EventDrivenBacktest(
        bundle.source, cfg, pipeline=spec, market_data_factory=SCRIPT_ACCOUNTING_FACTORY
    ).run()

    assert isinstance(result, EventDrivenResult)
    assert len(result.errors) >= 1
    assert result.errors[0]["actor"] == "_ExplodingActor"
    assert "boom from exploding actor" in result.errors[0]["message"]


def test_portfolio_view_is_read_only() -> None:
    """PortfolioView blocks attribute assignment, deletion, and private/write methods."""
    cash = build_shared_cash(initial_cash=10_000.0, trade_size=1_000.0)
    portfolio = Portfolio(
        cash,
        TradeLedger(),
        initial_capital=10_000.0,
        strategy_keys=[StrategyKey("s:AAA")],
    )
    view = PortfolioView(portfolio)

    assert view.cash == 10_000.0
    assert view.equity == 10_000.0
    assert view.n_open == 0

    with pytest.raises(AttributeError):
        view.cash = 0.0  # type: ignore[misc]
    with pytest.raises(AttributeError):
        del view.cash  # type: ignore[misc]
    with pytest.raises(AttributeError):
        _ = view.apply_fill  # write method not allow-listed
    with pytest.raises(TypeError):
        view.positions[StrategyKey("s:AAA")] = None  # MappingProxyType is read-only


def test_missing_mark_policy_carry_forward_and_raise() -> None:
    """MissingMarkPolicy.CARRY_FORWARD continues; RAISE stops on a missing bar."""
    ## Strategy A has 3 bars; Strategy B has 5 bars, so A has no bar on days 3-4 while open.
    strat_a = ScriptedStrategy(make_dataset([100.0, 105.0, 110.0], "AAA"), opens=[0], closes=[])
    strat_b = ScriptedStrategy(make_dataset([50.0, 51.0, 52.0, 53.0, 54.0], "BBB"), opens=[], closes=[])

    cfg_carry = EngineConfig(
        initial_cash=10_000.0,
        trade_size=1_000.0,
        missing_mark_policy=MissingMarkPolicy.CARRY_FORWARD,
    )
    res_carry = EventDrivenBacktest(
        [strat_a, strat_b], cfg_carry, market_data_factory=SCRIPT_ACCOUNTING_FACTORY
    ).run()
    assert isinstance(res_carry, EventDrivenResult)
    assert res_carry.num_trades == 1

    cfg_raise = EngineConfig(
        initial_cash=10_000.0,
        trade_size=1_000.0,
        missing_mark_policy=MissingMarkPolicy.RAISE,
    )
    with pytest.raises(RuntimeError, match="Missing mark for held key"):
        EventDrivenBacktest(
            [strat_a, strat_b], cfg_raise, market_data_factory=SCRIPT_ACCOUNTING_FACTORY
        ).run()


def test_two_runs_one_process_deterministic() -> None:
    """Running the same book twice in one process yields identical results."""
    bundle = case_f()
    cfg = EngineConfig(
        initial_cash=bundle.sim_kwargs["capital"],
        percent_of_capital=bundle.sim_kwargs["percent_of_capital"],
        min_cash=bundle.sim_kwargs["min_cash"],
    )
    first = EventDrivenBacktest(
        bundle.source, cfg, market_data_factory=SCRIPT_ACCOUNTING_FACTORY
    ).run()
    second = EventDrivenBacktest(
        bundle.source, cfg, market_data_factory=SCRIPT_ACCOUNTING_FACTORY
    ).run()

    assert_close_results(first, second)
    assert first.corporate_actions == ()
    assert second.corporate_actions == ()


def test_invariant_loop_500_random_sequences() -> None:
    """500 seeded random open/mark/close steps preserve cash and equity identities."""
    rng = random.Random(42)
    key = StrategyKey("rand:AAA")
    cash = build_shared_cash(initial_cash=100_000.0, trade_size=1_000.0)
    portfolio = Portfolio(
        cash,
        TradeLedger(),
        initial_capital=100_000.0,
        strategy_keys=[key],
    )
    dates = pd.bdate_range("2025-01-02", periods=500)
    price = 100.0
    event_id = 1

    for idx, ts in enumerate(dates):
        price = max(10.0, price * (1.0 + rng.uniform(-0.03, 0.03)))
        if key in portfolio.positions:
            portfolio.mark(ts, {key: (price, idx)})
            if rng.random() < 0.35:
                pos = portfolio.positions[key]
                fill = FillEvent(
                    event_id=event_id,
                    parent_event_id=None,
                    datetime=ts,
                    strategy_key=str(key),
                    ticker="AAA",
                    direction=FillDirection.SELL,
                    quantity=float(pos.units),
                    price=price,
                    commission=0.5,
                    slippage=0.25,
                    signal_id=None,
                    multiplier=1.0,
                    bar_index=idx,
                    trade_id=pos.trade_id,
                )
                event_id += 1
                portfolio.apply_fill(fill)
        elif rng.random() < 0.35:
            qty = 1_000.0 / price
            fill = FillEvent(
                event_id=event_id,
                parent_event_id=None,
                datetime=ts,
                strategy_key=str(key),
                ticker="AAA",
                direction=FillDirection.BUY,
                quantity=qty,
                price=price,
                commission=0.5,
                slippage=0.25,
                signal_id=None,
                multiplier=1.0,
                bar_index=idx,
                trade_id=TradeID.for_equity("AAA"),
            )
            event_id += 1
            portfolio.apply_fill(fill)
        portfolio.check_books()
        assert portfolio.equity == pytest.approx(portfolio.cash + portfolio.market_value)
