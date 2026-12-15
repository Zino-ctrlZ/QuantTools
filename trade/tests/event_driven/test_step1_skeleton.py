"""Step 1 acceptance: case A through the event-driven walking skeleton.

Primary proof is the event loop itself. An optional Simulator cross-check is
allowed when the long-only story is meant to line up.
"""

from __future__ import annotations

from trade.backtester_.event_driven import EngineConfig, EventDrivenBacktest
from trade.backtester_.simulator import Simulator
from trade.tests.event_driven.cases import case_a
from trade.tests.event_driven.cross_check import assert_close_results
from trade.tests.event_driven.fixtures import SCRIPT_ACCOUNTING_FACTORY, ScriptedStrategy, make_dataset


def test_case_a() -> None:
    """Case A completes on the event loop with two round trips and a sensible equity curve."""
    bundle = case_a()
    strategies = [
        ScriptedStrategy(make_dataset([100.0, 110.0, 99.0, 120.0, 60.0, 90.0]), opens=[0, 3], closes=[2, 5], tplusn=0)
    ]
    config = EngineConfig(
        initial_cash=float(bundle.sim_kwargs["capital"]),
        trade_size=float(bundle.sim_kwargs["trade_size"]),
    )
    result = EventDrivenBacktest(
        strategies, config, market_data_factory=SCRIPT_ACCOUNTING_FACTORY
    ).run()

    assert result.num_trades == 2
    assert list(result.trades_df["close_reason"]) == ["signal", "signal"]
    assert len(result.equity) == 7  ## prior flat seed + 6 bars
    assert float(result.equity.iloc[0]) == config.initial_cash
    ## Flat seed, then marks through two round trips of fixed $1,000 size.
    assert float(result.cash.iloc[-1]) > 0.0
    assert result.n_open.iloc[-1] == 0


def test_case_a_optional_simulator_cross_check() -> None:
    """When case A is meant to line up, the event-driven result matches Simulator."""
    bundle = case_a()
    strategies_ed = [
        ScriptedStrategy(make_dataset([100.0, 110.0, 99.0, 120.0, 60.0, 90.0]), opens=[0, 3], closes=[2, 5], tplusn=0)
    ]
    strategies_sim = [
        ScriptedStrategy(make_dataset([100.0, 110.0, 99.0, 120.0, 60.0, 90.0]), opens=[0, 3], closes=[2, 5], tplusn=0)
    ]
    config = EngineConfig(
        initial_cash=float(bundle.sim_kwargs["capital"]),
        trade_size=float(bundle.sim_kwargs["trade_size"]),
    )
    ed = EventDrivenBacktest(
        strategies_ed, config, market_data_factory=SCRIPT_ACCOUNTING_FACTORY
    ).run()
    sim = Simulator(strategies_sim, **bundle.sim_kwargs).run()
    assert_close_results(ed, sim)
