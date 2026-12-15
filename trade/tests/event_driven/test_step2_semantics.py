"""Step 2 Test phase: cases B–E on ``EventDrivenBacktest`` (expect failures until Code phase).

These acceptance tests define the stock-semantics contract: delays, percent sizing,
costs, tight cash policies, short skips, and two-pass signal order.
They should fail on the Step 1 skeleton where those behaviours are missing.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from trade.backtester_._strategy import StrategyBase
from trade.backtester_.event_driven import EngineConfig, EventDrivenBacktest
from trade.backtester_.simulator import Simulator
from trade.backtester_.simulator.core import BuyingPowerPolicy
from trade.tests.event_driven.cases import (
    CaseBundle,
    case_b,
    case_c,
    case_e,
    merge_sim_kwargs,
)
from trade.tests.event_driven.cross_check import assert_close_results
from trade.tests.event_driven.fixtures import SCRIPT_ACCOUNTING_FACTORY, ScriptedStrategy, make_dataset


def _engine_config(bundle: CaseBundle, variant: Optional[str] = None) -> EngineConfig:
    """Map a harness case's Simulator kwargs onto ``EngineConfig``.

    Args:
        bundle: Case whose ``sim_kwargs`` / variants to read.
        variant: Optional named overlay (case E).

    Returns:
        Config for ``EventDrivenBacktest``.
    """
    kw: Dict[str, Any] = merge_sim_kwargs(bundle, variant)
    return EngineConfig(
        initial_cash=float(kw["capital"]),
        trade_size=kw.get("trade_size"),
        percent_of_capital=kw.get("percent_of_capital"),
        min_cash=kw.get("min_cash", 0.0),
        buying_power_policy=kw.get("buying_power_policy", BuyingPowerPolicy.SKIP),
        commission_pct=float(kw.get("commission_pct", 0.0)),
        slippage_pct=float(kw.get("slippage_pct", 0.0)),
    )


def _fresh_list(bundle: CaseBundle) -> List[StrategyBase]:
    """Return a fresh strategy list from a case that uses a list source.

    Args:
        bundle: Case A–E style bundle.

    Returns:
        New strategy instances (Simulator/ED mutate position state).

    Raises:
        TypeError: If the case source is a book, not a list.
    """
    if not isinstance(bundle.source, list):
        raise TypeError(f"case {bundle.name} source must be a strategy list")
    ## Rebuild via the case builders so each run gets clean strategy state.
    rebuild = {"B": case_b, "C": case_c, "E": case_e}[bundle.name]
    fresh = rebuild()
    assert isinstance(fresh.source, list)
    return list(fresh.source)


def _run_ed(bundle: CaseBundle, *, variant: Optional[str] = None):
    """Run ``EventDrivenBacktest`` for a list case.

    Args:
        bundle: Case B–E.
        variant: Optional case E overlay name.

    Returns:
        Event-driven ``SimulationResult``.
    """
    strategies = _fresh_list(bundle)
    return EventDrivenBacktest(
        strategies,
        _engine_config(bundle, variant),
        market_data_factory=SCRIPT_ACCOUNTING_FACTORY,
    ).run()


def _run_sim(bundle: CaseBundle, *, variant: Optional[str] = None):
    """Run ``Simulator`` for the same list case (optional cross-check).

    Args:
        bundle: Case B–E.
        variant: Optional case E overlay name.

    Returns:
        Simulator ``SimulationResult``.
    """
    strategies = _fresh_list(bundle)
    return Simulator(strategies, **merge_sim_kwargs(bundle, variant)).run()


def test_case_b_delay_matches_simulator() -> None:
    """Case B: tplusn=1 on the event-driven engine matches Simulator."""
    bundle = case_b()
    ed = _run_ed(bundle)
    sim = _run_sim(bundle)
    assert ed.num_trades == 2
    assert_close_results(ed, sim)


def test_case_c_multi_ticker_costs_match_simulator() -> None:
    """Case C: two tickers, percent sizing, costs, tplusn=1 match Simulator."""
    bundle = case_c()
    ed = _run_ed(bundle)
    sim = _run_sim(bundle)
    assert ed.num_trades == 2
    assert_close_results(ed, sim)



def test_case_e_skip_vs_scale_down() -> None:
    """Case E: SKIP fills fewer opens than SCALE_DOWN; both match Simulator."""
    bundle = case_e()
    ed_skip = _run_ed(bundle, variant="skip")
    ed_scale = _run_ed(bundle, variant="scale_down")
    sim_skip = _run_sim(bundle, variant="skip")
    sim_scale = _run_sim(bundle, variant="scale_down")

    assert ed_skip.num_trades < ed_scale.num_trades
    assert ed_skip.num_trades == 1
    assert ed_scale.num_trades == 2
    assert_close_results(ed_skip, sim_skip)
    assert_close_results(ed_scale, sim_scale)


def test_short_signal_skipped() -> None:
    """A SHORT stock open produces no trade and a skip reason."""
    prices = [100.0, 110.0, 100.0, 90.0]
    strategies = [
        ScriptedStrategy(
            make_dataset(prices),
            opens=[0],
            closes=[2],
            tplusn=0,
            side=-1,
        )
    ]
    config = EngineConfig(initial_cash=10_000.0, trade_size=1_000.0)
    result = EventDrivenBacktest(
        strategies, config, market_data_factory=SCRIPT_ACCOUNTING_FACTORY
    ).run()
    assert result.num_trades == 0
    assert not result.skipped.empty
    assert result.skipped["reason"].astype(str).str.contains("short", case=False).any()


def test_two_passes_order_delayed_before_new() -> None:
    """On one day, a due delayed close is handled before a new open (E1).

    AAA closes with tplusn=1 so the close is due on bar 2. BBB opens on bar 2
    with tplusn=0. The event journal must show AAA's close signal/order/fill
    cascade before BBB's open cascade on that shared day.
    """
    closes = [100.0, 100.0, 100.0, 100.0]
    strategies: List[StrategyBase] = [
        ScriptedStrategy(make_dataset(closes, "AAA"), ticker="AAA", opens=[0], closes=[1], tplusn=1),
        ScriptedStrategy(make_dataset(closes, "BBB"), ticker="BBB", opens=[2], closes=[3], tplusn=0),
    ]
    config = EngineConfig(initial_cash=10_000.0, trade_size=1_000.0)
    result = EventDrivenBacktest(
        strategies, config, market_data_factory=SCRIPT_ACCOUNTING_FACTORY
    ).run()

    ## Both round trips should complete once delays work.
    assert result.num_trades == 2
    trades = result.trades_df.reset_index(drop=True)
    aaa = trades[trades["ticker"] == "AAA"]
    bbb = trades[trades["ticker"] == "BBB"]
    assert len(aaa) == 1 and len(bbb) == 1
    ## Delay contract: AAA close signals on bar 1 and fills on bar 2 — the same
    ## calendar day as BBB's same-day open. Without tplusn, AAA exits a day earlier.
    assert aaa.iloc[0]["exit_date"] == bbb.iloc[0]["entry_date"]
    ## On that shared day, delayed close must run before the new open (E1),
    ## so open count never reaches 2.
    assert int(result.n_open.max()) == 1
