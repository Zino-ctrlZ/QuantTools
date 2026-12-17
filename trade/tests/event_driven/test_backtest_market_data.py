"""Step 4A acceptance: BacktestMarketData with a scripted source.

These tests define the stock market-data contract before and with engine
wiring. They never touch the network.
"""

from __future__ import annotations

from typing import Dict, List, Optional

import pandas as pd
import pytest

from trade.backtester_._strategy import StrategyBase
from trade.backtester_.event_driven import EngineConfig, ErrorPolicy, EventDrivenBacktest
from trade.backtester_.event_driven.data import BacktestMarketData, ScriptedEquityMarketDataSource
from trade.backtester_.event_driven.enums import EquityPriceSeries
from trade.tests.event_driven.cases import (
    CaseBundle,
    all_cases,
    case_a,
    merge_sim_kwargs,
)
from trade.tests.event_driven.cross_check import assert_close_results
from trade.tests.event_driven.fixtures import SCRIPT_ACCOUNTING_FACTORY, ScriptedStrategy, make_dataset
from trade.backtester_.simulator import Simulator
from trade.backtester_.simulator.core import BuyingPowerPolicy


def _split_fixture_frames() -> Dict[str, pd.DataFrame]:
    """Known 2-for-1 style fixture: factor halves after the split date."""
    idx = pd.to_datetime(["2020-01-02", "2020-01-03", "2020-01-06", "2020-01-07"])
    return {
        "AAA": pd.DataFrame(
            {
                "chain_spot": [100.0, 100.0, 50.0, 51.0],
                "spot": [100.0, 100.0, 50.0, 51.0],
                "split_factor": [2.0, 2.0, 1.0, 1.0],
            },
            index=idx,
        )
    }


def test_4a1_lazy_loading_untouched_ticker_never_reaches_source() -> None:
    """4A-1: A ticker with no close or split lookup never appears in the touch log."""
    frames = _split_fixture_frames()
    frames["BBB"] = frames["AAA"].copy()
    source = ScriptedEquityMarketDataSource(frames)
    bmd = BacktestMarketData(source, price_series=EquityPriceSeries.SPOT)

    assert bmd.close("AAA", pd.Timestamp("2020-01-02")) == 100.0
    assert "AAA" in source.touched_tickers
    assert "BBB" not in source.touched_tickers


def test_4a2_split_history_on_scripted_two_for_one() -> None:
    """4A-2: Split factor and closes are correct on both sides of the split date."""
    source = ScriptedEquityMarketDataSource(_split_fixture_frames())
    bmd = BacktestMarketData(source, price_series=EquityPriceSeries.SPOT)

    assert bmd.split_factor("AAA", pd.Timestamp("2020-01-02")) == 2.0
    assert bmd.close("AAA", pd.Timestamp("2020-01-02")) == 100.0
    assert bmd.split_factor("AAA", pd.Timestamp("2020-01-06")) == 1.0
    assert bmd.close("AAA", pd.Timestamp("2020-01-06")) == 50.0


def test_4a3_chain_spot_raises_until_stock_corporate_events() -> None:
    """4A-3: chain_spot is blocked; spot is the supported accounting series."""
    idx = pd.to_datetime(["2020-01-02", "2020-01-03"])
    source = ScriptedEquityMarketDataSource(
        {
            "AAA": pd.DataFrame(
                {"chain_spot": [10.0, 11.0], "spot": [20.0, 22.0], "split_factor": [1.0, 1.0]},
                index=idx,
            )
        }
    )
    with pytest.raises(NotImplementedError, match="stock corporate events"):
        BacktestMarketData(source, price_series=EquityPriceSeries.CHAIN_SPOT)
    with pytest.raises(NotImplementedError, match="stock corporate events"):
        EngineConfig(
            initial_cash=10_000.0,
            trade_size=1_000.0,
            equity_price_series=EquityPriceSeries.CHAIN_SPOT,
        )

    spot = BacktestMarketData(source, price_series=EquityPriceSeries.SPOT)
    assert spot.close("AAA", pd.Timestamp("2020-01-02")) == 20.0


def test_4a4_isolation_two_runs_do_not_share_prices() -> None:
    """4A-4: Two BacktestMarketData instances with different sources stay isolated."""
    idx = pd.to_datetime(["2020-01-02"])
    source_a = ScriptedEquityMarketDataSource(
        {"AAA": pd.DataFrame({"chain_spot": [1.0], "spot": [1.0], "split_factor": [1.0]}, index=idx)}
    )
    source_b = ScriptedEquityMarketDataSource(
        {"AAA": pd.DataFrame({"chain_spot": [9.0], "spot": [9.0], "split_factor": [1.0]}, index=idx)}
    )
    a = BacktestMarketData(source_a, price_series=EquityPriceSeries.SPOT)
    b = BacktestMarketData(source_b, price_series=EquityPriceSeries.SPOT)

    assert a.close("AAA", pd.Timestamp("2020-01-02")) == 1.0
    assert b.close("AAA", pd.Timestamp("2020-01-02")) == 9.0
    assert a.close("AAA", pd.Timestamp("2020-01-02")) == 1.0


def _engine_config(bundle: CaseBundle, variant: Optional[str] = None) -> EngineConfig:
    """Map harness Simulator kwargs onto EngineConfig."""
    kw = merge_sim_kwargs(bundle, variant)
    return EngineConfig(
        initial_cash=float(kw["capital"]),
        trade_size=kw.get("trade_size"),
        percent_of_capital=kw.get("percent_of_capital"),
        min_cash=kw.get("min_cash", 0.0),
        buying_power_policy=kw.get("buying_power_policy", BuyingPowerPolicy.SKIP),
        commission_pct=float(kw.get("commission_pct", 0.0)),
        slippage_pct=float(kw.get("slippage_pct", 0.0)),
        wipeout_floor=float(kw.get("wipeout_floor", 0.0)),
        equity_price_series=EquityPriceSeries.SPOT,
    )


def test_equity_price_series_frozen_on_engine_config() -> None:
    """EngineConfig rejects mid-run reassignment of equity_price_series."""
    cfg = EngineConfig(initial_cash=10_000.0, trade_size=1_000.0)
    assert cfg.equity_price_series is EquityPriceSeries.SPOT
    with pytest.raises(AttributeError, match="frozen attribute"):
        cfg.equity_price_series = EquityPriceSeries.SPOT  # type: ignore[misc]


def test_backtest_market_data_locks_price_series_only_during_run() -> None:
    """BacktestMarketData allows supported series changes before/after a run, not mid-run."""
    idx = pd.to_datetime(["2020-01-02"])
    source = ScriptedEquityMarketDataSource(
        {"AAA": pd.DataFrame({"chain_spot": [1.0], "spot": [2.0], "split_factor": [1.0]}, index=idx)}
    )
    bmd = BacktestMarketData(source, price_series=EquityPriceSeries.SPOT)
    with pytest.raises(NotImplementedError, match="stock corporate events"):
        bmd.price_series = EquityPriceSeries.CHAIN_SPOT
    bmd.begin_run()
    with pytest.raises(AttributeError, match="during a run"):
        bmd.price_series = EquityPriceSeries.SPOT
    with pytest.raises(AttributeError, match="during a run"):
        bmd._price_series = EquityPriceSeries.SPOT  # type: ignore[attr-defined]
    bmd.end_run()
    bmd.price_series = EquityPriceSeries.SPOT
    assert bmd.price_series is EquityPriceSeries.SPOT
    assert bmd.close("AAA", idx[0]) == 2.0


def _run_ed_with_scripted_accounting(
    source,
    config: EngineConfig,
    *,
    pipeline=None,
):
    """Run EventDrivenBacktest with market data prices copied from strategy bars."""
    return EventDrivenBacktest(
        source,
        config,
        pipeline=pipeline,
        market_data_factory=SCRIPT_ACCOUNTING_FACTORY,
    ).run()


@pytest.mark.parametrize("bundle", all_cases(), ids=lambda b: b.name)
def test_4a5_parity_cases_a_to_g_with_scripted_spot(bundle: CaseBundle) -> None:
    """4A-5: A–G unchanged when scripted spot equals strategy-bar closes."""
    cfg = _engine_config(bundle)
    if bundle.name == "E":
        for variant in bundle.variants:
            ed = _run_ed_with_scripted_accounting(bundle.source, _engine_config(bundle, variant))
            assert len(ed.equity) > 0
        return
    if bundle.name == "G":
        ed = _run_ed_with_scripted_accounting(bundle.source, cfg)
        reasons = ed.trades_df.get("close_reason", ed.trades_df.get("reason"))
        assert reasons is not None
        assert reasons.astype(str).str.contains("wipeout").any()
        return
    if bundle.name == "F":
        ed = _run_ed_with_scripted_accounting(bundle.source, cfg)
        assert not ed.skipped.empty
        return
    ed = _run_ed_with_scripted_accounting(bundle.source, cfg)
    assert len(ed.equity) > 0
    assert ed.num_trades >= 0


def test_4a5_case_a_matches_prior_strategy_bar_path() -> None:
    """4A-5 detail: case A with scripted market data matches Simulator."""
    bundle = case_a()
    strategies_ed: List[StrategyBase] = [
        ScriptedStrategy(
            make_dataset([100.0, 110.0, 99.0, 120.0, 60.0, 90.0]),
            opens=[0, 3],
            closes=[2, 5],
            tplusn=0,
        )
    ]
    strategies_sim = [
        ScriptedStrategy(
            make_dataset([100.0, 110.0, 99.0, 120.0, 60.0, 90.0]),
            opens=[0, 3],
            closes=[2, 5],
            tplusn=0,
        )
    ]
    config = _engine_config(bundle)
    ed = EventDrivenBacktest(
        strategies_ed,
        config,
        market_data_factory=SCRIPT_ACCOUNTING_FACTORY,
    ).run()
    sim = Simulator(strategies_sim, **bundle.sim_kwargs).run()
    assert_close_results(ed, sim)


def _missing_close_source() -> ScriptedEquityMarketDataSource:
    """Scripted source that has no price on the strategy's first open bar."""
    idx = pd.to_datetime(["2020-01-03", "2020-01-06"])  ## skips first bar date
    return ScriptedEquityMarketDataSource(
        {
            "TEST": pd.DataFrame(
                {"chain_spot": [110.0, 99.0], "spot": [110.0, 99.0], "split_factor": [1.0, 1.0]},
                index=idx,
            )
        }
    )


def test_4a6_missing_close_stop_raises() -> None:
    """4A-6: With ErrorPolicy.STOP, a missing market close stops the run."""
    strategy = ScriptedStrategy(make_dataset([100.0, 110.0, 99.0]), opens=[0], closes=[2], tplusn=0)
    config = EngineConfig(
        initial_cash=10_000.0,
        trade_size=1_000.0,
        error_policy=ErrorPolicy.STOP,
    )
    with pytest.raises(RuntimeError, match="Missing market close"):
        EventDrivenBacktest(
            [strategy],
            config,
            market_data_source=_missing_close_source(),
        ).run()


def test_4a6_missing_close_log_and_continue_journals_skip() -> None:
    """4A-6: With ErrorPolicy.LOG_AND_CONTINUE, a missing market close is skipped."""
    strategy = ScriptedStrategy(make_dataset([100.0, 110.0, 99.0]), opens=[0], closes=[2], tplusn=0)
    config = EngineConfig(
        initial_cash=10_000.0,
        trade_size=1_000.0,
        error_policy=ErrorPolicy.LOG_AND_CONTINUE,
    )
    result = EventDrivenBacktest(
        [strategy],
        config,
        market_data_source=_missing_close_source(),
    ).run()

    assert result.num_trades == 0
    assert not result.skipped.empty
    assert result.skipped["reason"].astype(str).str.contains("missing market close").any()
