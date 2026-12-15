"""Step 3 acceptance tests: BookRouting (case F), WipeoutGuard (case G), validate_events."""

from __future__ import annotations

import pandas as pd
import pytest

from trade.backtester_.event_driven.config import EngineConfig
from trade.backtester_.event_driven.engine import EventDrivenBacktest
from trade.backtester_.event_driven.events import StopEvent
from trade.backtester_.event_driven.scheduler import EventScheduler
from trade.backtester_.simulator import Simulator
from trade.tests.event_driven.cases import case_f, case_g
from trade.tests.event_driven.cross_check import assert_close_results
from trade.tests.event_driven.fixtures import SCRIPT_ACCOUNTING_FACTORY


def _engine_config_from_sim_kwargs(sim_kwargs: dict, *, validate_events: bool = False) -> EngineConfig:
    """Build an ``EngineConfig`` from a case bundle's ``sim_kwargs``."""
    return EngineConfig(
        initial_cash=sim_kwargs["capital"],
        trade_size=sim_kwargs.get("trade_size"),
        percent_of_capital=sim_kwargs.get("percent_of_capital"),
        min_cash=sim_kwargs.get("min_cash", 0.0),
        commission_pct=sim_kwargs.get("commission_pct", 0.0),
        slippage_pct=sim_kwargs.get("slippage_pct", 0.0),
        wipeout_floor=sim_kwargs.get("wipeout_floor", 0.0),
        validate_events=validate_events,
    )


def test_case_f_book_routing_matches_simulator() -> None:
    """Case F: SystematicMultiAsset max_open_trades=2 vetoes the third open."""
    bundle = case_f()
    sim_res = Simulator(bundle.source, **bundle.sim_kwargs).run()
    cfg = _engine_config_from_sim_kwargs(bundle.sim_kwargs, validate_events=True)
    ed_res = EventDrivenBacktest(
        bundle.source, cfg, market_data_factory=SCRIPT_ACCOUNTING_FACTORY
    ).run()

    assert_close_results(sim_res, ed_res)
    assert ed_res.num_trades == 2
    assert len(ed_res.skipped) == 1
    assert "book:" in str(ed_res.skipped.iloc[0]["reason"])


def test_case_g_wipeout_guard_matches_simulator() -> None:
    """Case G: 3x leveraged long drops below wipeout_floor, closes, and stops early."""
    bundle = case_g()
    sim_res = Simulator(bundle.source, **bundle.sim_kwargs).run()
    cfg = _engine_config_from_sim_kwargs(bundle.sim_kwargs, validate_events=True)
    ed_res = EventDrivenBacktest(
        bundle.source, cfg, market_data_factory=SCRIPT_ACCOUNTING_FACTORY
    ).run()

    assert_close_results(sim_res, ed_res)
    assert ed_res.num_trades == 1
    trades = [row for rows in ed_res.trades.values() for row in rows]
    assert len(trades) == 1
    assert trades[0].close_reason == "wipeout"


def test_scheduler_validate_events_rejects_bad_field_type() -> None:
    """EventScheduler(validate_events=True) raises TypeError on a malformed event."""
    scheduler = EventScheduler(validate_events=True)
    bad_event = StopEvent(
        event_id=1,
        parent_event_id=None,
        datetime=pd.Timestamp("2025-01-02"),
        reason=12345,  # type: ignore[arg-type]
    )
    with pytest.raises(TypeError, match="StopEvent.reason"):
        scheduler.push(bad_event)
