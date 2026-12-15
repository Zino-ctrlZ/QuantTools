"""Corporate stage with ``NoCorporateEvents`` — no portfolio mutations."""

from __future__ import annotations

from typing import List

import pandas as pd

from trade.backtester_.event_driven import EngineConfig, EventDrivenBacktest
from trade.backtester_.event_driven.actors.corporate import CorporateEventActor
from trade.backtester_.event_driven.corporate import CorporateEvent, NoCorporateEvents
from trade.backtester_.event_driven.enums import Stage
from trade.backtester_.event_driven.engine import _STAGES
from trade.tests.event_driven.cases import case_a, merge_sim_kwargs
from trade.tests.event_driven.cross_check import assert_close_results
from trade.tests.event_driven.fixtures import SCRIPT_ACCOUNTING_FACTORY
from trade.backtester_.simulator import Simulator


def test_corporate_stage_precedes_revalue() -> None:
    """Day loop runs CORPORATE before REVALUE."""
    assert _STAGES[0] is Stage.CORPORATE
    assert _STAGES[1] is Stage.REVALUE


def test_no_corporate_events_always_empty() -> None:
    """Default source returns no events on any date."""
    source = NoCorporateEvents()
    assert source.events_on(pd.Timestamp("2020-01-02")) == ()
    assert source.events_on(pd.Timestamp("2024-06-15")) == ()


def test_corporate_actor_noop_on_empty_source() -> None:
    """Actor yields nothing when the source is empty."""
    from trade.backtester_.event_driven.actors.base import RunContext
    from trade.backtester_.event_driven.scheduler import EventScheduler

    actor = CorporateEventActor(NoCorporateEvents())
    ctx = RunContext(today=pd.Timestamp("2020-01-02"), scheduler=EventScheduler())
    assert actor.on_stage(Stage.REVALUE, ctx) is None
    assert actor.on_stage(Stage.CORPORATE, ctx) is None


def test_corporate_actor_ignores_nonempty_without_handlers() -> None:
    """Non-empty source yields nothing until handlers exist (no portfolio events)."""
    from trade.backtester_.event_driven.actors.base import RunContext
    from trade.backtester_.event_driven.corporate.source import CorporateEventSource
    from trade.backtester_.event_driven.scheduler import EventScheduler

    class _OneEvent(CorporateEventSource):
        def events_on(self, date: pd.Timestamp) -> List[CorporateEvent]:
            return [CorporateEvent(symbol="AAA", ex_date=date)]

    actor = CorporateEventActor(_OneEvent())
    ctx = RunContext(today=pd.Timestamp("2020-01-02"), scheduler=EventScheduler())
    assert actor.on_stage(Stage.CORPORATE, ctx) is None
    assert actor.listens_to() == []


def test_case_a_unchanged_with_default_no_corporate_events() -> None:
    """A–G path: default NoCorporateEvents does not change Case A vs Simulator."""
    bundle = case_a()
    cfg = EngineConfig(
        initial_cash=float(merge_sim_kwargs(bundle)["capital"]),
        trade_size=merge_sim_kwargs(bundle).get("trade_size", 1_000.0),
    )
    ed = EventDrivenBacktest(
        bundle.source,
        cfg,
        market_data_factory=SCRIPT_ACCOUNTING_FACTORY,
    ).run()
    sim = Simulator(bundle.source, **merge_sim_kwargs(bundle)).run()
    assert_close_results(ed, sim)
