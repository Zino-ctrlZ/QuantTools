"""S8.1: RiskManager owns the SignalEvent seat; stock path stays green."""

from __future__ import annotations

from trade.backtester_.event_driven import EngineConfig, EventDrivenBacktest, PipelineSpec
from trade.backtester_.event_driven.actors.base import RiskManagerBase
from trade.backtester_.event_driven.actors.risk_manager import OrderPlanner, OrderPicker, RiskManager
from trade.backtester_.event_driven.config import ScoringConfigs
from trade.backtester_.event_driven.enums import Product
from trade.backtester_.event_driven.events import SignalEvent
from trade.tests.event_driven.cases import case_a
from trade.tests.event_driven.fixtures import SCRIPT_ACCOUNTING_FACTORY, ScriptedStrategy, make_dataset


def test_risk_manager_subclasses_role_base() -> None:
    """Stock RiskManager fills the PipelineSpec risk_manager role."""
    assert issubclass(RiskManager, RiskManagerBase)


def test_order_planner_helper_is_not_an_actor() -> None:
    """Demoted planner has build_request/plan_close and does not advertise listens_to."""
    assert hasattr(OrderPlanner, "build_request")
    assert hasattr(OrderPlanner, "plan_close")
    assert not hasattr(OrderPlanner, "listens_to")


def test_default_signal_listeners_are_risk_manager() -> None:
    """Default crew maps SignalEvent to RiskManager, not OrderPlanner."""
    from trade.backtester_.event_driven.market_data import load_strategy_bars

    prices = [100.0, 110.0, 99.0, 120.0, 60.0, 90.0]
    strategies = [
        ScriptedStrategy(make_dataset(prices), opens=[0, 3], closes=[2, 5], tplusn=0)
    ]
    config = EngineConfig(initial_cash=100_000.0, trade_size=1_000.0)
    engine = EventDrivenBacktest(
        strategies,
        config,
        market_data_factory=SCRIPT_ACCOUNTING_FACTORY,
    )
    ## Mirror run() wiring so we can inspect the frozen listener map without a full walk.
    strategies_map = engine._build_strategies()  # noqa: SLF001
    start = engine._resolve_start(strategies_map)  # noqa: SLF001
    bars = load_strategy_bars(strategies_map, start_date=start)
    market_data = engine._build_market_data(strategies_map, bars, start)  # noqa: SLF001
    keys = list(strategies_map)
    cash, portfolio, view, _journal, sync, delays = engine._build_portfolio_stack(  # noqa: SLF001
        keys, strategies_map
    )
    actors = engine._compose_actors(  # noqa: SLF001
        engine._book,  # noqa: SLF001
        strategies_map,
        bars,
        market_data,
        portfolio,
        view,
        cash,
        sync,
        delays,
    )
    pipeline = engine._freeze_pipeline(actors)  # noqa: SLF001
    listeners = pipeline.listeners.get(SignalEvent, ())
    assert listeners, "SignalEvent must have at least one listener"
    assert all(isinstance(actor, RiskManager) for actor in listeners)
    assert all(type(actor).__name__ != "OrderPlanner" for actor in listeners)


def test_case_a_still_green_with_risk_manager() -> None:
    """Case A round-trips unchanged after the seat swap."""
    bundle = case_a()
    strategies = [
        ScriptedStrategy(
            make_dataset([100.0, 110.0, 99.0, 120.0, 60.0, 90.0]),
            opens=[0, 3],
            closes=[2, 5],
            tplusn=0,
        )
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


def test_empty_pipeline_spec_keeps_risk_manager_default() -> None:
    """Empty PipelineSpec still installs RiskManager as the signal→order seat."""
    bundle = case_a()
    prices = [100.0, 110.0, 99.0, 120.0, 60.0, 90.0]
    config = EngineConfig(
        initial_cash=float(bundle.sim_kwargs["capital"]),
        trade_size=float(bundle.sim_kwargs["trade_size"]),
    )
    strategies = [
        ScriptedStrategy(make_dataset(prices), opens=[0, 3], closes=[2, 5], tplusn=0)
    ]
    result = EventDrivenBacktest(
        strategies,
        config,
        pipeline=PipelineSpec(),
        market_data_factory=SCRIPT_ACCOUNTING_FACTORY,
    ).run()
    assert result.num_trades == 2


def test_engine_config_wires_product_scoring_into_default_risk_manager() -> None:
    """Compose passes EngineConfig.product / scoring / fallback into RiskManager."""
    from trade.backtester_.event_driven.market_data import load_strategy_bars

    prices = [100.0, 110.0, 99.0, 120.0, 60.0, 90.0]
    strategies = [
        ScriptedStrategy(make_dataset(prices), opens=[0], closes=[1], tplusn=0)
    ]
    scoring = ScoringConfigs(strategy="naked", target_dte=60, dte_tolerance=30)
    config = EngineConfig(
        initial_cash=100_000.0,
        trade_size=1_000.0,
        product=Product.OPTIONS,
        scoring=scoring,
        fallback_to_stock=True,
    )
    engine = EventDrivenBacktest(
        strategies,
        config,
        market_data_factory=SCRIPT_ACCOUNTING_FACTORY,
    )
    strategies_map = engine._build_strategies()  # noqa: SLF001
    start = engine._resolve_start(strategies_map)  # noqa: SLF001
    bars = load_strategy_bars(strategies_map, start_date=start)
    market_data = engine._build_market_data(strategies_map, bars, start)  # noqa: SLF001
    keys = list(strategies_map)
    cash, portfolio, view, _journal, sync, delays = engine._build_portfolio_stack(  # noqa: SLF001
        keys, strategies_map
    )
    actors = engine._compose_actors(  # noqa: SLF001
        engine._book,  # noqa: SLF001
        strategies_map,
        bars,
        market_data,
        portfolio,
        view,
        cash,
        sync,
        delays,
    )
    risk = next(a for a in actors if isinstance(a, RiskManager))
    assert risk.product is Product.OPTIONS
    assert risk.fallback_to_stock is True
    assert isinstance(risk.picker, OrderPicker)
    assert risk.picker.can_pick_options
    assert risk.picker.scoring_config is scoring
    assert risk.picker.scoring_config.strategy == "naked"
    assert risk.picker.start_date == bars.calendar[0]
    assert risk.picker.end_date == bars.calendar[-1]
