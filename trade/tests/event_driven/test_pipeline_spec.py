"""PipelineSpec: ready instances and zero-arg callables via ``__post_init__``."""

from __future__ import annotations

from typing import Iterator, List, Optional, Type

import pytest

from trade.backtester_.event_driven import EngineConfig, EventDrivenBacktest, PipelineSpec
from trade.backtester_.event_driven.actors.base import BrokerBase, PortfolioManagerBase, RiskManagerBase, RunContext
from trade.backtester_.event_driven.actors.portfolio_manager import PortfolioManager
from trade.backtester_.event_driven.actors.risk_manager import RiskManager
from trade.backtester_.event_driven.events import Event, OrderEvent
from trade.tests.event_driven.cases import case_a
from trade.tests.event_driven.fixtures import SCRIPT_ACCOUNTING_FACTORY, ScriptedStrategy, make_dataset


class CountingBroker(BrokerBase):
    """Broker stub that records it was installed (does not fill)."""

    def __init__(self) -> None:
        """Mark this stub as constructed."""
        self.built = True

    def listens_to(self) -> List[Type[Event]]:
        """Listen to orders like the stock broker."""
        return [OrderEvent]

    def on_event(self, event: Event, ctx: RunContext) -> Optional[Iterator[Event]]:
        """Ignore orders (slot-resolution tests only)."""
        return None


def test_pipeline_spec_resolves_callable_in_post_init() -> None:
    """Zero-arg callables become role instances inside ``__post_init__``."""
    spec = PipelineSpec(broker=lambda: CountingBroker())
    assert isinstance(spec.broker, CountingBroker)
    assert spec.broker.built is True


def test_pipeline_spec_keeps_initialized_instance() -> None:
    """Initialized role instances stay as-is after ``__post_init__``."""
    broker = CountingBroker()
    spec = PipelineSpec(broker=broker)
    assert spec.broker is broker


def test_pipeline_spec_rejects_wrong_role() -> None:
    """A slot must match its role base."""
    with pytest.raises(ValueError, match="portfolio_manager"):
        PipelineSpec(portfolio_manager=CountingBroker())  # type: ignore[arg-type]


def test_stock_default_is_portfolio_manager_base() -> None:
    """Stock portfolio manager subclasses the role base used by PipelineSpec."""
    assert issubclass(PortfolioManager, PortfolioManagerBase)


def test_stock_default_risk_manager_is_role_base() -> None:
    """Stock RiskManager subclasses the role base used by PipelineSpec."""
    assert issubclass(RiskManager, RiskManagerBase)


def test_case_a_with_default_and_empty_pipeline() -> None:
    """``None`` pipeline and empty ``PipelineSpec`` both keep case A green."""
    bundle = case_a()
    prices = [100.0, 110.0, 99.0, 120.0, 60.0, 90.0]
    config = EngineConfig(
        initial_cash=float(bundle.sim_kwargs["capital"]),
        trade_size=float(bundle.sim_kwargs["trade_size"]),
    )
    for pipeline in (None, PipelineSpec()):
        strategies = [
            ScriptedStrategy(make_dataset(prices), opens=[0, 3], closes=[2, 5], tplusn=0)
        ]
        result = EventDrivenBacktest(
            strategies,
            config,
            pipeline=pipeline,
            market_data_factory=SCRIPT_ACCOUNTING_FACTORY,
        ).run()
        assert result.num_trades == 2
