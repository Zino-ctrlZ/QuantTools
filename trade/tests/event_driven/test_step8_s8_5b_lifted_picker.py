"""S8.5 B: options scoring runs on the lifted picker, not EVD ``OrderPicker``."""

from __future__ import annotations

import ast
import inspect
import pkgutil
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
import pytest

import trade.backtester_.event_driven.actors.risk_manager.picker as picker_pkg
from trade.backtester_.event_driven.actors.risk_manager.picker import (
    OrderPicker,
    ScoringConfigs,
    builder,
    order_picker,
)
from trade.backtester_.event_driven.actors.risk_manager.picker.core import ScoringRequest
from trade.backtester_.event_driven.cash import build_shared_cash
from trade.backtester_.event_driven.dataclasses.order_request import OrderRequest
from trade.backtester_.event_driven.enums import Product, ResultsEnum
from trade.backtester_.event_driven.ids import SignalID, TradeID
from trade.backtester_.event_driven.portfolio import Portfolio, PortfolioView, TradeLedger

SESSION = pd.Timestamp("2020-01-02")
SPOT = 100.0


def _request(signal_id: str, budget: float = 1_000.0) -> OrderRequest:
    """Options open request for TEST on ``SESSION``."""
    cash = build_shared_cash(initial_cash=100_000.0, trade_size=1_000.0)
    view = PortfolioView(Portfolio(cash, TradeLedger(), initial_capital=100_000.0, strategy_keys=[]))
    return OrderRequest(
        date=SESSION,
        symbol="TEST",
        strategy_key="k",
        side=1,
        budget=budget,
        signal_id=signal_id,
        multiplier=1.0,
        bar_index=0,
        parent_event_id=1,
        portfolio=view,
        product=Product.OPTIONS,
        option_type="c",
        spot=SPOT,
        chain_spot=SPOT,
    )


def _synthetic_chain() -> pd.DataFrame:
    """Call chain over two expiries with IV already filled (no rate lookups)."""
    rows = []
    for exp, dte in (("2020-06-19", 169), ("2020-07-17", 197)):
        for strike in range(90, 141, 5):
            mid = max(0.3, (SPOT - strike) * 0.5 + 6.0 - (strike - 90) * 0.05)
            rows.append(
                {
                    "root": "TEST",
                    "right": "C",
                    "strike": float(strike),
                    "expiration": pd.Timestamp(exp),
                    "dte": dte,
                    "opttick": f"TEST{exp.replace('-', '')}C{strike}",
                    "midpoint": mid,
                    "closebid": mid * 0.95,
                    "closeask": mid * 1.05,
                    "open_interest": 200 + strike,
                    "iv": 0.3,
                    "delta": max(0.05, 0.9 - (strike - 90) * 0.015),
                    "theta": -0.01 * mid,
                }
            )
    return pd.DataFrame(rows)


def _imported_names(source: str) -> List[str]:
    """Return dotted import names from ``source`` (modules and ``from … import`` aliases)."""
    tree = ast.parse(source)
    names: List[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            for alias in node.names:
                names.append(f"{node.module}.{alias.name}")
    return names


def test_picker_package_never_imports_evd_order_picker() -> None:
    """Picker modules must not import anything from ``EventDriven``."""
    pkg_dir = Path(picker_pkg.__file__).resolve().parent
    for info in pkgutil.iter_modules(picker_pkg.__path__):
        source = (pkg_dir / f"{info.name}.py").read_text(encoding="utf-8")
        imported = _imported_names(source)
        for name in imported:
            assert not (name == "EventDriven" or name.startswith("EventDriven.")), (
                f"{info.name} imports {name}"
            )


def test_scoring_path_does_not_instantiate_evd_order_picker(monkeypatch: pytest.MonkeyPatch) -> None:
    """Scoring pick succeeds while EVD ``OrderPicker`` init / get_order explode."""
    from EventDriven.riskmanager.picker import order_picker as evd_mod

    def _boom(*_a: Any, **_k: Any) -> None:
        raise AssertionError("EVD OrderPicker must not be used")

    monkeypatch.setattr(evd_mod.OrderPicker, "__init__", _boom)
    monkeypatch.setattr(evd_mod.OrderPicker, "get_order", _boom)
    monkeypatch.setattr(builder, "_load_chain", lambda _req: _synthetic_chain())

    picker = OrderPicker(start_date="2020-01-01", end_date="2020-01-31")
    order = picker.pick(_request(str(SignalID.generate("TEST", SESSION, "LONG"))))
    assert order.ok, order
    assert order.data.quantity == 1
    assert order.scores is not None and order.metrics is not None
    assert len(order.data.long) == 1 and len(order.data.short) == 1


@pytest.mark.parametrize("strategy", ["vertical", "naked"])
def test_lifted_builder_matches_evd_builder(monkeypatch: pytest.MonkeyPatch, strategy: str) -> None:
    """Same chain + config → same scored ranking and same order as EVD builder."""
    from EventDriven.configs.core import ScoringConfigs as EvdScoringConfigs
    from EventDriven.dataclasses.orders import OrderRequest as EvdOrderRequest
    from EventDriven.riskmanager.picker import builder as evd_builder

    monkeypatch.setattr(builder, "_load_chain", lambda _req: _synthetic_chain())
    monkeypatch.setattr(evd_builder, "populate_cache_with_chain", lambda **_k: _synthetic_chain())

    knobs: Dict[str, Any] = dict(strategy=strategy, target_dte=180, dte_tolerance=60, mid_upper_limit=10.0)
    ours_cfg = ScoringConfigs(**knobs)
    evd_cfg = EvdScoringConfigs(**knobs)
    ours_req = ScoringRequest(date=SESSION, symbol="TEST", option_type="c", chain_spot=SPOT, signal_id="sig")
    evd_req = EvdOrderRequest(
        date=SESSION, symbol="TEST", option_type="c", max_close=10.0, tick_cash=1000.0,
        direction="LONG", signal_id="sig", is_tick_cash_scaled=True, spot=SPOT, chain_spot=SPOT,
    )

    ours_chain = builder.build_scored_chain(ours_req, ours_cfg)
    evd_chain = evd_builder.build_scored_chain(evd_req, evd_cfg)
    assert not ours_chain.empty
    pd.testing.assert_frame_equal(
        ours_chain.reset_index(drop=True), evd_chain.reset_index(drop=True), check_dtype=False
    )

    ours = builder.order_builder(ours_req, ours_cfg)
    evd = evd_builder.order_builder(evd_req, evd_cfg)
    assert ours["result"] == evd["result"] == ResultsEnum.SUCCESSFUL.value
    assert str(ours["data"]["trade_id"]) == str(evd["data"]["trade_id"])
    assert ours["data"]["close"] == pytest.approx(evd["data"]["close"])
    for key, value in evd["scores"].items():
        assert ours["scores"][key] == pytest.approx(value, nan_ok=True)
    assert ours["metrics"]["min_dte"] == evd["metrics"]["min_dte"]


def test_hybrid_fallback_retries_other_strategy(monkeypatch: pytest.MonkeyPatch) -> None:
    """Primary miss with hybrid on → one retry with the reverse strategy."""
    seen = []

    def _fake_builder(req: ScoringRequest, configs: ScoringConfigs) -> Dict[str, Any]:
        seen.append((configs.strategy, configs.mid_upper_limit))
        if configs.strategy == "vertical":
            return {"result": ResultsEnum.NO_CONTRACTS_FOUND.value, "data": None}
        tid = TradeID("&L:TEST20200619C100")
        return {"result": ResultsEnum.SUCCESSFUL.value,
                "data": {"trade_id": tid, "close": 2.0, "long": ["TEST20200619C100"], "quantity": 1}}

    monkeypatch.setattr(order_picker, "order_builder", _fake_builder)
    cfg = ScoringConfigs(hybrid_strategy_enabled=True)
    picker = OrderPicker(start_date="2020-01-01", end_date="2020-01-31", scoring=cfg)
    order = picker.pick(_request("sig", budget=750.0))
    assert order.ok
    assert seen == [("vertical", 7.5), ("naked", 7.5)]
    ## Shared config is never mutated by per-request copies.
    assert cfg.strategy == "vertical" and cfg.mid_upper_limit == 5


def test_product_aware_stock_vs_options_scripted() -> None:
    """STOCK always builds an equity id; scripted OPTIONS uses mapping or fail."""
    stock_req = _request(str(SignalID.generate("TEST", SESSION, "LONG")))
    stock_req.product = Product.STOCK
    stock_picker = OrderPicker()
    stock_order = stock_picker.pick(stock_req)
    assert stock_order.ok
    assert stock_order.data.trade_id == TradeID.for_equity("TEST")
    assert stock_order.data.close is None and stock_order.data.quantity == 0

    pkg = TradeID("&L:TEST20200619C100")
    mapped = OrderPicker(mapping={"TEST": pkg})
    hit = mapped.pick(_request("sig"))
    assert hit.ok and hit.data.trade_id == pkg

    failed = OrderPicker(fail=True, fail_result=ResultsEnum.NO_CONTRACTS_FOUND)
    miss = failed.pick(_request("sig"))
    assert not miss.ok
    assert miss.result is ResultsEnum.NO_CONTRACTS_FOUND
    assert not hasattr(miss, "fail_reason")
    assert "fail_reason" not in inspect.signature(OrderPicker.__init__).parameters


def test_scoring_configs_exported_from_risk_manager() -> None:
    """Package re-export; canonical home is ``event_driven.config.scoring``."""
    from trade.backtester_.event_driven.actors.risk_manager import ScoringConfigs as RmScoringConfigs
    from trade.backtester_.event_driven.config import ScoringConfigs as CfgScoringConfigs

    assert RmScoringConfigs is ScoringConfigs
    assert CfgScoringConfigs is ScoringConfigs


def test_scoring_configs_dte_rule() -> None:
    """Symmetric and asymmetric DTE tolerances cannot be mixed."""
    with pytest.raises(ValueError):
        ScoringConfigs(dte_tolerance=10, above_dte_tolerance=5, below_dte_tolerance=5)
    with pytest.raises(ValueError):
        ScoringConfigs(dte_tolerance=None, above_dte_tolerance=5)
    cfg = ScoringConfigs(dte_tolerance=None, above_dte_tolerance=30, below_dte_tolerance=10)
    assert np.isclose(cfg.target_dte, 200)
