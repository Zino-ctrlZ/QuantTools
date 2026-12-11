"""Scripted acceptance cases for the event-driven build (A–C, E–G).

Each builder returns strategies or a book plus Simulator kwargs so later steps
can run the event-driven engine and optionally cross-check overlapping
long-only stories against ``Simulator``. Cases A–E are plain strategy lists;
F and G use a book (F for the open-trades cap, G for leveraged wipeout).

Core Dataclasses:
    CaseBundle: One named case with source, sim kwargs, and optional variants.

Core Functions:
    case_a … case_g: Builders for the seven harness shapes.
    all_cases: Ordered list of every bundle.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Union

from trade.backtester_._strategy import StrategyBase
from trade.backtester_.simulator import BuyingPowerPolicy
from trade.backtester_.systematic import Sleeve, SystematicMultiAsset
from trade.tests.event_driven.fixtures import ScriptedStrategy, make_dataset

## Shared capital for A–E so trade_size / percent sizing is easy to hand-check.
_CAPITAL = 10_000.0


@dataclass(frozen=True)
class CaseBundle:
    """One scripted acceptance case for the event-driven harness.

    Attributes:
        name: Case letter (``A`` … ``G``).
        source: Strategy list (A–E) or ``SystematicMultiAsset`` book (F–G).
        sim_kwargs: Keyword args for ``Simulator(...).run`` / ``book.simulate``.
        variants: Optional named sim-kwargs overlays (case E SKIP vs SCALE_DOWN).
        notes: Short reminder of what the case is meant to prove.
    """

    name: str
    source: Union[List[StrategyBase], SystematicMultiAsset]
    sim_kwargs: Dict[str, Any]
    variants: Mapping[str, Dict[str, Any]] = field(default_factory=dict)
    notes: str = ""


def case_a() -> CaseBundle:
    """One ticker, same-bar fills, two round trips, fixed size, no costs.

    Returns:
        Case A bundle for Step 1 walking-skeleton acceptance.
    """
    closes = [100.0, 110.0, 99.0, 120.0, 60.0, 90.0]
    strategy = ScriptedStrategy(make_dataset(closes), opens=[0, 3], closes=[2, 5], tplusn=0)
    return CaseBundle(
        name="A",
        source=[strategy],
        sim_kwargs={
            "capital": _CAPITAL,
            "trade_size": 1_000.0,
            "commission_pct": 0.0,
            "slippage_pct": 0.0,
        },
        notes="Walking skeleton: two round trips, tplusn=0, fixed trade_size.",
    )


def case_b() -> CaseBundle:
    """Case A with a one-bar fill delay.

    Returns:
        Case B bundle for Step 2 delay acceptance.
    """
    closes = [100.0, 110.0, 99.0, 120.0, 60.0, 90.0, 95.0]
    strategy = ScriptedStrategy(make_dataset(closes), opens=[0, 3], closes=[2, 5], tplusn=1)
    return CaseBundle(
        name="B",
        source=[strategy],
        sim_kwargs={
            "capital": _CAPITAL,
            "trade_size": 1_000.0,
            "commission_pct": 0.0,
            "slippage_pct": 0.0,
        },
        notes="Case A path with tplusn=1.",
    )


def case_c() -> CaseBundle:
    """Two tickers, half capital each, one-bar delay, non-zero costs.

    Returns:
        Case C bundle for Step 2 multi-ticker and cost acceptance.
    """
    closes_a = [100.0, 105.0, 110.0, 100.0, 95.0, 100.0]
    closes_b = [50.0, 52.0, 55.0, 53.0, 50.0, 48.0]
    strategies: List[StrategyBase] = [
        ScriptedStrategy(make_dataset(closes_a, "AAA"), ticker="AAA", opens=[0], closes=[3], tplusn=1),
        ScriptedStrategy(make_dataset(closes_b, "BBB"), ticker="BBB", opens=[1], closes=[4], tplusn=1),
    ]
    return CaseBundle(
        name="C",
        source=strategies,
        sim_kwargs={
            "capital": _CAPITAL,
            "percent_of_capital": 0.5,
            "commission_pct": 0.001,
            "slippage_pct": 0.002,
            "min_cash": None,
        },
        notes="Two tickers, percent_of_capital=0.5, tplusn=1, costs on.",
    )



def case_e() -> CaseBundle:
    """Tight cash floor under SKIP and SCALE_DOWN, plus same-bar open and close.

    Two siblings compete for cash at 60% each. A third strategy lists the same
    bar for open and close so the harness can prove open-wins-over-close (E2).

    Returns:
        Case E bundle with ``skip`` and ``scale_down`` variants.
    """
    flat = [100.0, 100.0, 100.0, 100.0]
    strategies: List[StrategyBase] = [
        ScriptedStrategy(make_dataset(flat, "AAA"), ticker="AAA", opens=[0], closes=[2], tplusn=0),
        ScriptedStrategy(make_dataset(flat, "BBB"), ticker="BBB", opens=[0], closes=[2], tplusn=0),
        ## Same bar in opens and closes: while flat, open wins and close is ignored.
        ScriptedStrategy(
            make_dataset(flat, "CCC"),
            ticker="CCC",
            opens=[1],
            closes=[1],
            tplusn=0,
        ),
    ]
    base = {
        "capital": 1.0,
        "percent_of_capital": 0.6,
        "min_cash": 0.0,
        "commission_pct": 0.0,
        "slippage_pct": 0.0,
    }
    return CaseBundle(
        name="E",
        source=strategies,
        sim_kwargs={**base, "buying_power_policy": BuyingPowerPolicy.SKIP},
        variants={
            "skip": {"buying_power_policy": BuyingPowerPolicy.SKIP},
            "scale_down": {"buying_power_policy": BuyingPowerPolicy.SCALE_DOWN},
        },
        notes="Tight min_cash SKIP/SCALE_DOWN; CCC same-bar open+close for E2.",
    )


def case_f() -> CaseBundle:
    """Book with a max-open-trades cap run as ``Simulator(book)``.

    Three sleeves all want to open on bar 0; ``max_open_trades=2`` vetoes the
    third.

    Returns:
        Case F bundle for Step 3 book routing acceptance.
    """
    flat = [100.0] * 6
    data = {
        "AAA": make_dataset(flat, "AAA"),
        "BBB": make_dataset(flat, "BBB"),
        "CCC": make_dataset(flat, "CCC"),
    }
    sleeves = [
        Sleeve("a", ScriptedStrategy, params={"opens": (0,), "closes": (4,)}, tickers=["AAA"]),
        Sleeve("b", ScriptedStrategy, params={"opens": (0,), "closes": (4,)}, tickers=["BBB"]),
        Sleeve("c", ScriptedStrategy, params={"opens": (0,), "closes": (4,)}, tickers=["CCC"]),
    ]
    book = SystematicMultiAsset(sleeves, data, max_open_trades=2, tplusn=0)
    return CaseBundle(
        name="F",
        source=book,
        sim_kwargs={
            "capital": _CAPITAL,
            "percent_of_capital": 0.25,
            "min_cash": None,
        },
        notes="SystematicMultiAsset max_open_trades=2; third open vetoed.",
    )


def case_g() -> CaseBundle:
    """Leveraged long that hits the wipeout floor after a sharp drop.

    Uses a one-sleeve book so F/G both exercise ``Simulator(book)``. Multiplier
    3× with a 70% price drop pushes equity below the default floor of 0.

    Returns:
        Case G bundle for Step 3 wipeout acceptance.
    """
    ## Day 0 open at 100 with 3× notional; day 1 mark at 30 → equity below 0.
    data = {"AAA": make_dataset([100.0, 30.0, 30.0], "AAA")}
    sleeves = [
        Sleeve(
            "lev",
            ScriptedStrategy,
            params={"opens": (0,), "closes": (), "multiplier": 3.0},
            tickers=["AAA"],
        ),
    ]
    book = SystematicMultiAsset(sleeves, data, tplusn=0)
    return CaseBundle(
        name="G",
        source=book,
        sim_kwargs={
            "capital": _CAPITAL,
            "percent_of_capital": 1.0,
            "min_cash": None,
            "wipeout_floor": 0.0,
        },
        notes="3× leveraged long; price drop triggers wipeout.",
    )


def all_cases() -> List[CaseBundle]:
    """Return harness cases A–C and E–G (D removed with enforce_*).

    Returns:
        Seven ``CaseBundle`` instances.
    """
    return [case_a(), case_b(), case_c(), case_e(), case_f(), case_g()]


def merge_sim_kwargs(bundle: CaseBundle, variant: Optional[str] = None) -> Dict[str, Any]:
    """Return ``sim_kwargs`` with an optional named variant overlay.

    Args:
        bundle: Case whose base kwargs to start from.
        variant: Key into ``bundle.variants``, or None for the base kwargs.

    Returns:
        A new dict safe to pass into ``Simulator`` / ``simulate``.

    Raises:
        KeyError: If ``variant`` is set but missing from ``bundle.variants``.
    """
    kwargs = dict(bundle.sim_kwargs)
    if variant is not None:
        kwargs.update(bundle.variants[variant])
    return kwargs
