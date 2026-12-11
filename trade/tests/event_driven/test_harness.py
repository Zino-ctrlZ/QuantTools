"""Step 0 harness: case builders and the Simulator cross-check helper.

Proves the seven scripted cases construct and run through Simulator, and that
``assert_close_results`` passes on identical runs and fails naming the first
divergent date when equity is hand-perturbed.
"""

from __future__ import annotations

from typing import Any, Dict, List, Union

import pytest

from trade.backtester_._strategy import StrategyBase
from trade.backtester_.simulator import SimulationResult, Simulator
from trade.backtester_.systematic import SystematicMultiAsset
from trade.tests.event_driven.cases import (
    CaseBundle,
    all_cases,
    case_a,
    case_e,
    case_f,
    case_g,
    merge_sim_kwargs,
)
from trade.tests.event_driven.cross_check import assert_close_results, perturb_equity


def _run_bundle(bundle: CaseBundle, *, variant: str | None = None) -> SimulationResult:
    """Run a case through Simulator (list) or book.simulate (book).

    Args:
        bundle: Case to run.
        variant: Optional named overlay from ``bundle.variants``.

    Returns:
        Simulator result for the case.
    """
    kwargs: Dict[str, Any] = merge_sim_kwargs(bundle, variant)
    source: Union[List[StrategyBase], SystematicMultiAsset] = bundle.source
    if isinstance(source, SystematicMultiAsset):
        return source.simulate(**kwargs)
    ## Fresh strategy instances: Simulator mutates position state during the run.
    return Simulator(list(source), **kwargs).run()


def test_assert_close_results_passes_on_identical_runs() -> None:
    """Cross-check helper accepts two copies of the same Simulator run."""
    first = _run_bundle(case_a())
    second = _run_bundle(case_a())
    assert_close_results(first, second)


def test_assert_close_results_names_first_divergent_date() -> None:
    """A hand-perturbed equity series fails and names the first divergent date."""
    clean = _run_bundle(case_a())
    dirty = perturb_equity(clean, delta=25.0)
    bad_date = dirty.equity.index[1]
    with pytest.raises(AssertionError, match=str(bad_date.date())) as caught:
        assert_close_results(clean, dirty)
    assert "equity diverge" in str(caught.value)


@pytest.mark.parametrize("bundle", all_cases(), ids=lambda b: b.name)
def test_case_builders_run_on_simulator(bundle: CaseBundle) -> None:
    """Each case A–G constructs and completes a Simulator (or book) run."""
    if bundle.variants:
        for name in bundle.variants:
            result = _run_bundle(bundle, variant=name)
            assert len(result.equity) > 0, f"case {bundle.name}/{name} produced empty equity"
        return
    result = _run_bundle(bundle)
    assert len(result.equity) > 0, f"case {bundle.name} produced empty equity"


def test_case_e_skip_and_scale_down_differ() -> None:
    """SKIP leaves fewer filled opens than SCALE_DOWN under a tight cash floor."""
    bundle = case_e()
    skipped = _run_bundle(bundle, variant="skip")
    scaled = _run_bundle(bundle, variant="scale_down")
    assert skipped.num_trades < scaled.num_trades


def test_case_f_caps_open_trades() -> None:
    """Case F vetoes at least one open under max_open_trades=2."""
    result = _run_bundle(case_f())
    assert not result.skipped.empty
    assert result.skipped["reason"].astype(str).str.contains("max_open_trades").any()


def test_case_g_hits_wipeout() -> None:
    """Case G closes for wipeout after the leveraged mark drops through the floor."""
    result = _run_bundle(case_g())
    assert not result.trades_df.empty
    reasons = result.trades_df.get("close_reason", result.trades_df.get("reason"))
    assert reasons is not None
    assert reasons.astype(str).str.contains("wipeout").any()
