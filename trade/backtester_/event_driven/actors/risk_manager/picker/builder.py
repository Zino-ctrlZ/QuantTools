"""Scored-chain order builder for the event-driven options picker.

Lifted from ``EventDriven.riskmanager.picker.builder``. Fetches the chain for
one ``ScoringRequest``, filters it, fills IV/greeks, pairs contracts into
naked or vertical structures, scores them, and formats the top row as an
EVD-shaped order dict. ``OrderPicker`` converts that dict to the cleaned
``Order`` at the boundary.

Comment density: orchestration

Core Functions:
    order_builder: Request + configs → validated order dict.
    build_scored_chain: Steps 1–5 of the pipeline, sorted by ``total_score``.
    build_paired_chain: Steps 1–4 only (inspection / ``display_chain``).
    validate_order: Shape checks plus DTE / moneyness metrics stamp.

Processing Flow:
    1. Load the vendor chain for (symbol, date) via ``_load_chain``.
    2. ``filter_contracts`` on right, moneyness, and DTE window.
    3. ``_add_greeks_and_iv_to_chain`` for NaN-IV rows.
    4. Sort ITM→OTM and pair per expiration (naked or vertical).
    5. ``_score_chain`` and sort by ``total_score`` descending.
    6. Extract the top row into an order dict and validate it.

Risk/Assumptions:
    - Chain loading uses event-driven ``option_source.chain.populate_cache_with_chain``
      (registry ``option_chain`` + ThetaData).
    - An empty chain after any step is a ``NO_CONTRACTS_FOUND`` miss, not an error.
"""

from __future__ import annotations

from typing import Any, Dict, Optional

import numpy as np
import pandas as pd

from trade.backtester_.event_driven.actors.risk_manager.picker.chain_scoring import _score_chain
from trade.backtester_.event_driven.config.scoring import ScoringConfigs
from trade.backtester_.event_driven.actors.risk_manager.picker.core import ScoringRequest, filter_contracts
from trade.backtester_.event_driven.actors.risk_manager.picker.iv_helper import _add_greeks_and_iv_to_chain
from trade.backtester_.event_driven.actors.risk_manager.picker.naked_option import (
    _extract_order_for_naked_option,
    naked_option_by_exp,
)
from trade.backtester_.event_driven.actors.risk_manager.picker.vertical_spread import (
    _extract_order_for_vertical_spread,
    vertical_spread_pairer_by_exp,
)
from trade.backtester_.event_driven.enums import ResultsEnum
from trade.helpers.Logging import setup_logger
from trade.helpers.helper import parse_option_tick, to_datetime

logger = setup_logger(__name__)

## Columns kept on the scored chain (debug view + extractor inputs).
_SCORED_COLUMNS = [
    "long_leg_opttick",
    "short_leg_opttick",
    "spread_moneyness",
    "moneyness_score",
    "dte_score",
    "spread_dte",
    "mid_score",
    "spread_mid",
    "spread_pct_ratio",
    "pct_spread_score",
    "oi_score",
    "spread_oi",
    "theta_burden_score",
    "spread_delta",
    "total_score",
]


def _load_chain(req: ScoringRequest) -> pd.DataFrame:
    """Load the vendor option chain for ``req.symbol`` on ``req.date``.

    Kept as a module-level seam so tests can monkeypatch the chain without
    touching ThetaData.

    Args:
        req: Resolved chain query.

    Returns:
        Chain frame with ``opttick``, ``right``, ``strike``, ``expiration``,
        ``dte``, quotes, ``open_interest``, and greek columns (IV may be NaN).
    """
    from trade.backtester_.event_driven.data.option_source.chain import (
        populate_cache_with_chain,
    )

    return populate_cache_with_chain(
        tick=req.symbol, date=req.date, chain_spot=req.chain_spot
    )


def validate_order(order: Dict[str, Any], date: pd.Timestamp, spot: Optional[float] = None) -> bool:
    """Check an order dict's shape and stamp DTE / moneyness metrics.

    On success orders, every leg must parse as an opttick. When ``data`` is
    present and carries a parsed ``TradeID``, ``metrics`` gains ``min_dte``,
    ``max_dte``, ``min_moneyness``, and ``max_moneyness`` (moneyness only when
    ``spot`` is known). Mutates ``order`` in place.

    Args:
        order: Order dict from an extractor.
        date: Session date used for DTE.
        spot: Underlying spot for moneyness; None skips moneyness.

    Returns:
        True when validation passes.

    Raises:
        ValueError: Unknown result, missing keys on a success, or a leg that
            does not parse as an opttick.
    """
    result = order.get("result")
    if result not in {e.value for e in ResultsEnum}:
        raise ValueError(f"Invalid result value: {result!r}")
    if result == ResultsEnum.SUCCESSFUL.value:
        data = order.get("data") or {}
        for key in ("trade_id", "close"):
            if key not in data:
                raise ValueError(f"Successful order data missing {key!r}")
        if "long" not in data and "short" not in data:
            raise ValueError("Successful order data must have 'long' or 'short' legs")
        for side in ("long", "short"):
            for leg in data.get(side, []):
                try:
                    parse_option_tick(leg)
                except Exception as exc:  # noqa: BLE001 — re-raised with leg context
                    raise ValueError(f"Invalid {side} leg opttick: {leg}. Error: {exc}") from exc

    data = order.get("data") or {}
    if not data:
        return True

    ## DTE / moneyness span across all legs (risk cogs read min/max).
    trade_id = data.get("trade_id")
    dtes = []
    moneyness = []
    if trade_id is not None and hasattr(trade_id, "meta"):
        date_dt = to_datetime(date)
        for legs in trade_id.meta.values():
            for leg in legs:
                dtes.append((to_datetime(leg["exp_date"]) - date_dt).days)
                if spot is not None:
                    is_put = leg["put_call"].lower() == "p"
                    moneyness.append(leg["strike"] / spot if is_put else spot / leg["strike"])
    metrics = order.setdefault("metrics", {})
    metrics["min_dte"] = min(dtes) if dtes else None
    metrics["max_dte"] = max(dtes) if dtes else None
    metrics["min_moneyness"] = min(moneyness) if moneyness else None
    metrics["max_moneyness"] = max(moneyness) if moneyness else None
    return True


def build_paired_chain(
    req: ScoringRequest,
    configs: ScoringConfigs,
    *,
    filter_chain: bool = True,
    return_mask: bool = False,
) -> pd.DataFrame:
    """Run steps 1–4: load, filter, fill greeks, pair by expiration.

    Args:
        req: Resolved chain query.
        configs: Filter bounds, strategy, and mid band (``mid_upper_limit``
            already set from the request budget).
        filter_chain: When False, relax the width and OI masks so every paired
            structure is returned (inspection only).
        return_mask: When True, keep per-rule mask columns on the output.

    Returns:
        Paired structure rows (``spread_*`` columns). Empty when no contracts
        survive the chain filter or pairing.
    """
    # --- step 1: chain ---
    chain = _load_chain(req)

    # --- step 2: right / moneyness / DTE filter ---
    filtered = filter_contracts(
        df=chain,
        option_type=req.option_type,
        spot=req.chain_spot,
        min_moneyness=configs.min_moneyness,
        max_moneyness=configs.max_moneyness,
        target_dte=configs.target_dte,
        dte_tol=configs.dte_tolerance,
        above_dte_tolerance=configs.above_dte_tolerance,
        below_dte_tolerance=configs.below_dte_tolerance,
    )
    if filtered.empty:
        return filtered

    # --- step 3: IV / greeks for NaN-IV rows ---
    filtered = _add_greeks_and_iv_to_chain(filtered=filtered, date=req.date, chain_spot=req.chain_spot)

    # --- step 4: pair per expiration ---
    ## Pairers assume ITM→OTM order: calls ascending strike, puts descending,
    ## so shift(-spread_tick) lands on the further-OTM short leg.
    is_call = req.option_type.lower() == "c"
    filtered = filtered.sort_values(by="strike", ascending=is_call).reset_index(drop=True)
    pairer = naked_option_by_exp if configs.strategy == "naked" else vertical_spread_pairer_by_exp
    ## min_oi=-25 keeps zero-OI rows (vendor OI is often missing); the OI
    ## score still penalizes them. Delta cap is off in the scoring path.
    paired = (
        filtered.groupby("expiration")
        .apply(
            pairer,
            spread_tick=configs.spread_ticks,
            min_total_price=configs.mid_lower_limit,
            max_total_price=configs.mid_upper_limit,
            max_pct_width=configs.pct_spread_max if filter_chain else np.inf,
            min_oi=-25 if filter_chain else -np.inf,
            delta_lmt=np.inf,
            return_mask=return_mask,
        )
        .reset_index(drop=True)
    )
    return paired


def build_scored_chain(req: ScoringRequest, configs: ScoringConfigs) -> pd.DataFrame:
    """Run steps 1–5 and return structures sorted by ``total_score`` (best first).

    Args:
        req: Resolved chain query.
        configs: Filter bounds, strategy, and score targets.

    Returns:
        Scored structures limited to ``_SCORED_COLUMNS``; empty when nothing
        survives filtering or pairing.
    """
    paired = build_paired_chain(req, configs)
    if paired.empty:
        logger.warning(
            "build_scored_chain empty symbol=%s date=%s right=%s strategy=%s "
            "moneyness=[%s, %s] target_dte=%s dte_tol=%s above=%s below=%s "
            "pct_spread_max=%s mid=[%s, %s]",
            req.symbol,
            req.date,
            req.option_type,
            configs.strategy,
            configs.min_moneyness,
            configs.max_moneyness,
            configs.target_dte,
            configs.dte_tolerance,
            configs.above_dte_tolerance,
            configs.below_dte_tolerance,
            configs.pct_spread_max,
            configs.mid_lower_limit,
            configs.mid_upper_limit,
        )
        return pd.DataFrame(columns=_SCORED_COLUMNS)

    # --- step 5: score and rank ---
    scored = _score_chain(paired, configs=configs)
    return scored[_SCORED_COLUMNS].sort_values("total_score", ascending=False)


def _extract_order_with_scoring_config(chain_row: pd.Series, configs: ScoringConfigs) -> Dict[str, Any]:
    """Format one scored row with the extractor that matches ``configs.strategy``.

    Args:
        chain_row: Top-scored structure row, or an empty Series on a miss.
        configs: Supplies ``strategy`` and ``structure_direction``.

    Returns:
        EVD-shaped order dict (success payload or ``UNSUCCESSFUL``).
    """
    if configs.strategy == "naked":
        return _extract_order_for_naked_option(chain_row, structure_direction=configs.structure_direction)
    return _extract_order_for_vertical_spread(chain_row, structure_direction=configs.structure_direction)


def order_builder(req: ScoringRequest, configs: ScoringConfigs) -> Dict[str, Any]:
    """Build and validate an order dict for one request using the scored chain.

    Args:
        req: Resolved chain query.
        configs: Per-request scoring config (caller owns the copy).

    Returns:
        Validated order dict. ``result`` is ``SUCCESSFUL`` with ``data`` /
        ``metrics`` / ``scores``, or ``NO_CONTRACTS_FOUND`` with ``data=None``.
    """
    logger.info(
        "order_builder start symbol=%s date=%s right=%s strategy=%s mid_upper_limit=%s",
        req.symbol,
        req.date,
        req.option_type,
        configs.strategy,
        configs.mid_upper_limit,
    )
    scored = build_scored_chain(req=req, configs=configs)
    if scored.empty:
        order = _extract_order_with_scoring_config(chain_row=pd.Series(dtype=object), configs=configs)
        order["result"] = ResultsEnum.NO_CONTRACTS_FOUND.value
    else:
        order = _extract_order_with_scoring_config(chain_row=scored.iloc[0], configs=configs)
    validate_order(order, date=req.date, spot=req.chain_spot)
    logger.info(
        "order_builder done symbol=%s n_scored=%s result=%s",
        req.symbol,
        len(scored),
        order["result"],
    )
    return order
