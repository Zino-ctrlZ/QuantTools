"""Vertical spread structures for the scoring picker.

Lifted from ``EventDriven.riskmanager.picker.vertical_spread``. Only the
scoring path is lifted: the per-expiration pairer that builds every
``spread_tick``-wide vertical, and the extractor that formats the top-scored
row. The legacy schema-driven finder / builder stay in EventDriven.

Core Functions:
    vertical_spread_pairer_by_exp: All verticals in one expiration group.
    _extract_order_for_vertical_spread: Picked row → EVD-shaped order dict.
"""

from __future__ import annotations

from typing import Any, Dict, Optional

import numpy as np
import pandas as pd

from trade.backtester_.event_driven.actors.risk_manager.picker.core import (
    _build_common_pair_masks,
    _delta_lmt,
    _finalize_paired_output,
    _picked_order_payload,
)
from trade.backtester_.event_driven.enums import ResultsEnum
from trade.helpers.Logging import setup_logger

logger = setup_logger(__name__, stream_log_level="WARNING")


def vertical_spread_pairer_by_exp(
    row: pd.DataFrame,
    spread_tick: int = 1,
    min_total_price: float = 0.5,
    max_total_price: float = 1.0,
    max_pct_width: float = np.inf,
    min_oi: float = 0,
    delta_lmt: Optional[float] = None,
    return_mask: bool = False,
) -> pd.DataFrame:
    """Pair each contract with the one ``spread_tick`` strikes further OTM.

    Input rows must already be sorted ITM→OTM (calls ascending strike, puts
    descending), so ``shift(-spread_tick)`` gives the short leg. The last
    ``spread_tick`` rows have no partner and are dropped. Structure quotes are
    long minus short (bid = long bid − short ask, ask = long ask − short bid).
    Moneyness and DTE come from the long leg.

    Args:
        row: Chain rows for one expiration, sorted ITM→OTM.
        spread_tick: Strike steps between legs.
        min_total_price: Inclusive structure mid floor.
        max_total_price: Inclusive structure mid cap.
        max_pct_width: Inclusive bid/ask width cap (fraction of mid).
        min_oi: Inclusive combined open-interest floor.
        delta_lmt: Optional absolute structure delta cap; None means no cap.
        return_mask: When True, keep mask columns in the output.

    Returns:
        Vertical structure rows that pass every mask.
    """
    tgt_details = ["opttick", "midpoint", "closebid", "closeask", "open_interest", "delta", "moneyness", "dte", "theta"]
    long_leg = row[tgt_details].reset_index(drop=True)
    short_leg = row[tgt_details].shift(-spread_tick).reset_index(drop=True)

    valid_length = len(row) - spread_tick
    long_leg = long_leg.iloc[:valid_length]
    short_leg = short_leg.iloc[:valid_length]

    spread_bid = long_leg["closebid"] - short_leg["closeask"]
    spread_ask = long_leg["closeask"] - short_leg["closebid"]
    spread_mid = long_leg["midpoint"] - short_leg["midpoint"]
    ## Missing delta → inf so the delta mask fails the structure.
    spread_delta = (long_leg["delta"] - short_leg["delta"]).fillna(np.inf)
    spread_pct_ratio = abs(spread_bid - spread_ask) / spread_mid.replace(0, np.nan)
    spread_oi = abs(long_leg["open_interest"] + short_leg["open_interest"])
    spread_theta = long_leg["theta"] - short_leg["theta"]
    ## ``volume`` is never in ``tgt_details``, so this is always NaN (kept for EVD parity).
    if "volume" in long_leg.columns and "volume" in short_leg.columns:
        spread_volume = abs(long_leg["volume"] + short_leg["volume"])
    else:
        spread_volume = pd.Series([np.nan] * len(spread_mid))

    paired_opttick = pd.concat(
        (
            long_leg["opttick"],
            short_leg["opttick"],
            spread_mid,
            spread_bid,
            spread_ask,
            spread_ask - spread_bid,
            spread_pct_ratio,
            spread_oi,
            spread_volume,
            spread_delta,
            long_leg["moneyness"],
            long_leg["dte"],
            spread_theta,
        ),
        axis=1,
    )
    paired_opttick.columns = [
        "long_leg_opttick",
        "short_leg_opttick",
        "spread_mid",
        "spread_bid",
        "spread_ask",
        "bid_ask_spread",
        "spread_pct_ratio",
        "spread_oi",
        "spread_volume",
        "spread_delta",
        "spread_moneyness",
        "spread_dte",
        "spread_theta",
    ]
    ## 5% haircut on the cap so structures sitting right at the limit are excluded.
    shrunk_delta_lmt = round(_delta_lmt(delta_lmt) * 0.95, 2)
    mask_df = _build_common_pair_masks(
        spread_mid=paired_opttick["spread_mid"],
        spread_bid=paired_opttick["spread_bid"],
        spread_ask=paired_opttick["spread_ask"],
        spread_pct_ratio=paired_opttick["spread_pct_ratio"],
        spread_oi=paired_opttick["spread_oi"],
        spread_delta=paired_opttick["spread_delta"],
        min_total_price=min_total_price,
        max_total_price=max_total_price,
        max_pct_width=max_pct_width,
        min_oi=min_oi,
        delta_lmt=shrunk_delta_lmt,
    )
    logger.debug(
        "vertical_spread_pairer_by_exp n_in=%s n_pass=%s mid=[%s, %s]",
        len(paired_opttick),
        int(mask_df["full_mask"].sum()),
        min_total_price,
        max_total_price,
    )
    return _finalize_paired_output(paired_opttick=paired_opttick, mask_df=mask_df, return_mask=return_mask)


def _extract_order_for_vertical_spread(picked_spread: pd.Series, structure_direction: str) -> Dict[str, Any]:
    """Format a picked vertical row into an EVD-shaped order dict.

    Legs keep their long/short roles regardless of ``structure_direction``;
    direction only sets the placeholder quantity sign (EVD behaviour).

    Args:
        picked_spread: Top-scored structure row, or an empty Series on a miss.
        structure_direction: ``long`` or ``short``.

    Returns:
        Successful order dict, or ``{"result": UNSUCCESSFUL, "data": None}``.
    """
    if picked_spread.empty:
        return {"result": ResultsEnum.UNSUCCESSFUL.value, "data": None}
    long_tick = picked_spread["long_leg_opttick"]
    short_tick = picked_spread["short_leg_opttick"]
    legs = {"long": [{"opttick": long_tick}], "short": [{"opttick": short_tick}]}
    leg_info = [("L", long_tick), ("S", short_tick)]
    return _picked_order_payload(picked_spread, leg_info, legs, structure_direction)
