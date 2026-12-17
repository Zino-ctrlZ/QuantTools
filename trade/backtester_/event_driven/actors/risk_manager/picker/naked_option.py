"""Naked (single-leg) option structures for the scoring picker.

Lifted from ``EventDriven.riskmanager.picker.naked_option``. Only the scoring
path is lifted: the per-expiration "pairer" that turns each contract into a
one-leg structure row, and the extractor that formats the top-scored row.
The legacy schema-driven finder / builder stay in EventDriven.

Core Functions:
    naked_option_by_exp: One structure row per contract in an expiration group.
    _extract_order_for_naked_option: Picked row → EVD-shaped order dict.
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


def _optional_column(row: pd.DataFrame, name: str, index: pd.Index) -> pd.Series:
    """Return ``row[name]`` on a clean index, or a NaN series when absent."""
    if name in row.columns:
        return row[name].reset_index(drop=True)
    return pd.Series(np.nan, index=index)


def naked_option_by_exp(
    row: pd.DataFrame,
    min_total_price: float = 0.5,
    max_total_price: float = 1.0,
    max_pct_width: float = np.inf,
    min_oi: float = 0,
    delta_lmt: Optional[float] = None,
    return_mask: bool = False,
    **kwargs: Any,
) -> pd.DataFrame:
    """Turn every contract in one expiration group into a one-leg structure row.

    Structure metrics are the contract's own quotes (``spread_*`` naming keeps
    the vertical-spread schema so scoring is shared). ``short_leg_opttick`` is
    NaN. Rows must pass the shared masks (mid band, OI floor, width cap,
    positive bid/ask, delta cap at 95% of ``delta_lmt``).

    Args:
        row: Chain rows for one expiration (``groupby('expiration')`` group).
        min_total_price: Inclusive mid floor.
        max_total_price: Inclusive mid cap.
        max_pct_width: Inclusive bid/ask width cap (fraction of mid).
        min_oi: Inclusive open-interest floor.
        delta_lmt: Optional absolute delta cap; None means no cap.
        return_mask: When True, keep mask columns in the output.
        **kwargs: Ignored (``spread_tick`` is passed by the shared groupby call).

    Returns:
        Structure rows that pass every mask.
    """
    tgt_details = ["opttick", "midpoint", "closebid", "closeask", "open_interest", "delta"]
    leg = row[tgt_details].reset_index(drop=True)
    index = leg.index

    spread_bid = leg["closebid"]
    spread_ask = leg["closeask"]
    spread_mid = leg["midpoint"]
    ## Zero mid → NaN ratio so the width mask drops it instead of dividing by zero.
    spread_pct_ratio = abs(spread_bid - spread_ask) / spread_mid.replace(0, np.nan)
    paired_opttick = pd.concat(
        (
            leg["opttick"],
            pd.Series(np.nan, index=index),
            spread_mid,
            spread_bid,
            spread_ask,
            spread_ask - spread_bid,
            spread_pct_ratio,
            abs(leg["open_interest"]),
            abs(_optional_column(row, "volume", index)),
            leg["delta"],
            _optional_column(row, "moneyness", index),
            _optional_column(row, "dte", index),
            _optional_column(row, "theta", index),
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
    ## 5% haircut on the cap so contracts sitting right at the limit are excluded.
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
        "naked_option_by_exp n_in=%s n_pass=%s mid=[%s, %s]",
        len(paired_opttick),
        int(mask_df["full_mask"].sum()),
        min_total_price,
        max_total_price,
    )
    return _finalize_paired_output(paired_opttick=paired_opttick, mask_df=mask_df, return_mask=return_mask)


def _extract_order_for_naked_option(picked_spread: pd.Series, structure_direction: str) -> Dict[str, Any]:
    """Format a picked naked row into an EVD-shaped order dict.

    The single contract goes on the long side for ``long`` and the short side
    for ``short``.

    Args:
        picked_spread: Top-scored structure row, or an empty Series on a miss.
        structure_direction: ``long`` or ``short``.

    Returns:
        Successful order dict, or ``{"result": UNSUCCESSFUL, "data": None}``.
    """
    if picked_spread.empty:
        return {"result": ResultsEnum.UNSUCCESSFUL.value, "data": None}
    opttick = picked_spread["long_leg_opttick"]
    is_long = structure_direction.upper() == "LONG"
    legs = {
        "long": [{"opttick": opttick}] if is_long else [],
        "short": [] if is_long else [{"opttick": opttick}],
    }
    leg_info = [("L" if is_long else "S", opttick)]
    return _picked_order_payload(picked_spread, leg_info, legs, structure_direction)
