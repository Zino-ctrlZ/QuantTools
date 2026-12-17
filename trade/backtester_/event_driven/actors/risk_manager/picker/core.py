"""Shared building blocks for the event-driven options scoring picker.

Lifted from ``EventDriven.riskmanager.picker`` (package ``__init__`` and
``utils``). Holds the per-request chain query, the chain filter, trade-id and
order-payload formatting, and the mask helpers both pairers share. Internals
still pass EVD-shaped order dicts; ``order_picker.from_picker_dict`` converts
them to the cleaned ``Order`` at the boundary.

Comment density: domain policy

Core Dataclasses:
    ScoringRequest: Resolved symbol / date / right / chain spot for one pick.
    OrderSchema: Legacy schema-driven search parameters (validation only).

Core Functions:
    filter_contracts: Right, moneyness, and DTE-window chain filter.
    create_trade_id: Package id string from long/short leg dicts.
    _order_formatting: Order ``data`` payload from a trade id and legs.
    order_failed: True when an order dict is not ``SUCCESSFUL``.

Risk/Assumptions:
    - ``OrderSchema`` is lifted for API parity only; the scoring path reads
      ``ScoringConfigs`` and never consults a schema. The schema-driven
      finders that consumed it are not lifted (EVD marks them deprecated).
    - Masks treat NaN as failing (pandas comparisons return False on NaN).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

from trade.backtester_.event_driven.enums import ResultsEnum
from trade.backtester_.event_driven.ids import TradeID
from trade.helpers.Logging import setup_logger

logger = setup_logger(__name__, stream_log_level="WARNING")


@dataclass(frozen=True, slots=True)
class ScoringRequest:
    """Chain query the scoring builder needs, with defaults already resolved.

    Built once from the event-driven ``OrderRequest`` so the builder never sees
    a missing right or chain spot. Stands in for the EVD ``OrderRequest`` the
    lifted builder used to take.

    Attributes:
        date: Session date for the chain.
        symbol: Underlier ticker.
        option_type: ``c`` or ``p``.
        chain_spot: Spot used for moneyness (split-aware chain spot when set).
        signal_id: Signal id stamped onto the picked order, when known.
    """

    date: pd.Timestamp
    symbol: str
    option_type: str
    chain_spot: Optional[float]
    signal_id: Optional[str]


## Required keys for the legacy schema; vertical additionally needs ``spread_ticks``.
_SCHEMA_REQUIRED = (
    "strategy",
    "option_type",
    "target_dte",
    "dte_tolerance",
    "structure_direction",
    "max_total_price",
    "min_total_price",
    "tick",
)
## Defaults EVD filled in when a schema omitted them.
_SCHEMA_DEFAULTS: Dict[str, Any] = {
    "min_moneyness": 0.9,
    "max_moneyness": 1.1,
    "max_attempts": 3,
    "increment": 0.05,
    "max_pct_width": 0.20,
    "min_oi": 100,
}


@dataclass
class OrderSchema:
    """Legacy schema-driven order search parameters (lifted for parity).

    Validates required keys on init and fills EVD's optional defaults. Behaves
    like a mapping for reads; ``__setitem__`` only updates existing keys so a
    typo cannot silently add a new field.

    Attributes:
        data: Schema fields (``strategy``, ``option_type``, DTE window,
            ``structure_direction``, price band, ``tick``, …).
    """

    data: Dict[str, Any]

    def __post_init__(self) -> None:
        """Check required keys and fill optional defaults.

        Raises:
            ValueError: A required key is missing, or a vertical schema lacks
                ``spread_ticks``.
        """
        for key in _SCHEMA_REQUIRED:
            if key not in self.data:
                raise ValueError(f"Missing required field: {key}")
        if self.data["strategy"] == "vertical" and "spread_ticks" not in self.data:
            raise ValueError("Vertical strategies require 'spread_ticks'")
        for key, default in _SCHEMA_DEFAULTS.items():
            self.data.setdefault(key, default)

    def __getitem__(self, key: str) -> Any:
        """Return ``data[key]``."""
        return self.data[key]

    def __contains__(self, key: object) -> bool:
        """True when ``key`` is a schema field."""
        return key in self.data

    def __setitem__(self, key: str, value: Any) -> None:
        """Update an existing field.

        Raises:
            KeyError: ``key`` is not already a schema field.
        """
        if key not in self.data:
            raise KeyError(f"Key '{key}' not found in OrderSchema.")
        self.data[key] = value

    def get(self, key: str, default: Any = None) -> Any:
        """Return ``data.get(key, default)``."""
        return self.data.get(key, default)


def order_failed(order: Dict[str, Any]) -> bool:
    """Return True when an order dict's ``result`` is not ``SUCCESSFUL``.

    Args:
        order: EVD-shaped order dict from the builder.

    Returns:
        True on any miss result.
    """
    return order.get("result") != ResultsEnum.SUCCESSFUL.value


def filter_contracts(
    df: pd.DataFrame,
    spot: Optional[float],
    option_type: str,
    min_moneyness: float = 0.5,
    max_moneyness: float = 1.5,
    dte_tol: Optional[int] = 5,
    target_dte: int = 30,
    above_dte_tolerance: Optional[int] = None,
    below_dte_tolerance: Optional[int] = None,
) -> pd.DataFrame:
    """Filter an option chain by right, moneyness, and DTE window.

    DTE bounds are ``[target_dte - below, target_dte + above]``. When either
    asymmetric bound is set, both are required and they replace ``dte_tol``.
    Moneyness is ``spot / strike`` for calls and ``strike / spot`` for puts, so
    values below 1 are out of the money for both rights.

    Args:
        df: Option chain with at least ``right``, ``strike``, and ``dte``.
        spot: Underlying spot used for moneyness.
        option_type: ``c`` or ``p`` (case-insensitive).
        min_moneyness: Inclusive lower moneyness bound.
        max_moneyness: Inclusive upper moneyness bound.
        dte_tol: Symmetric DTE tolerance used when asymmetric bounds are unset.
        target_dte: Centre of the DTE filter window.
        above_dte_tolerance: Days allowed above ``target_dte``.
        below_dte_tolerance: Days allowed below ``target_dte``.

    Returns:
        Filtered chain (with a ``moneyness`` column) on a clean integer index.
        May be empty.

    Raises:
        ValueError: No contracts for the requested right, or DTE tolerance
            inputs are incomplete.

    Examples:
        target_dte=90, below_dte_tolerance=45, above_dte_tolerance=120 keeps
        contracts with DTE in ``[45, 210]``.
    """
    ## Asymmetric window wins when either side is set; half a window is a config bug.
    if above_dte_tolerance is not None or below_dte_tolerance is not None:
        if above_dte_tolerance is None or below_dte_tolerance is None:
            raise ValueError("Both above_dte_tolerance and below_dte_tolerance must be provided together.")
    elif dte_tol is not None:
        above_dte_tolerance = dte_tol
        below_dte_tolerance = dte_tol
    else:
        raise ValueError("Either dte_tol or both above_dte_tolerance and below_dte_tolerance must be provided.")

    df = df.copy()
    df = df[df["right"].str.lower() == option_type.lower()]
    if df.empty:
        raise ValueError(f"No contracts found for {option_type} in the provided chain.")

    if option_type.lower() == "c":
        df["moneyness"] = spot / df["strike"]
    else:
        df["moneyness"] = df["strike"] / spot

    dte_lo = target_dte - below_dte_tolerance
    dte_hi = target_dte + above_dte_tolerance
    mask = df["dte"].between(dte_lo, dte_hi) & df["moneyness"].between(min_moneyness, max_moneyness)
    filtered = df[mask].copy()
    logger.info(
        "filter_contracts right=%s moneyness=[%.2f, %.2f] dte=[%s, %s] n_in=%s n_out=%s",
        option_type,
        min_moneyness,
        max_moneyness,
        dte_lo,
        dte_hi,
        len(df),
        len(filtered),
    )
    if filtered.empty:
        ## EVD logged CRITICAL here; an empty window is a normal miss for one
        ## signal, so WARNING keeps the critical sink for real outages.
        logger.warning(
            "filter_contracts empty right=%s dte=[%s, %s] moneyness=[%.2f, %.2f]",
            option_type,
            dte_lo,
            dte_hi,
            min_moneyness,
            max_moneyness,
        )
    return filtered.reset_index(drop=True)


def create_trade_id(legs: Dict[str, Any]) -> str:
    """Build a package id string from long/short leg dicts.

    Legs on each side are sorted by ``opttick`` so the same structure always
    yields the same id. Output shape: ``&L:{opttick}...&S:{opttick}...``.

    Args:
        legs: ``{"long": ..., "short": ...}`` where each side is a dict, a list
            of dicts, a ``pd.Series``, or None. Each leg needs ``opttick``.

    Returns:
        Trade id string (not yet wrapped in ``TradeID``).

    Raises:
        TypeError: A side is not one of the accepted shapes.
    """

    def _iter_side(side: Any) -> List[Dict[str, Any]]:
        """Normalise one side to a list of leg dicts."""
        if side is None:
            return []
        if isinstance(side, dict):
            return [side]
        if isinstance(side, (list, tuple)):
            return list(side)
        if isinstance(side, pd.Series):
            return [side.to_dict()]
        raise TypeError(f"legs['long'/'short'] must be dict or list[dict]. Received {type(side)}")

    long_legs = sorted(_iter_side(legs.get("long")), key=lambda x: x["opttick"])
    short_legs = sorted(_iter_side(legs.get("short")), key=lambda x: x["opttick"])
    parts = [f"&L:{leg['opttick']}" for leg in long_legs]
    parts += [f"&S:{leg['opttick']}" for leg in short_legs]
    return "".join(parts)


def _order_formatting(
    trade_id: Union[str, TradeID],
    legs: Iterable[Sequence[str]],
    close: float,
    dir: str,
) -> Dict[str, Any]:
    """Format the order ``data`` payload from a trade id and its legs.

    Args:
        trade_id: Package id string or ``TradeID``.
        legs: ``(side, opttick)`` pairs, side ``L`` or ``S``
            (``TradeID.legs`` already has this shape).
        close: Picker-stamped structure premium (per share).
        dir: ``long`` or ``short``; sets placeholder quantity to +1 / -1.

    Returns:
        Dict with ``trade_id`` (``TradeID``), ``close``, ``long`` / ``short``
        opttick lists (only sides that have legs), and ``quantity``.

    Raises:
        ValueError: ``dir`` is not long/short, or a leg side is not L/S.
    """
    if dir not in ("long", "short"):
        raise ValueError(f"Direction must be 'long' or 'short', got {dir!r}")
    order: Dict[str, Any] = {"trade_id": TradeID(str(trade_id)), "close": close}
    for side, opttick in legs:
        if side.upper() == "L":
            order.setdefault("long", []).append(opttick)
        elif side.upper() == "S":
            order.setdefault("short", []).append(opttick)
        else:
            raise ValueError(f"Invalid leg direction: {side}. Must be 'L' or 'S'.")
    order["quantity"] = 1 if dir == "long" else -1
    return order


# --- pairer mask helpers (lifted from EVD picker/utils.py) ---


def _verify_delta_in_chain(chain: pd.DataFrame) -> pd.DataFrame:
    """Ensure a ``delta`` column exists, filling ``inf`` when it is missing.

    ``inf`` (not NaN) so the delta mask treats missing delta as infinitely far
    from any finite limit and excludes the contract.

    Args:
        chain: Option chain frame (mutated in place when the column is added).

    Returns:
        The same frame with a ``delta`` column.
    """
    if "delta" not in chain.columns:
        logger.warning("Delta column not found in option chain. Adding 'delta' column with inf values.")
        chain["delta"] = np.inf
    return chain


def _delta_lmt(f: Optional[Union[float, int, str]]) -> float:
    """Convert an optional delta limit into an absolute float limit.

    Args:
        f: Delta limit as float/int/numeric string, or None / NaN for no limit.

    Returns:
        ``np.inf`` when no limit is set; otherwise the limit as ``np.float64``.

    Raises:
        ValueError: Non-numeric string or unsupported type.
    """
    if f is None:
        return np.inf
    if isinstance(f, str):
        try:
            f = float(f)
        except ValueError as e:
            raise ValueError(f"Invalid delta limit percentage string: {f}. Error: {e}") from e
    if not isinstance(f, (float, int)):
        raise ValueError(f"Delta limit percentage must be a float or int. Received type {type(f)} with value: {f}")
    if np.isnan(f):
        return np.inf
    return np.float64(f)


def _build_common_pair_masks(
    spread_mid: pd.Series,
    spread_bid: pd.Series,
    spread_ask: pd.Series,
    spread_pct_ratio: pd.Series,
    spread_oi: pd.Series,
    spread_delta: pd.Series,
    min_total_price: float,
    max_total_price: float,
    max_pct_width: float,
    min_oi: float,
    delta_lmt: float,
) -> pd.DataFrame:
    """Build the per-rule mask columns pairers use to drop bad structures.

    Args:
        spread_mid: Structure mid per row.
        spread_bid: Structure bid per row.
        spread_ask: Structure ask per row.
        spread_pct_ratio: Bid/ask width over mid per row.
        spread_oi: Structure open interest per row.
        spread_delta: Structure delta per row.
        min_total_price: Inclusive mid floor.
        max_total_price: Inclusive mid cap.
        max_pct_width: Inclusive width cap.
        min_oi: Inclusive open-interest floor.
        delta_lmt: Absolute delta cap.

    Returns:
        Frame of boolean masks plus ``full_mask`` (all rules pass).
    """
    mask_df = pd.DataFrame(
        {
            "mid_mask": spread_mid.between(min_total_price, max_total_price),
            "spread_oi_mask": spread_oi >= min_oi,
            "pct_width_mask": spread_pct_ratio <= max_pct_width,
            "spread_bid_mask": spread_bid > 0,
            "spread_ask_mask": spread_ask > 0,
            "delta_mask": spread_delta.abs() <= abs(delta_lmt),
        }
    )
    mask_df["full_mask"] = mask_df.all(axis=1)
    return mask_df


def _finalize_paired_output(
    paired_opttick: pd.DataFrame,
    mask_df: pd.DataFrame,
    return_mask: bool = False,
) -> pd.DataFrame:
    """Keep rows that pass ``full_mask``; optionally keep the mask columns.

    Args:
        paired_opttick: Paired structure frame.
        mask_df: Output of ``_build_common_pair_masks`` (same row order).
        return_mask: When True, include mask columns in the output.

    Returns:
        Filtered structures on a clean integer index.
    """
    paired_with_masks = pd.concat(
        (paired_opttick.reset_index(drop=True), mask_df.reset_index(drop=True)),
        axis=1,
    )
    filtered_output = paired_with_masks[paired_with_masks["full_mask"]].reset_index(drop=True)
    if return_mask:
        return filtered_output
    return filtered_output[paired_opttick.columns.tolist()]


def _picked_order_payload(
    picked: pd.Series,
    leg_info: List[Tuple[str, str]],
    legs: Dict[str, List[Dict[str, Any]]],
    structure_direction: str,
) -> Dict[str, Any]:
    """Assemble the successful EVD-shaped order dict for one picked structure.

    Shared tail of the naked and vertical extractors (identical in EVD).

    Args:
        picked: Top-scored structure row.
        leg_info: ``(side, opttick)`` pairs for ``_order_formatting``.
        legs: ``{"long": [...], "short": [...]}`` leg dicts for the trade id.
        structure_direction: ``long`` or ``short``.

    Returns:
        Order dict with ``result``, ``data``, ``metrics``, and ``scores``.
    """
    trade_id = create_trade_id(legs=legs)
    data = _order_formatting(
        trade_id=trade_id,
        legs=leg_info,
        close=picked["spread_mid"],
        dir=structure_direction,
    )
    return {
        "result": ResultsEnum.SUCCESSFUL.value,
        "data": data,
        "metrics": {
            "spread_pct_ratio": picked["spread_pct_ratio"],
            "spread_oi": picked["spread_oi"],
            "delta": picked["spread_delta"],
        },
        "scores": {
            "moneyness_score": picked.get("moneyness_score", np.nan),
            "dte_score": picked.get("dte_score", np.nan),
            "mid_score": picked.get("mid_score", np.nan),
            "pct_spread_score": picked.get("pct_spread_score", np.nan),
            "oi_score": picked.get("oi_score", np.nan),
            "theta_burden_score": picked.get("theta_burden_score", np.nan),
        },
    }
