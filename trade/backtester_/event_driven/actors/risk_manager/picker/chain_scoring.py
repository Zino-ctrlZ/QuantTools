"""Per-factor scores for paired option structures.

Lifted from ``EventDriven.riskmanager.picker.chain_scoring`` with the same
maths. Each factor scores 0–10 (up to ``10 * (1 + tilt_strength)`` with a
tilt bonus); ``_score_chain`` sums six factors into ``total_score`` and the
builder picks the highest row.

Core Functions:
    moneyness_score: Gaussian around a (log) moneyness target with side tilt.
    dte_score: Gaussian around a DTE target with short/long tilt.
    mid_band_score: Full score inside a mid band, decays outside it.
    pct_spread_score: Full score under a bid/ask width cap, decays above it.
    oi_score: Log-scaled open-interest score capped at 10.
    theta_burden_score_from_mid: Full score under a |theta|/mid cap.
    _score_chain: Apply all factors to a paired chain using ``ScoringConfigs``.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd

from trade.backtester_.event_driven.config.scoring import ScoringConfigs
from trade.helpers.Logging import setup_logger

logger = setup_logger(__name__, stream_log_level="WARNING")


def directional_moneyness(strike: float, forward: float, option_type: str) -> float:
    """Return moneyness where values below 1 are out of the money for both rights.

    Args:
        strike: Option strike.
        forward: Forward (or spot) price.
        option_type: ``call`` or ``put``.

    Returns:
        ``strike / forward`` for puts, ``forward / strike`` for calls.

    Raises:
        ValueError: ``option_type`` is not call/put.
    """
    option_type = option_type.lower()
    if option_type == "put":
        return strike / forward
    if option_type == "call":
        return forward / strike
    raise ValueError("option_type must be 'call' or 'put'")


def moneyness_score(
    m: float,
    target_m: float = 0.8,
    sigma: float = 0.1,
    tilt: str = "otm",
    tilt_strength: float = 0.1,
) -> float:
    """Score moneyness with a Gaussian around ``target_m`` plus a side tilt.

    The builder passes log moneyness for both ``m`` and ``target_m``. The tilt
    compares raw ``m`` to 1.0, so with log inputs "otm" means ``m < 1``.

    Args:
        m: Moneyness (log moneyness from the builder).
        target_m: Target in the same units as ``m``.
        sigma: Gaussian width.
        tilt: ``flat``, ``otm``, ``itm``, or ``atm``.
        tilt_strength: Multiplier bump / haircut for the tilted side.

    Returns:
        Score, about 10 at the target before tilt.

    Raises:
        ValueError: Unknown ``tilt``.
    """
    base = np.exp(-((m - target_m) ** 2) / (2 * sigma**2))
    if tilt == "flat":
        mult = 1.0
    elif tilt == "otm":
        mult = 1.0 + tilt_strength if m < 1.0 else 1.0 - tilt_strength
    elif tilt == "itm":
        mult = 1.0 + tilt_strength if m > 1.0 else 1.0 - tilt_strength
    elif tilt == "atm":
        mult = 1.0 + tilt_strength * np.exp(-((m - 1.0) ** 2) / (2 * sigma**2))
    else:
        raise ValueError("tilt must be one of: flat, otm, itm, atm")
    return 10.0 * base * mult


def dte_score(
    dte: float,
    target_dte: float = 60,
    sigma: float = 10,
    tilt: str = "flat",
    tilt_strength: float = 0.1,
) -> float:
    """Score DTE with a Gaussian around ``target_dte`` plus a short/long tilt.

    Args:
        dte: Contract DTE in calendar days.
        target_dte: Desired DTE.
        sigma: Width in days.
        tilt: ``flat``, ``short``, or ``long``. Hitting ``target_dte`` exactly
            counts as the preferred side for ``short`` and ``long``.
        tilt_strength: Multiplier bump / haircut for the tilted side.

    Returns:
        Score, about 10 at the target before tilt.

    Raises:
        ValueError: Unknown ``tilt``.
    """
    base = np.exp(-((dte - target_dte) ** 2) / (2 * sigma**2))
    if tilt == "flat":
        mult = 1.0
    elif tilt == "short":
        mult = 1.0 + tilt_strength if dte <= target_dte else 1.0 - tilt_strength
    elif tilt == "long":
        mult = 1.0 + tilt_strength if dte >= target_dte else 1.0 - tilt_strength
    else:
        raise ValueError("tilt must be one of: 'flat', 'short', 'long'")
    return 10.0 * base * mult


def mid_band_score(mid: float, min_mid: float = 1.0, max_mid: float = 5.0, sigma: float = 1.0) -> float:
    """Score a structure mid: 10 inside ``[min_mid, max_mid]``, Gaussian decay outside.

    Args:
        mid: Structure mid (per share).
        min_mid: Band floor.
        max_mid: Band cap.
        sigma: Decay width outside the band.

    Returns:
        Score in ``[0, 10]``; 0 for non-positive mids.
    """
    if mid <= 0:
        return 0.0
    if min_mid <= mid <= max_mid:
        return 10.0
    diff = min_mid - mid if mid < min_mid else mid - max_mid
    return 10.0 * np.exp(-(diff**2) / (2 * sigma**2))


def pct_spread_score(bid: float, ask: float, max_pct_spread: float = 0.20, sigma: float = 0.10) -> float:
    """Score bid/ask width as a fraction of mid.

    Args:
        bid: Structure bid.
        ask: Structure ask.
        max_pct_spread: Width that still earns a full score.
        sigma: Decay width above the cap.

    Returns:
        Score in ``[0, 10]``; 0 for crossed or non-positive quotes.
    """
    if bid <= 0 or ask <= 0 or ask < bid:
        return 0.0
    mid = 0.5 * (bid + ask)
    if mid <= 0:
        return 0.0
    pct_spread = (ask - bid) / mid
    if pct_spread <= max_pct_spread:
        return 10.0
    excess = pct_spread - max_pct_spread
    return 10.0 * np.exp(-(excess**2) / (2 * sigma**2))


def oi_score(oi: Optional[float], target_oi: float = 500) -> float:
    """Soft open-interest score: log-scaled, reaches 10 at ``target_oi``.

    Log scaling keeps very deep books from dominating the total.

    Args:
        oi: Structure open interest.
        target_oi: Open interest that earns the full score.

    Returns:
        Score in ``[0, 10]``; 0 for missing or non-positive OI.
    """
    if oi is None or oi <= 0:
        return 0.0
    return 10.0 * min(np.log1p(oi) / np.log1p(target_oi), 1.0)


def theta_burden_score_from_mid(
    theta: float,
    mid: Optional[float],
    max_theta_burden: float = 0.03,
    sigma: float = 0.02,
) -> float:
    """Score daily theta decay relative to premium (|theta| / mid).

    Args:
        theta: Structure theta.
        mid: Structure mid.
        max_theta_burden: Burden that still earns a full score.
        sigma: Decay width above the cap.

    Returns:
        Score in ``[0, 10]``; 0 when mid is missing/non-positive or inputs are NaN.
    """
    if mid is None or mid <= 0:
        return 0.0
    if np.isnan(theta) or np.isnan(mid):
        return 0.0
    burden = abs(theta) / mid
    if burden <= max_theta_burden:
        return 10.0
    excess = burden - max_theta_burden
    return 10.0 * np.exp(-(excess**2) / (2 * sigma**2))


def _score_chain(structure_chain: pd.DataFrame, configs: ScoringConfigs) -> pd.DataFrame:
    """Add the six factor scores and ``total_score`` to a paired chain.

    Mutates and returns ``structure_chain``. Moneyness is scored in log space
    (``log(spread_moneyness)`` vs ``log(m_target)``); rows with missing or
    non-positive moneyness, or missing DTE, get NaN for that factor, which
    makes their ``total_score`` NaN (sorted last by the builder).

    Args:
        structure_chain: Output of a pairer (``spread_*`` columns).
        configs: Score targets and widths.

    Returns:
        The same frame with score columns added.
    """
    structure_chain["moneyness_score"] = structure_chain["spread_moneyness"].apply(
        lambda x: (
            moneyness_score(
                m=np.log(x),
                target_m=np.log(configs.m_target),
                sigma=configs.m_sigma,
                tilt=configs.m_tilt,
                tilt_strength=configs.tilt_strength,
            )
            if pd.notna(x) and x > 0
            else np.nan
        )
    )
    structure_chain["dte_score"] = structure_chain["spread_dte"].apply(
        lambda x: (
            dte_score(
                dte=x,
                target_dte=configs.target_dte,
                sigma=configs.dte_sigma,
                tilt=configs.dte_tilt,
                tilt_strength=configs.tilt_strength,
            )
            if pd.notna(x)
            else np.nan
        )
    )
    structure_chain["mid_score"] = structure_chain["spread_mid"].apply(
        lambda x: mid_band_score(mid=x, min_mid=configs.mid_min, max_mid=configs.mid_max, sigma=configs.mid_sigma)
    )
    structure_chain["pct_spread_score"] = structure_chain.apply(
        lambda row: pct_spread_score(
            bid=row["spread_bid"],
            ask=row["spread_ask"],
            max_pct_spread=configs.target_spread_pct,
            sigma=configs.pct_spread_sigma,
        ),
        axis=1,
    )
    structure_chain["oi_score"] = structure_chain["spread_oi"].apply(
        lambda x: oi_score(oi=x, target_oi=configs.oi_target)
    )
    structure_chain["theta_burden_score"] = structure_chain.apply(
        lambda row: theta_burden_score_from_mid(
            theta=row["spread_theta"],
            mid=row["spread_mid"],
            max_theta_burden=configs.theta_burden_max,
            sigma=configs.theta_burden_sigma,
        ),
        axis=1,
    )
    structure_chain["total_score"] = (
        structure_chain["moneyness_score"]
        + structure_chain["dte_score"]
        + structure_chain["mid_score"]
        + structure_chain["pct_spread_score"]
        + structure_chain["oi_score"]
        + structure_chain["theta_burden_score"]
    )
    return structure_chain
