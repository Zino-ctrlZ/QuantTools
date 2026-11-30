"""Stateful hysteresis classification for continuous feature Series.

Boundaries are ascending. State ``-1`` means missing / reset. Finite values
map to states ``1 .. len(boundaries)+1`` via ``searchsorted`` (left-inclusive
intervals). Hysteresis delays state changes until the value clears a band
beyond the shared boundary.

Comment density: domain policy.
"""

from __future__ import annotations

from typing import Sequence, Union

import numpy as np
import pandas as pd

from trade.helpers.Logging import setup_logger

logger = setup_logger(__name__)

BoundaryLike = Union[Sequence[float], np.ndarray]

## Missing / reset sentinel. Matches classifier ``DisplayIntEnum`` ``NAN = -1``.
MISSING_STATE: int = -1


def classify_regime(
    series: pd.Series,
    boundaries: BoundaryLike,
    hysteresis: float = 0.0,
) -> pd.Series:
    """Map a continuous Series to integer regime states with optional hysteresis.

    Missing or non-finite values become state ``-1`` and reset the previous
    state so the next finite observation is placed with a fresh
    ``searchsorted`` (no hysteresis carry across gaps).

    Args:
        series: Continuous feature values, chronological unique index.
        boundaries: Strictly ascending finite cut points. ``n`` cuts create
            ``n + 1`` positive states (``1 .. n+1``).
        hysteresis: Nonnegative band that must be cleared to move up or down
            a state. ``0.0`` is a plain threshold classifier.

    Returns:
        Integer Series (``int16``) aligned to ``series.index``. Name is
        ``{series.name}_regime`` when ``series.name`` is set, else ``regime``.

    Raises:
        ValueError: Invalid boundaries, hysteresis, or a non-monotonic /
            duplicate index.
    """
    cuts = np.asarray(boundaries, dtype=float)
    if cuts.ndim != 1 or len(cuts) == 0:
        raise ValueError("boundaries must be a non-empty 1-d sequence")
    if not np.isfinite(cuts).all() or np.any(np.diff(cuts) <= 0):
        raise ValueError("boundaries must be finite and strictly increasing")
    if not np.isfinite(hysteresis) or hysteresis < 0:
        raise ValueError("hysteresis must be finite and nonnegative")
    if not series.index.is_monotonic_increasing or not series.index.is_unique:
        raise ValueError("series must have a unique, chronological index")

    n_states = len(cuts) + 1
    values = series.to_numpy(dtype=float, na_value=np.nan)
    regimes = np.full(len(values), MISSING_STATE, dtype=np.int16)
    previous = MISSING_STATE

    for i, value in enumerate(values):
        if not np.isfinite(value):
            previous = MISSING_STATE
            continue

        if previous == MISSING_STATE:
            state = int(np.searchsorted(cuts, value, side="right")) + 1
        else:
            state = previous
            while state < n_states and value >= cuts[state - 1] + hysteresis:
                state += 1
            while state > 1 and value < cuts[state - 2] - hysteresis:
                state -= 1

        regimes[i] = state
        previous = state

    out_name = f"{series.name}_regime" if series.name else "regime"
    return pd.Series(regimes, index=series.index, name=out_name)


def classify_panel(
    frame: pd.DataFrame,
    boundaries: BoundaryLike,
    hysteresis: float = 0.0,
) -> pd.DataFrame:
    """Classify each column of ``frame`` with the same boundaries and hysteresis.

    Args:
        frame: Date-by-ticker (or date-by-series) continuous values.
        boundaries: Strictly ascending finite cut points.
        hysteresis: Nonnegative hysteresis band.

    Returns:
        DataFrame of integer regimes with the same shape as ``frame``.
    """
    cleaned = frame.replace([np.inf, -np.inf], np.nan).astype(float)
    return cleaned.apply(
        classify_regime,
        boundaries=boundaries,
        hysteresis=hysteresis,
    )
