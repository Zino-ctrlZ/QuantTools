"""Generalized Hurst exponent H(q) for a price or level series.

Estimates H(q) from the scaling of renormalized q-moments of increments,
following Di Matteo et al. Useful as a persistence / mean-reversion
diagnostic (H < 0.5 mean-reverting, H ≈ 0.5 random, H > 0.5 trending).

Core Functions:
        genhurst: Mean generalized Hurst exponent for a series and moment q.

Attribution:
        Matlab original by Tomaso Aste (2013); Python translation by
        Peter Rupprecht (2017), https://github.com/PTRRupprecht/GenHurst.
        References: Di Matteo et al., Physica A 324 (2003); JBF 29 (2005);
        Quantitative Finance 7 (2007).

Usage:
        >>> import numpy as np
        >>> from trade.backtester_.genhurst import genhurst
        >>> H = genhurst(np.random.rand(10000), q=3)
"""

from __future__ import annotations

from typing import Union

import numpy as np
import warnings

from trade.helpers.Logging import setup_logger

logger = setup_logger(__name__)

ArrayLike = Union[np.ndarray, list]


def genhurst(S: ArrayLike, q: float) -> float:
    """Estimate the generalized Hurst exponent H(q) for a 1-D series.

    Uses the scaling of renormalized q-moments:

        <|x(t+r) - x(t)|^q> / <|x(t)|^q> ~ r^[q H(q)]

    over lag windows ``Tmax`` in ``[5, 19]``, then averages the local
    slopes and divides by ``q``. Series length above 50 is recommended;
    below 100 a warning is emitted.

    Args:
        S: One-dimensional level series (prices, log-prices, etc.).
            Length greater than 50 is recommended.
        q: Moment order for the generalized Hurst exponent (e.g. 1 or 3).

    Returns:
        Scalar mean generalized Hurst exponent ``H(q)``.

    Examples:
        >>> import numpy as np
        >>> H = genhurst(np.random.rand(10000), q=3)
        >>> isinstance(float(H), float)
        True
    """
    S = np.asarray(S, dtype=np.float64).reshape(-1)
    L = len(S)
    if L < 100:
        warnings.warn("Data series very short!")
        logger.warning("genhurst short series length=%s (recommend >= 100)", L)

    H = np.zeros((len(range(5, 20)), 1))
    k = 0

    for Tmax in range(5, 20):
        x = np.arange(1, Tmax + 1, 1)
        mcord = np.zeros((Tmax, 1))

        for tt in range(1, Tmax + 1):
            dV = S[np.arange(tt, L, tt)] - S[np.arange(tt, L, tt) - tt]
            VV = S[np.arange(tt, L + tt, tt) - tt]
            N = len(dV) + 1
            X = np.arange(1, N + 1, dtype=np.float64)
            Y = VV
            mx = np.sum(X) / N
            SSxx = np.sum(X**2) - N * mx**2
            my = np.sum(Y) / N
            SSxy = np.sum(np.multiply(X, Y)) - N * mx * my
            cc1 = SSxy / SSxx
            cc2 = my - cc1 * mx
            ddVd = dV - cc1
            VVVd = VV - np.multiply(cc1, np.arange(1, N + 1, dtype=np.float64)) - cc2
            mcord[tt - 1] = np.mean(np.abs(ddVd) ** q) / np.mean(np.abs(VVVd) ** q)

        mx = np.mean(np.log10(x))
        SSxx = np.sum(np.log10(x) ** 2) - Tmax * mx**2
        my = np.mean(np.log10(mcord))
        SSxy = (
            np.sum(np.multiply(np.log10(x), np.transpose(np.log10(mcord))))
            - Tmax * mx * my
        )
        H[k] = SSxy / SSxx
        k = k + 1

    mH = float(np.mean(H) / q)
    logger.debug("genhurst done length=%s q=%s H=%s", L, q, mH)
    return mH
