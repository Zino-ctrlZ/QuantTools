"""Fill missing IV and Black-Scholes greeks on a filtered option chain.

Lifted from ``EventDriven.riskmanager.picker.iv_helper`` with the same maths.
Vendor chains often ship rows with NaN ``iv``; the pairers need ``delta`` and
``theta`` for masks and scoring, so this step backs out IV from the midpoint
and computes analytic greeks off a continuous-dividend forward.

Comment density: domain policy

Core Functions:
    get_rates_on_date: Risk-free rate for one session (memoized per date).
    _add_greeks_and_iv_to_chain: Fill ``iv`` / greeks for NaN-IV rows.

Caching Strategy:
    - Per-contract IV/greeks live in the shared event-driven registry cache
      ``picker_chain_greeks`` (disk). Keys are
      ``(root, expiration, strike, right, date)``; values depend only on the
      chain row and date, so persisting across runs is safe.
    - Rates live in the shared ``picker_rates`` memory cache keyed by
      ``YYYY-MM-DD``.

Risk/Assumptions:
    - All rows in one chain share a root (one dividend schedule lookup).
    - Rows with a vendor IV are left untouched.
"""

from __future__ import annotations

from datetime import date as date_cls
from typing import Any, Dict, Union

import numpy as np
import pandas as pd

from trade.backtester_.event_driven.data.cache import PICKER_CHAIN_GREEKS, PICKER_RATES, get_registry
from trade.datamanager import DividendDataManager, RatesDataManager
from trade.datamanager._enums import DivType
from trade.helpers.Logging import setup_logger
from trade.helpers.helper import time_distance_helper, to_datetime
from trade.optionlib.assets.forward import vectorized_forward_continuous
from trade.optionlib.greeks.analytical.black_scholes import black_scholes_analytic_greeks_vectorized
from trade.optionlib.vol.implied_vol import vector_bsm_iv_estimation

logger = setup_logger(__name__, stream_log_level="WARNING")

_GREEK_COLUMNS = ("iv", "delta", "gamma", "vega", "theta", "rho", "volga")


def get_rates_on_date(session: Union[str, pd.Timestamp, date_cls]) -> float:
    """Return the risk-free rate for ``session``, memoized in ``picker_rates``.

    Args:
        session: Session date in any form ``to_datetime`` accepts.

    Returns:
        Annualized continuous rate from ``RatesDataManager``.
    """
    date_str = pd.Timestamp(to_datetime(session)).strftime("%Y-%m-%d")
    rates_cache = get_registry().get(PICKER_RATES)
    cached = rates_cache.get(date_str)
    if cached is not None:
        return cached
    rate = float(RatesDataManager().get_rate(session).timeseries.values[0])
    rates_cache[date_str] = rate
    logger.debug("get_rates_on_date miss date=%s rate=%s", date_str, rate)
    return rate


def _add_greeks_and_iv_to_chain(
    filtered: pd.DataFrame,
    date: Union[str, pd.Timestamp, date_cls],
    chain_spot: float,
) -> pd.DataFrame:
    """Fill ``iv`` and greeks for rows whose vendor IV is NaN.

    Mutates and returns ``filtered``. Cache hits are applied first; only the
    remaining rows go through IV estimation and analytic greeks, and only
    those newly computed rows are written back to the cache.

    Args:
        filtered: Chain after ``filter_contracts`` (needs ``root``,
            ``expiration``, ``strike``, ``right``, ``midpoint``, ``iv``).
        date: Session date.
        chain_spot: Spot used for the forward (split-aware chain spot).

    Returns:
        The same frame with ``iv``, ``delta``, ``gamma``, ``vega``, ``theta``,
        ``rho``, and ``volga`` filled where they were missing.
    """
    if filtered.empty:
        return filtered
    session = pd.Timestamp(to_datetime(date)).date()
    rate = get_rates_on_date(session)

    nan_iv_chain = filtered[filtered["iv"].isna()]
    if nan_iv_chain.empty:
        return filtered

    # --- step 1: apply cached IV/greeks ---
    greeks_cache = get_registry().get(PICKER_CHAIN_GREEKS)
    cached_data: Dict[Any, Dict[str, float]] = {}
    for idx, root, expiration, strike, right in zip(
        nan_iv_chain.index,
        nan_iv_chain["root"].values,
        nan_iv_chain["expiration"].values,
        nan_iv_chain["strike"].values,
        nan_iv_chain["right"].values,
    ):
        cached_value = greeks_cache.get((root, expiration, strike, right, session))
        if cached_value is not None:
            cached_data[idx] = cached_value
    for idx, data in cached_data.items():
        for col in _GREEK_COLUMNS:
            filtered.loc[idx, col] = data[col]

    if cached_data:
        nan_iv_chain = nan_iv_chain[~nan_iv_chain.index.isin(cached_data.keys())]
    logger.debug(
        "iv_helper date=%s cache_hits=%s to_compute=%s",
        session,
        len(cached_data),
        len(nan_iv_chain),
    )
    if nan_iv_chain.empty:
        return filtered

    # --- step 2: forward from spot, rate, and continuous dividend yield ---
    ## One dividend lookup per chain: every row shares the underlier root.
    div_dm = DividendDataManager(filtered["root"].iloc[0])
    q = div_dm.get_schedule(session, session, DivType.CONTINUOUS).timeseries.values[0]
    n = len(nan_iv_chain)
    t = np.array(time_distance_helper([session] * n, nan_iv_chain["expiration"].values))
    forward = vectorized_forward_continuous(
        S=[chain_spot] * n,
        r=[rate] * n,
        q_factor=np.exp(-q * t),
        T=t,
    )

    # --- step 3: back out IV from midpoint, then analytic greeks ---
    rights = nan_iv_chain["right"].str.lower().values
    iv = vector_bsm_iv_estimation(
        F=forward,
        K=nan_iv_chain["strike"].values,
        T=t,
        r=[rate] * n,
        market_price=nan_iv_chain["midpoint"].values,
        right=rights,
    )
    greeks = black_scholes_analytic_greeks_vectorized(
        F=forward,
        K=nan_iv_chain["strike"].values,
        T=t,
        r=[rate] * n,
        sigma=iv,
        option_type=rights,
    )
    greeks_df = pd.DataFrame(greeks, index=nan_iv_chain.index)
    filtered.loc[nan_iv_chain.index, "iv"] = iv
    for col in _GREEK_COLUMNS[1:]:
        filtered.loc[nan_iv_chain.index, col] = greeks_df[col]

    # --- step 4: persist only newly computed rows ---
    for idx, root, expiration, strike, right in zip(
        nan_iv_chain.index,
        nan_iv_chain["root"].values,
        nan_iv_chain["expiration"].values,
        nan_iv_chain["strike"].values,
        nan_iv_chain["right"].values,
    ):
        greeks_cache[(root, expiration, strike, right, session)] = {
            col: filtered.at[idx, col] for col in _GREEK_COLUMNS
        }
    return filtered
