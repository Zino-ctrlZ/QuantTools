"""Session option-chain loader for the event-driven picker.

Lifted from ``EventDriven.riskmanager.utils.populate_cache_with_chain``. Uses
the event-driven ``CacheRegistry`` (``option_chain``) instead of EVD's
persistent CustomCache. Vendors stay ThetaData via FinanceDatabase helpers.

Core Functions:
    populate_cache_with_chain: Fetch / cache a one-day chain for one underlier.
"""

from __future__ import annotations

from datetime import date as date_cls
from typing import Any, MutableMapping, Optional, Union

import numpy as np
import pandas as pd
from pandas.tseries.offsets import BDay

from dbase.DataAPI.ThetaData import retrieve_bulk_open_interest, retrieve_chain_bulk
from trade.assets.helpers.utils import swap_ticker
from trade.backtester_.event_driven.data.cache import OPTION_CHAIN, get_registry
from trade.datamanager.utils.date import _should_save_today
from trade.helpers.Logging import setup_logger
from trade.helpers.helper import change_to_last_busday, generate_option_tick_new, to_datetime
from trade.helpers.threads import runThreads

logger = setup_logger(__name__)

## Local avoid list (parity with EVD riskmanager.config).
_AVOID_OPTTICKS: dict[str, list[str]] = {
    "AAPL": ["AAPL20241220C225", "AAPL20241220C220"],
    "TSLA": ["TSLA20230120C1250", "TSLA20230120C1275"],
}

## When True, rewrite roots through ``swap_ticker`` (corporate renames).
_PATCH_TICKERS = True


def get_avoid_optticks(ticker: str) -> list[str]:
    """Return optticks to drop for ``ticker`` (empty when unset)."""
    return list(_AVOID_OPTTICKS.get(ticker, []))


def add_avoid_opttick(opttick: str, ticker: str) -> None:
    """Register one opttick to filter out of chains for ``ticker``."""
    bucket = _AVOID_OPTTICKS.setdefault(ticker, [])
    if opttick not in bucket:
        bucket.append(opttick)


def _chain_cache() -> MutableMapping[Any, Any]:
    """Shared disk cache for one-day option chains."""
    return get_registry().get(OPTION_CHAIN)


def populate_cache_with_chain(
    tick: str,
    date: Union[str, pd.Timestamp, date_cls],
    chain_spot: Optional[float] = None,
    print_url: bool = True,
    add_greeks: bool = False,
    force_persist: bool = False,
) -> pd.DataFrame:
    """Fetch a one-day option chain with today-aware caching.

    Historical chains are cached and reused. Today's chain reloads until
    ``_should_save_today`` says end-of-day data is stable (same rule as
    datamanager), unless ``force_persist`` is True.

    Args:
        tick: Underlying ticker.
        date: Chain valuation date.
        chain_spot: Optional spot for moneyness filtering.
        print_url: Unused; kept for call-site compatibility.
        add_greeks: Unused; greeks are filled later by the picker IV helper.
        force_persist: When True, write/read cache even for today's date.

    Returns:
        Chain DataFrame with ``opttick``, ``chain_id``, ``dte``, quotes, OI,
        and placeholder greek columns (lowercase names).
    """
    del print_url, add_greeks  ## API compatibility only
    date_str = pd.Timestamp(to_datetime(date)).strftime("%Y-%m-%d")
    key = (tick, date_str)
    chain_date = pd.Timestamp(date_str).date()
    should_use_cache = (
        chain_date < date_cls.today()
        or _should_save_today(max_date=chain_date)
        or force_persist
    )
    cache = _chain_cache()

    if should_use_cache and key in cache:
        chain_clipped = cache[key].copy()
        chain_clipped.columns = chain_clipped.columns.str.capitalize()
        chain_clipped.rename(columns={"Opttick": "opttick"}, inplace=True)
        for col in ("Datetime", "Dte", "Moneyness"):
            if col in chain_clipped.columns:
                chain_clipped.drop(columns=col, inplace=True)
    else:
        if not should_use_cache and key in cache:
            del cache[key]

        chain = retrieve_chain_bulk(
            symbol=tick,
            start_date=date,
            end_date=date,
            end_time="16:00",
            option_type="C",
            print_url=False,
            exp=None,
        )
        logger.info("Retrieved chain for %s on %s", tick, date)

        ## OI prints end-of-day — use prior business day to avoid lookahead.
        prev = change_to_last_busday(
            (pd.Timestamp(to_datetime(date)) - BDay(1)),
            time_of_day_aware=False,
        ).strftime("%Y-%m-%d")
        oi = retrieve_bulk_open_interest(
            symbol=tick, exp=0, start_date=prev, end_date=prev, print_url=False
        )

        chain_clipped = chain.reset_index()
        chain_clipped = chain_clipped.merge(
            oi[["Root", "Expiration", "Strike", "Right", "Open_interest"]],
            on=["Root", "Expiration", "Strike", "Right"],
            how="left",
        )

        if _PATCH_TICKERS:
            chain_clipped["Root"] = chain_clipped["Root"].apply(swap_ticker)

        if should_use_cache:
            cache[key] = chain_clipped.copy()
        chain_clipped.columns = chain_clipped.columns.str.capitalize()

    id_params = chain_clipped[["Root", "Right", "Expiration", "Strike"]].T.to_numpy()
    ids = runThreads(generate_option_tick_new, id_params)
    chain_clipped["opttick"] = ids

    filter_opt = get_avoid_optticks(tick)
    chain_clipped["datetime"] = pd.to_datetime(date)
    chain_clipped = chain_clipped[~chain_clipped["opttick"].isin(filter_opt)]
    chain_clipped["chain_id"] = (
        chain_clipped["opttick"] + "_" + chain_clipped["datetime"].astype(str)
    )
    chain_clipped["dte"] = (
        pd.to_datetime(chain_clipped["Expiration"]) - pd.to_datetime(chain_clipped["datetime"])
    ).dt.days

    if chain_spot:
        chain_clipped["spot"] = chain_spot
        chain_clipped["moneyness"] = 0.0
        calls = chain_clipped["Right"] == "C"
        puts = chain_clipped["Right"] == "P"
        chain_clipped.loc[calls, "moneyness"] = (
            chain_clipped.loc[calls, "Strike"] / chain_clipped.loc[calls, "spot"]
        )
        chain_clipped.loc[puts, "moneyness"] = (
            chain_clipped.loc[puts, "spot"] / chain_clipped.loc[puts, "Strike"]
        )
        chain_clipped = chain_clipped[chain_clipped["moneyness"].between(0.01, 3)]

    chain_clipped.columns = chain_clipped.columns.str.lower()
    chain_clipped["pct_spread"] = (
        (chain_clipped["closeask"] - chain_clipped["closebid"]) / chain_clipped["midpoint"]
    )
    ## Greeks filled later by picker IV helper when needed.
    chain_clipped[["iv", "delta", "gamma", "vega", "theta", "rho", "volga"]] = np.nan

    return chain_clipped
