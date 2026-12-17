"""Single-leg option timeseries loader for package frames.

Lifted from ``EventDriven.riskmanager.utils.load_position_data_new``. Uses
``trade.datamanager.loaders.load_full_option_data`` and stores frames in the
caller-supplied mapping (usually the shared ``processed_option_data`` registry
cache). Live-diag EVD checkpoints are omitted — event-driven logging covers
load boundaries.

Core Functions:
    load_position_data: Load one opttick timeseries into ``processed_option_data``.
"""

from __future__ import annotations

import time
from typing import MutableMapping, Union

import pandas as pd

from trade.datamanager.loaders import load_full_option_data
from trade.datamanager.utils.date import sync_date_index
from trade.helpers.Logging import setup_logger
from trade.helpers.helper import parse_option_tick

logger = setup_logger(__name__)


def load_position_data(
    opttick: str,
    processed_option_data: MutableMapping[str, pd.DataFrame],
    start: Union[str, pd.Timestamp],
    end: Union[str, pd.Timestamp],
) -> pd.DataFrame:
    """Load one option leg's joined greeks / quotes / spot / rates / vol.

    Cache hit returns the stored frame. Miss loads via datamanager, joins
    artifacts on a synced date index, stores under ``opttick``, and returns.

    Args:
        opttick: Option tick string (e.g. ``AAPL20240621C200``).
        processed_option_data: Mutable cache mapping (often registry
            ``processed_option_data``).
        start: Window start for the vendor / datamanager load.
        end: Window end for the load.

    Returns:
        Joined leg DataFrame with capitalized greek/quote columns plus ``s``,
        ``r``, and ``vol``.
    """
    if opttick in processed_option_data:
        return processed_option_data[opttick]

    option_meta = parse_option_tick(opttick)
    started = time.time()
    new_data = load_full_option_data(
        symbol=option_meta["ticker"],
        expiration=option_meta["exp_date"],
        strike=option_meta["strike"],
        right=option_meta["put_call"],
        start_date=start,
        end_date=end,
    )
    logger.info(
        "load_position_data opttick=%s elapsed_s=%.2f",
        opttick,
        time.time() - started,
    )

    greeks = new_data.greek.timeseries
    option_spot = new_data.option_spot.timeseries
    s = new_data.spot.timeseries
    y = new_data.dividend.timeseries
    r = new_data.rates.timeseries
    vol = new_data.vol.timeseries
    greeks, option_spot, s, y, r, vol = sync_date_index(greeks, option_spot, s, y, r, vol)

    s.name = "s"
    r.name = "r"
    vol.name = "vol"
    data = greeks.join(option_spot[["midpoint", "closeask", "closebid"]])
    data.columns = data.columns.str.capitalize()
    data = data.join(s).join(r).join(vol)
    processed_option_data[opttick] = data
    return data


## Alias matching the historical EVD name used by callers / docs.
load_position_data_new = load_position_data
