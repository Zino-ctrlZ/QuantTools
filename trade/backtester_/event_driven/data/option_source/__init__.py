"""Abstract and concrete sources for run-owned option package datasets.

Comment density: orchestration

``OptionMarketDataSource`` extends ``BaseMarketDataSource`` (shared ``load`` /
``get_at_time`` / ``close``) with ``TradeID`` keys. Stock-only runs leave the
source unset on ``BacktestMarketData``. Tests inject
``ScriptedOptionMarketDataSource``. ``OptionTimeseriesSource`` builds net
package frames via ``legs.load_position_data_new``, stores legs/packages in the
shared disk caches from ``data.cache``, maps exact-session rows to
``AtTimePosition``, and exposes a fast Midpoint/Close ``close`` path.
Vendor premiums and Greeks are per-share; the source multiplies them by
``CONTRACT_MULTIPLIER`` (100) once on ``close`` and ``get_at_time`` so
consumers see per-contract units. Underlier spot / chain_spot stay unscaled.
Picker chains use ``chain.populate_cache_with_chain`` (registry ``option_chain``).

Core Modules:
    base: ``OptionMarketDataSource`` abstract API.
    scripted: In-memory harness source.
    timeseries: Real package frame loader (registry disk caches).
    legs: Single-opttick timeseries load into the options cache.
    chain: One-day underlier chain fetch for the scoring picker.
    rows: Contract multiplier and package/leg row helpers.

Core Classes:
    OptionMarketDataSource: Option key narrowing; default close via AtTime.
    ScriptedOptionMarketDataSource: In-memory snapshots keyed by trade id and date.
    OptionTimeseriesSource: Real package frame loader (registry disk caches).

Usage:
    >>> from trade.backtester_.event_driven.data.option_source import (
    ...     CONTRACT_MULTIPLIER,
    ...     OptionTimeseriesSource,
    ... )
"""

from trade.backtester_.event_driven.data.option_source.base import OptionMarketDataSource
from trade.backtester_.event_driven.data.option_source.rows import (
    CONTRACT_MULTIPLIER,
    OptionPackageFrameLoader,
)
from trade.backtester_.event_driven.data.option_source.scripted import (
    ScriptedOptionMarketDataSource,
)
from trade.backtester_.event_driven.data.option_source.timeseries import (
    OptionTimeseriesSource,
)

__all__ = [
    "CONTRACT_MULTIPLIER",
    "OptionMarketDataSource",
    "OptionPackageFrameLoader",
    "OptionTimeseriesSource",
    "ScriptedOptionMarketDataSource",
]
