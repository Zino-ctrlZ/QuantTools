"""Convert strategy inputs into a ``SystematicMultiAsset`` book.

``EventDrivenBacktest`` takes a book as its signal authority. Lists and single
``StrategyBase`` instances are adapted here so harness cases and callers can
keep passing a flat list while the engine always talks to a book.

Comment density: orchestration

Core Functions:
    as_book: Normalize a book, MultiAsset, strategy, or strategy list.

Processing Flow:
    1. Pass through an existing ``SystematicMultiAsset``.
    2. Wrap ``MultiAssetStrategy`` via ``Sleeve.from_multiasset``.
    3. Group ``StrategyBase`` instances by class into sleeves with per-ticker params.
    4. Reject open positions and mixed ``tplusn`` inside one list (rebuild would lie).

Usage:
    >>> book = as_book([strategy_a, strategy_b])
    >>> children = book.build()
"""

from __future__ import annotations

from typing import Dict, List, Mapping, Optional, Sequence, Type, Union

from trade.backtester_._multi_asset_strategy import MultiAssetStrategy
from trade.backtester_._strategy import StrategyBase
from trade.backtester_.data import PTDataset
from trade.backtester_.systematic import Sleeve, SystematicMultiAsset
from trade.helpers.Logging import setup_logger
from trade.helpers.helper import to_datetime

logger = setup_logger(__name__)

BookSource = Union[SystematicMultiAsset, MultiAssetStrategy, StrategyBase, Sequence[StrategyBase]]


class AdapterError(ValueError):
    """Raised when a source cannot be rebuilt into a faithful book."""


def as_book(source: BookSource) -> SystematicMultiAsset:
    """Return a ``SystematicMultiAsset`` for ``source``, rebuilding children later via ``build``.

    Instance position state is discarded: the book recipe only carries class,
    params, data, start date, and ``tplusn``. Callers must pass flat strategies.

    Args:
        source: An existing book, a ``MultiAssetStrategy``, one ``StrategyBase``,
            or a sequence of strategies.

    Returns:
        A book ready for ``build`` / ``generate_signals_on_date``.

    Raises:
        AdapterError: Open positions, empty input, mixed ``tplusn``, or missing
            ticker/data that would make a rebuild unfaithful.
        TypeError: Unsupported source type.
    """
    if isinstance(source, SystematicMultiAsset):
        logger.info("as_book path=passthrough sleeves=%s", [s.name for s in source.spec.sleeves])
        return source

    if isinstance(source, MultiAssetStrategy):
        return _from_multiasset(source)

    if isinstance(source, StrategyBase):
        return _from_strategies([source])

    if isinstance(source, Sequence) and not isinstance(source, (str, bytes)):
        strategies = list(source)
        if not strategies:
            raise AdapterError("as_book requires at least one strategy")
        if not all(isinstance(s, StrategyBase) for s in strategies):
            raise TypeError("as_book sequence must contain only StrategyBase instances")
        return _from_strategies(strategies)

    raise TypeError(
        f"as_book expected SystematicMultiAsset, MultiAssetStrategy, StrategyBase, "
        f"or a sequence of StrategyBase; got {type(source).__name__}"
    )


def _from_multiasset(multi: MultiAssetStrategy) -> SystematicMultiAsset:
    """Wrap a ``MultiAssetStrategy`` as a one-sleeve book.

    Args:
        multi: Live multi-asset container.

    Returns:
        Book whose sleeve mirrors ``Sleeve.from_multiasset``.
    """
    for ticker, child in multi.asset_strategies.items():
        if child.position_open:
            raise AdapterError(
                f"as_book refuses MultiAssetStrategy with an open position on {ticker}"
            )
    sleeve = Sleeve.from_multiasset(multi)
    tplusn = int(multi.tplusn) if multi.tplusn is not None else 0
    book = SystematicMultiAsset(
        [sleeve],
        multi.data,
        start_trading_date=multi.start_date,
        tplusn=tplusn,
    )
    logger.info(
        "as_book path=multiasset sleeve=%s tickers=%s tplusn=%s",
        sleeve.name,
        list(multi.data),
        tplusn,
    )
    return book


def _from_strategies(strategies: Sequence[StrategyBase]) -> SystematicMultiAsset:
    """Build one sleeve per strategy class with per-ticker ``asset_params``.

    Args:
        strategies: Flat strategy instances to adapt.

    Returns:
        Book that rebuilds equivalent children on ``build``.

    Raises:
        AdapterError: Open positions, missing ticker/data, or mixed ``tplusn``.
    """
    ## --- validate rebuildability ---
    tplusns = []
    for strategy in strategies:
        if strategy.position_open:
            raise AdapterError(
                f"as_book refuses open position on {type(strategy).__name__}:{strategy.ticker}"
            )
        if not strategy.ticker:
            raise AdapterError(f"{type(strategy).__name__} is missing ticker")
        if strategy.data is None:
            raise AdapterError(f"{type(strategy).__name__}:{strategy.ticker} is missing data")
        tplusns.append(int(strategy.tplusn) if strategy.tplusn is not None else 0)

    ## Book stamp is only used when ``build()`` rebuilds children. List inputs keep
    ## live instances (and their own tplusn) inside EventDrivenBacktest.
    unique_tn = sorted(set(tplusns))
    tplusn = unique_tn[0] if len(unique_tn) == 1 else 0
    if len(unique_tn) > 1:
        logger.info(
            "as_book mixed tplusn=%s; book stamp=0 (live children keep their own)",
            unique_tn,
        )

    ## --- group by class (sleeve name = class name, matching old ED key shape) ---
    by_class: Dict[Type[StrategyBase], List[StrategyBase]] = {}
    for strategy in strategies:
        by_class.setdefault(type(strategy), []).append(strategy)

    sleeves: List[Sleeve] = []
    data: Dict[str, PTDataset] = {}
    for cls, group in by_class.items():
        asset_params: Dict[str, Mapping[str, object]] = {}
        tickers: List[str] = []
        for strategy in group:
            ticker = str(strategy.ticker)
            if ticker in asset_params:
                raise AdapterError(
                    f"as_book saw duplicate {cls.__name__}:{ticker}; use distinct tickers or sleeves"
                )
            if ticker in data and data[ticker] is not strategy.data:
                raise AdapterError(f"as_book saw conflicting datasets for ticker {ticker}")
            data[ticker] = strategy.data
            tickers.append(ticker)
            asset_params[ticker] = dict(strategy.get_bt_params())
        sleeves.append(
            Sleeve(
                name=cls.__name__,
                strategy_class=cls,
                asset_params=asset_params,
                tickers=tickers,
            )
        )

    starts = [s.start_date for s in strategies if s.start_date is not None]
    start_trading_date: Optional[str] = None
    if starts:
        start_trading_date = min(to_datetime(ts) for ts in starts).strftime("%Y-%m-%d")

    book = SystematicMultiAsset(
        sleeves,
        data,
        start_trading_date=start_trading_date,
        tplusn=tplusn,
    )
    logger.info(
        "as_book path=strategies n=%s sleeves=%s tickers=%s tplusn=%s",
        len(strategies),
        [s.name for s in sleeves],
        list(data),
        tplusn,
    )
    return book
