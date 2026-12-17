"""Central cache registry for event_driven market-data frames.

Comment density: orchestration

Sources ask this module for caches instead of constructing ``CustomCache`` or
plain dicts themselves. Named caches obtained via ``CacheRegistry.get`` are
**shared references** — a notebook that ``get``s the same name sees the same
store the backtest uses. ``create`` returns an isolated instance. Options leg
frames and net position frames default to disk; small run state stays memory.

Core Classes:
    CacheBackend: ``memory`` or ``disk``.
    CacheSpec: Frozen recipe for one named cache.
    MemoryCache: In-process dict with a mapping API.
    CacheRegistry: get / create / snapshot / describe.

Core Functions:
    get_registry: Process-wide default registry.

Usage:
    >>> from trade.backtester_.event_driven.data.cache import get_registry
    >>> legs = get_registry().get("processed_option_data")
    >>> get_registry().get("processed_option_data") is legs
    True
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, MutableMapping, Optional, Tuple

from trade.helpers.Logging import setup_logger
from trade.helpers.helper import CustomCache

logger = setup_logger(__name__)

## Well-known shared names.
PROCESSED_OPTION_DATA = "processed_option_data"
POSITION_DATA = "position_data"
EQUITY_TIMESERIES = "equity_timeseries"
## Options picker: per-contract IV/greeks (disk) and per-date risk-free rate (memory).
PICKER_CHAIN_GREEKS = "picker_chain_greeks"
PICKER_RATES = "picker_rates"
## One-day underlier chains for the scoring picker (disk).
OPTION_CHAIN = "option_chain"

## Recipes for isolated BacktestMarketData run caches (always ``create``).
EQUITY_CLOSE = "equity_close"
EQUITY_SPLIT = "equity_split"
OPTION_CLOSE = "option_close"
AT_TIME = "at_time"


class CacheBackend(str, Enum):
    """Where cache entries live."""

    MEMORY = "memory"
    DISK = "disk"


@dataclass(frozen=True, slots=True)
class CacheSpec:
    """Recipe for building or looking up one named cache.

    Attributes:
        name: Registry key (what ``get`` / ``create`` use).
        backend: Memory dict or on-disk ``CustomCache``.
        fname: Disk folder name under ``location``; defaults to ``ed_{name}``.
        location: Parent directory for disk caches; defaults to
            ``<GEN_CACHE_PATH>/event_driven`` (matching ``trade.GEN_CACHE_PATH``).
        expire_days: Disk entry / directory expiry hint for ``CustomCache``.
        clear_on_exit: When True, disk cache clears when the process exits.
        size_limit: Optional on-disk size cap in bytes.
    """

    name: str
    backend: CacheBackend = CacheBackend.MEMORY
    fname: Optional[str] = None
    location: Optional[Path] = None
    expire_days: int = 100
    clear_on_exit: bool = False
    size_limit: Optional[int] = None

    def resolved_fname(self) -> str:
        """Return the on-disk folder name for this spec."""
        if self.fname:
            return str(self.fname)
        return f"ed_{self.name}"

    def resolved_location(self) -> Path:
        """Return the parent directory for disk caches under ``GEN_CACHE_PATH``."""
        if self.location is not None:
            return Path(self.location)
        env_path = os.environ.get("GEN_CACHE_PATH")
        if env_path:
            return Path(env_path) / "event_driven"
        from trade import GEN_CACHE_PATH

        return Path(GEN_CACHE_PATH) / "event_driven"


class MemoryCache(MutableMapping[Any, Any]):
    """In-process dict-backed cache with a stable mapping API.

    Attributes:
        name: Optional label for describe / logging.
    """

    def __init__(self, name: str = "memory") -> None:
        """Create an empty memory cache.

        Args:
            name: Label used in describe output.
        """
        self.name = name
        self._data: Dict[Any, Any] = {}
        self.dir: Optional[Path] = None

    def __getitem__(self, key: Any) -> Any:
        return self._data[key]

    def __setitem__(self, key: Any, value: Any) -> None:
        self._data[key] = value

    def __delitem__(self, key: Any) -> None:
        del self._data[key]

    def __iter__(self) -> Iterator[Any]:
        return iter(self._data)

    def __len__(self) -> int:
        return len(self._data)

    def clear(self) -> None:
        """Drop all entries."""
        self._data.clear()

    def get(self, key: Any, default: Any = None) -> Any:
        """Return value or ``default`` without raising."""
        return self._data.get(key, default)


def _build_cache(spec: CacheSpec) -> MutableMapping[Any, Any]:
    """Construct a new cache instance from ``spec`` (not registered).

    Args:
        spec: Backend and disk parameters.

    Returns:
        A new ``MemoryCache`` or ``CustomCache``.

    Raises:
        ValueError: When ``backend`` is unknown.
    """
    if spec.backend is CacheBackend.MEMORY:
        cache: MutableMapping[Any, Any] = MemoryCache(name=spec.name)
        logger.info("cache build memory name=%s", spec.name)
        return cache
    if spec.backend is CacheBackend.DISK:
        location = spec.resolved_location()
        location.mkdir(parents=True, exist_ok=True)
        kwargs: Dict[str, Any] = {
            "location": location,
            "fname": spec.resolved_fname(),
            "expire_days": spec.expire_days,
            "clear_on_exit": spec.clear_on_exit,
        }
        if spec.size_limit is not None:
            kwargs["size_limit"] = spec.size_limit
        cache = CustomCache(**kwargs)
        logger.info(
            "cache build disk name=%s fname=%s location=%s clear_on_exit=%s",
            spec.name,
            spec.resolved_fname(),
            location,
            spec.clear_on_exit,
        )
        return cache
    raise ValueError(f"Unknown cache backend: {spec.backend!r}")


## Shared defaults: options/position on disk; equity series in memory for now.
_DEFAULT_SPECS: Dict[str, CacheSpec] = {
    PROCESSED_OPTION_DATA: CacheSpec(
        name=PROCESSED_OPTION_DATA,
        backend=CacheBackend.DISK,
        fname="ed_processed_option_data",
        expire_days=100,
        clear_on_exit=False,
    ),
    POSITION_DATA: CacheSpec(
        name=POSITION_DATA,
        backend=CacheBackend.DISK,
        fname="ed_position_data",
        expire_days=100,
        clear_on_exit=False,
    ),
    EQUITY_TIMESERIES: CacheSpec(
        name=EQUITY_TIMESERIES,
        backend=CacheBackend.MEMORY,
    ),
    ## Same role as EVD ``chain_greeks_cache``: IV/greeks are a pure function of
    ## the chain row + date, so persisting across runs is safe.
    PICKER_CHAIN_GREEKS: CacheSpec(
        name=PICKER_CHAIN_GREEKS,
        backend=CacheBackend.DISK,
        fname="ed_picker_chain_greeks",
        expire_days=100,
        clear_on_exit=False,
    ),
    PICKER_RATES: CacheSpec(
        name=PICKER_RATES,
        backend=CacheBackend.MEMORY,
    ),
    OPTION_CHAIN: CacheSpec(
        name=OPTION_CHAIN,
        backend=CacheBackend.DISK,
        fname="ed_option_chain",
        expire_days=30,
        clear_on_exit=False,
    ),
}

## Isolated BMD run-cache recipes (``create`` only — never shared via ``get``).
_RUN_CACHE_SPECS: Dict[str, CacheSpec] = {
    EQUITY_CLOSE: CacheSpec(name=EQUITY_CLOSE, backend=CacheBackend.MEMORY),
    EQUITY_SPLIT: CacheSpec(name=EQUITY_SPLIT, backend=CacheBackend.MEMORY),
    OPTION_CLOSE: CacheSpec(name=OPTION_CLOSE, backend=CacheBackend.MEMORY),
    AT_TIME: CacheSpec(name=AT_TIME, backend=CacheBackend.MEMORY),
}


class CacheRegistry:
    """Tracks named caches and hands out shared or fresh instances.

    ``get(name)`` always returns the same object for that name in this
    registry (shared reference). ``create(spec)`` always builds a new
    isolated instance and does not replace the shared slot unless you
    ``register`` it.
    """

    def __init__(self) -> None:
        """Start with default specs registered but not opened."""
        self._specs: Dict[str, CacheSpec] = {
            **_DEFAULT_SPECS,
            **_RUN_CACHE_SPECS,
        }
        self._shared: Dict[str, MutableMapping[Any, Any]] = {}
        ## Isolated instances from ``create`` (for describe / operator peek).
        self._created: List[Tuple[str, MutableMapping[Any, Any]]] = []
        logger.info(
            "CacheRegistry init default_specs=%s",
            list(self._specs),
        )

    def register(self, spec: CacheSpec, *, replace: bool = False) -> None:
        """Record a recipe for ``spec.name``.

        Does not open the cache until ``get`` / ``create``. If a shared
        instance already exists and ``replace`` is False, raises.

        Args:
            spec: Cache recipe.
            replace: When True, drop any open shared instance and overwrite
                the recipe.

        Raises:
            ValueError: When the name is already open and ``replace`` is False.
        """
        if spec.name in self._shared and not replace:
            raise ValueError(f"Cache {spec.name!r} is already open; pass replace=True to rebuild")
        if replace and spec.name in self._shared:
            self._shared.pop(spec.name, None)
        self._specs[spec.name] = spec
        logger.info(
            "CacheRegistry.register name=%s backend=%s replace=%s",
            spec.name,
            spec.backend.value,
            replace,
        )

    def get(self, name: str) -> MutableMapping[Any, Any]:
        """Return the shared cache for ``name`` (create-on-first-use).

        Args:
            name: Registered cache name.

        Returns:
            The process-wide shared mapping for this registry.

        Raises:
            KeyError: When ``name`` has no registered ``CacheSpec``.
        """
        if name in self._shared:
            return self._shared[name]
        spec = self._specs.get(name)
        if spec is None:
            raise KeyError(f"No CacheSpec for {name!r}; register(...) or use a default name")
        cache = _build_cache(spec)
        self._shared[name] = cache
        logger.info("CacheRegistry.get opened shared name=%s", name)
        return cache

    def create(
        self,
        spec: Optional[CacheSpec] = None,
        *,
        name: Optional[str] = None,
    ) -> MutableMapping[Any, Any]:
        """Build a new isolated cache (not the shared ``get`` slot).

        Pass either a full ``spec`` or a registered ``name`` (uses that recipe).
        Created instances are tracked for ``describe(include_created=True)``.

        Args:
            spec: Explicit recipe. Mutually exclusive with ``name``.
            name: Registered recipe name (e.g. ``equity_close``).

        Returns:
            A fresh mapping instance.

        Raises:
            ValueError: When both or neither of ``spec`` / ``name`` are given.
            KeyError: When ``name`` is not registered.
        """
        if spec is None and name is None:
            raise ValueError("create requires spec= or name=")
        if spec is not None and name is not None:
            raise ValueError("create accepts spec= or name=, not both")
        if spec is None:
            assert name is not None
            recipe = self._specs.get(name)
            if recipe is None:
                raise KeyError(f"No CacheSpec for {name!r}")
            spec = recipe
        cache = _build_cache(spec)
        self._created.append((spec.name, cache))
        logger.info(
            "CacheRegistry.create isolated name=%s backend=%s tracked=%s",
            spec.name,
            spec.backend.value,
            len(self._created),
        )
        return cache

    def snapshot(self, name: str) -> Dict[Any, Any]:
        """Shallow-copy entries from the shared cache into a plain dict.

        Values (e.g. DataFrames) are **not** deep-copied — mutations to a
        frame still affect the shared store.

        Args:
            name: Registered cache name.

        Returns:
            New dict of key → value references.
        """
        cache = self.get(name)
        return dict(cache.items()) if hasattr(cache, "items") else {k: cache[k] for k in cache}

    def describe(
        self,
        name: Optional[str] = None,
        *,
        include_created: bool = False,
    ) -> List[Dict[str, Any]]:
        """Return metadata for one cache or all registered names.

        Args:
            name: Specific cache; None lists every registered spec.
            include_created: When True, also list isolated ``create`` instances.

        Returns:
            List of dicts with name, backend, open, n_keys, path, kind.
        """
        names: Iterable[str]
        if name is None:
            names = sorted(self._specs)
        else:
            names = [name]
        rows: List[Dict[str, Any]] = []
        for key in names:
            spec = self._specs.get(key)
            if spec is None:
                raise KeyError(f"No CacheSpec for {key!r}")
            opened = key in self._shared
            cache = self._shared.get(key)
            path: Optional[str] = None
            n_keys: Optional[int] = None
            if cache is not None:
                n_keys = len(cache)
                directory = getattr(cache, "dir", None)
                if directory is not None:
                    path = str(directory)
            elif spec.backend is CacheBackend.DISK:
                path = str(spec.resolved_location() / spec.resolved_fname())
            rows.append(
                {
                    "name": key,
                    "kind": "shared",
                    "backend": spec.backend.value,
                    "open": opened,
                    "n_keys": n_keys,
                    "path": path,
                    "clear_on_exit": spec.clear_on_exit,
                }
            )
        if include_created:
            for created_name, created_cache in self._created:
                if name is not None and created_name != name:
                    continue
                spec = self._specs.get(created_name)
                backend = spec.backend.value if spec is not None else "unknown"
                rows.append(
                    {
                        "name": created_name,
                        "kind": "created",
                        "backend": backend,
                        "open": True,
                        "n_keys": len(created_cache),
                        "path": str(getattr(created_cache, "dir", None) or ""),
                        "clear_on_exit": (spec.clear_on_exit if spec is not None else False),
                    }
                )
        return rows

    def run_cache_spec(self, name: str) -> CacheSpec:
        """Return the recipe used for isolated BMD run caches.

        Args:
            name: One of ``equity_close``, ``equity_split``, ``option_close``,
                ``at_time``.

        Returns:
            Registered ``CacheSpec``.

        Raises:
            KeyError: When ``name`` is not a run-cache recipe.
        """
        if name not in _RUN_CACHE_SPECS and name not in self._specs:
            raise KeyError(f"No run-cache CacheSpec for {name!r}")
        return self._specs[name]

    def keys(self, name: str) -> List[Any]:
        """List keys in the shared cache for ``name``.

        Args:
            name: Registered cache name.

        Returns:
            List of keys (opens the cache if needed).
        """
        return list(self.get(name).keys())

    def peek(self, name: str, key: Any, default: Any = None) -> Any:
        """Read one entry from the shared cache without requiring ``in``.

        Args:
            name: Registered cache name.
            key: Entry key.
            default: Returned when missing.

        Returns:
            Stored value or ``default``.
        """
        cache = self.get(name)
        if hasattr(cache, "get"):
            return cache.get(key, default)
        try:
            return cache[key]
        except KeyError:
            return default

    def list_names(self) -> List[str]:
        """Return sorted registered cache names."""
        return sorted(self._specs)


_REGISTRY = CacheRegistry()


def get_registry() -> CacheRegistry:
    """Return the process-wide event_driven cache registry.

    Returns:
        The shared ``CacheRegistry`` singleton.
    """
    return _REGISTRY
