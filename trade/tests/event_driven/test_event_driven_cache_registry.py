"""event_driven data.cache registry: shared get, create, describe."""

from __future__ import annotations

from trade.backtester_.event_driven.data.cache import (
    POSITION_DATA,
    PROCESSED_OPTION_DATA,
    CacheBackend,
    CacheRegistry,
    CacheSpec,
    MemoryCache,
    get_registry,
)


def test_get_returns_same_shared_reference() -> None:
    """Registry.get(name) is identity-stable for the shared slot."""
    registry = CacheRegistry()
    ## Use memory defaults for a private registry so tests stay off disk.
    registry.register(
        CacheSpec(name=PROCESSED_OPTION_DATA, backend=CacheBackend.MEMORY),
        replace=True,
    )
    a = registry.get(PROCESSED_OPTION_DATA)
    b = registry.get(PROCESSED_OPTION_DATA)
    assert a is b
    a["X"] = 1
    assert b["X"] == 1


def test_create_is_isolated_from_get() -> None:
    """create builds a new instance; get still returns the shared one."""
    registry = CacheRegistry()
    registry.register(
        CacheSpec(name=POSITION_DATA, backend=CacheBackend.MEMORY),
        replace=True,
    )
    shared = registry.get(POSITION_DATA)
    shared["pkg"] = "shared"
    isolated = registry.create(
        CacheSpec(name=POSITION_DATA, backend=CacheBackend.MEMORY)
    )
    assert isolated is not shared
    assert "pkg" not in isolated
    isolated["pkg"] = "only-here"
    assert shared["pkg"] == "shared"


def test_describe_and_peek() -> None:
    """describe / peek expose the same store an operator would inspect."""
    registry = CacheRegistry()
    registry.register(
        CacheSpec(name="scratch", backend=CacheBackend.MEMORY),
        replace=True,
    )
    cache = registry.get("scratch")
    cache["k"] = {"rows": 2}
    rows = registry.describe("scratch")
    assert rows[0]["name"] == "scratch"
    assert rows[0]["backend"] == "memory"
    assert rows[0]["open"] is True
    assert rows[0]["n_keys"] == 1
    assert registry.peek("scratch", "k") == {"rows": 2}
    assert registry.peek("scratch", "missing", default=None) is None


def test_process_registry_singleton() -> None:
    """get_registry returns one process-wide registry."""
    assert get_registry() is get_registry()


def test_memory_cache_mapping_api() -> None:
    """MemoryCache supports basic mapping operations."""
    cache = MemoryCache(name="t")
    cache["a"] = 1
    assert "a" in cache
    assert len(cache) == 1
    assert list(cache.keys()) == ["a"]
    cache.clear()
    assert len(cache) == 0


def test_create_by_name_is_tracked() -> None:
    """create(name=...) builds isolated caches visible in describe(include_created)."""
    registry = CacheRegistry()
    a = registry.create(name="equity_close")
    b = registry.create(name="equity_close")
    assert a is not b
    a["k"] = 1
    assert "k" not in b
    created = registry.describe(include_created=True)
    kinds = [row["kind"] for row in created if row["name"] == "equity_close"]
    assert "created" in kinds


def test_disk_cache_defaults_under_gen_cache_path(monkeypatch, tmp_path) -> None:
    """Default disk cache root lives under GEN_CACHE_PATH/event_driven."""
    monkeypatch.setenv("GEN_CACHE_PATH", str(tmp_path))
    spec = CacheSpec(name=PROCESSED_OPTION_DATA, backend=CacheBackend.DISK)
    assert spec.resolved_location() == tmp_path / "event_driven"
