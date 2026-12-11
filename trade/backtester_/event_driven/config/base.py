"""Shared base for event-driven config records.

Keeps the useful parts of ``EventDriven.configs.base`` and drops the heavy
bits: no WeakSet class registry, no external description tables, no display
helpers that print to stdout. Field meaning lives on ``Field(description=...)``.

Core Classes:
    BaseConfig: Mutable validated pydantic dataclass root.
    FrozenBaseConfig: Same, but attributes freeze after construction.

Core Functions:
    pydantic_dataclass: Typed wrapper around pydantic's dataclass decorator.
"""

from __future__ import annotations

from typing import Any, Callable, ClassVar

from pydantic import ConfigDict, Field
from pydantic.dataclasses import dataclass as _pydantic_dataclass
from typing_extensions import dataclass_transform

from trade.helpers.helper_types import DataclassAssignmentValidationMixin
from trade.helpers.Logging import setup_logger

logger = setup_logger(__name__)


@dataclass_transform()
def pydantic_dataclass(*args: Any, **kwargs: Any) -> Callable[..., Any]:
    """Typed wrapper for pydantic dataclasses (helps editors and type checkers)."""
    return _pydantic_dataclass(*args, **kwargs)


class ConfigAttributeError(AttributeError):
    """Raised when a config get/set names an unknown field."""


@pydantic_dataclass(config=ConfigDict(arbitrary_types_allowed=True), kw_only=True)
class BaseConfig(DataclassAssignmentValidationMixin):
    """Root for all event-driven config records.

    Subclasses are pydantic dataclasses with validated assignment. Optional
    ``run_name`` tags a session without affecting trading maths.
    """

    run_name: str = Field(default="", description="Optional name for this run or session.")

    def set(self, **kwargs: Any) -> None:
        """Set several known fields at once.

        Args:
            **kwargs: Field names and values that exist on this config.

        Raises:
            ConfigAttributeError: If any name is not a field on this class.
        """
        for key, value in kwargs.items():
            if not hasattr(self, key):
                raise ConfigAttributeError(
                    f"{type(self).__name__} has no attribute named {key!r}."
                )
            setattr(self, key, value)

    def get(self, key: str) -> Any:
        """Return one field by name.

        Args:
            key: Field name.

        Returns:
            The field value.

        Raises:
            ConfigAttributeError: If ``key`` is not a field on this class.
        """
        if not hasattr(self, key):
            raise ConfigAttributeError(f"{type(self).__name__} has no attribute named {key!r}.")
        return getattr(self, key)

    def as_dict(self) -> dict[str, Any]:
        """Return public fields as a plain dict (skips leading-underscore names)."""
        return {key: value for key, value in self.__dict__.items() if not key.startswith("_")}


@pydantic_dataclass(config=ConfigDict(arbitrary_types_allowed=True), kw_only=True)
class FrozenBaseConfig(BaseConfig):
    """Base config whose trading fields freeze after construction.

    ``run_name`` may still change so you can tag a copied instance. Everything
    else raises if reassigned — make a new instance instead.
    """

    _frozen: ClassVar[bool] = True

    def __setattr__(self, name: str, value: Any) -> None:
        """Block reassignment of trading fields after init."""
        allow = {"run_name", "_validation_ready"}
        if name not in allow and name in getattr(self, "__dict__", {}):
            raise AttributeError(
                f"Cannot modify frozen attribute {name!r} on {type(self).__name__}; "
                "create a new instance instead."
            )
        super().__setattr__(name, value)
