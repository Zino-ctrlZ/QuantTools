"""ClassifierSpec and the in-process ``CLASSIFIER_SPECS`` registry dict.

``CLASSIFIER_SPECS`` is keyed by continuous source feature name. Rows are
inserted only via ``register_classifier`` in ``registry.py`` (mutate in
place; do not rebind this name). Frozen classifier definitions live in
``definitions.py``.

One ``formula_id`` is enough for cache invalidation:

    Bump ``formula_id`` when the meaning of the stored integers changes
    (boundaries, hysteresis, or int↔state mapping). Skip the bump when you
    only rename enum member labels for display.

Comment density: domain policy.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum
from typing import Dict, Tuple, Type


@dataclass(frozen=True, slots=True)
class ClassifierSpec:
    """One continuous feature → integer regime mapping.

    Attributes:
        source_feature: Continuous catalog feature name (lookup key).
        boundaries: Strictly ascending cut points for ``classify_regime``.
        hysteresis: Nonnegative band that must clear before a state change.
        states: ``DisplayIntEnum`` (``IntEnum``) with ``NAN = -1`` and
            members ``1 .. n_states``.
        formula_id: Cache-bust label. Bump when the meaning of the stored
            integers changes (boundaries, hysteresis, or int↔state mapping).
            Skip the bump when you only rename enum member labels for display.
    """

    source_feature: str
    boundaries: Tuple[float, ...]
    hysteresis: float
    states: Type[IntEnum]
    formula_id: str

    @property
    def regime_name(self) -> str:
        """Public Series key written into ``FeatureResult``."""
        return f"{self.source_feature}_regime"

    @property
    def n_states(self) -> int:
        """Count of non-zero regime states (excludes ``NAN``)."""
        return len(self.boundaries) + 1


## Populated by ``register_classifier`` when ``definitions`` is imported.
## Do not rebind this name elsewhere — mutate in place only.
CLASSIFIER_SPECS: Dict[str, ClassifierSpec] = {}
