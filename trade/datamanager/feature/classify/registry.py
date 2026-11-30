"""Register and resolve helpers for feature classifiers.

``register_classifier`` mutates ``CLASSIFIER_SPECS`` in ``specs.py``. Frozen
rows live in ``definitions.py``. Default name resolution uses the BASE
feature packs intersected with registered classifiers so classifying
endpoints stay usable while coverage is still incomplete. An explicit
request for a feature without a classifier raises an informative ``KeyError``.
"""

from __future__ import annotations

from enum import IntEnum
from typing import Iterable, List, Optional, Type

import pandas as pd

from trade.datamanager.feature.classify.specs import CLASSIFIER_SPECS, ClassifierSpec
from trade.datamanager.feature.compute.specs import BASE_ASSET_FEATURE_SET, BASE_MARKET_FEATURE_SET
from trade.helpers.Logging import setup_logger

logger = setup_logger(__name__)


def register_classifier(spec: ClassifierSpec) -> ClassifierSpec:
    """Insert ``spec`` into ``CLASSIFIER_SPECS`` and return it.

    Args:
        spec: Frozen classifier row.

    Returns:
        The same ``spec`` (for chaining at module level).

    Raises:
        ValueError: Duplicate ``source_feature`` or enum / boundary mismatch.
    """
    if spec.source_feature in CLASSIFIER_SPECS:
        raise ValueError(
            f"Duplicate classifier for source_feature={spec.source_feature!r}"
        )
    expected = {-1} | set(range(1, spec.n_states + 1))
    actual = {int(member) for member in spec.states}
    if actual != expected:
        raise ValueError(
            f"Classifier {spec.source_feature!r}: states values {sorted(actual)} "
            f"must equal {{-1}} ∪ {{1..{spec.n_states}}}"
        )
    if int(spec.states.NAN) != -1:  # type: ignore[attr-defined]
        raise ValueError(
            f"Classifier {spec.source_feature!r}: states.NAN must be -1"
        )
    CLASSIFIER_SPECS[spec.source_feature] = spec
    logger.debug(
        "register_classifier source=%s formula_id=%s n_states=%s",
        spec.source_feature,
        spec.formula_id,
        spec.n_states,
    )
    return spec


def get_classifier(source_feature: str) -> ClassifierSpec:
    """Return the classifier for a continuous feature name.

    Args:
        source_feature: Continuous catalog feature name.

    Returns:
        Matching ``ClassifierSpec``.

    Raises:
        KeyError: When no classifier is registered. The message lists known
            names and any BASE pack gaps.
    """
    spec = CLASSIFIER_SPECS.get(source_feature)
    if spec is not None:
        return spec
    registered = ", ".join(sorted(CLASSIFIER_SPECS)) or "(none)"
    missing_base = missing_base_classifiers()
    missing_hint = (
        f" Base pack features still missing classifiers: {', '.join(missing_base)}."
        if missing_base
        else ""
    )
    raise KeyError(
        f"No classifier for feature {source_feature!r}. "
        f"Registered classifiers: {registered}.{missing_hint}"
    )


def list_classifiers() -> List[str]:
    """Return sorted continuous feature names that have a classifier."""
    return sorted(CLASSIFIER_SPECS)


def missing_base_classifiers() -> List[str]:
    """Return BASE pack feature names that still lack a classifier.

    Useful while coverage is incomplete; later this list can feed a hard
    import-time ``validate_classifiers()`` gate.

    Returns:
        Sorted unique names from ``BASE_ASSET`` / ``BASE_MARKET`` with no spec.
    """
    base = list(dict.fromkeys(BASE_ASSET_FEATURE_SET + BASE_MARKET_FEATURE_SET))
    return sorted(name for name in base if name not in CLASSIFIER_SPECS)


def resolve_classifying_features(
    features: Optional[Iterable[str]] = None,
    *,
    pack: str = "base_market",
) -> List[str]:
    """Resolve continuous feature names for a classifying endpoint.

    When ``features`` is ``None``, return registered classifiers that sit in
    the requested BASE pack (intersection). That keeps defaults useful while
    not every BASE feature has a classifier yet. An explicit list must be
    non-empty; each name must have a registered classifier.

    Args:
        features: Explicit continuous feature names, or ``None`` for the
            pack ∩ registered default.
        pack: ``base_market``, ``base_asset``, or ``base_all`` (asset ∪ market).

    Returns:
        Ordered unique continuous feature names (not ``*_regime`` keys).

    Raises:
        ValueError: Unknown ``pack``, empty explicit list, or empty default
            intersection.
        KeyError: Explicit name with no classifier (via ``get_classifier``).
    """
    if pack == "base_market":
        universe = list(BASE_MARKET_FEATURE_SET)
    elif pack == "base_asset":
        universe = list(BASE_ASSET_FEATURE_SET)
    elif pack == "base_all":
        universe = list(
            dict.fromkeys(BASE_ASSET_FEATURE_SET + BASE_MARKET_FEATURE_SET)
        )
    else:
        raise ValueError(
            f"Unknown classifying pack {pack!r}; "
            "use 'base_market', 'base_asset', or 'base_all'"
        )

    if features is None:
        names = [name for name in universe if name in CLASSIFIER_SPECS]
        if not names:
            raise ValueError(
                f"No registered classifiers in pack={pack!r}. "
                f"Missing base classifiers: {', '.join(missing_base_classifiers())}"
            )
        logger.info(
            "resolve_classifying_features pack=%s default_n=%s registered_n=%s",
            pack,
            len(names),
            len(CLASSIFIER_SPECS),
        )
        return names

    names = list(features)
    if not names:
        raise ValueError(
            "features must be non-empty, or omit it for the pack default"
        )
    out: List[str] = []
    seen = set()
    for name in names:
        if name in seen:
            continue
        get_classifier(name)  ## raises informative KeyError if missing
        out.append(name)
        seen.add(name)
    return out


def regime_series_as_labels(
    series: pd.Series,
    states: Type[IntEnum],
) -> pd.Series:
    """Map integer regime codes to ``DisplayIntEnum`` members.

    Members compare equal to ints (``series == Regime.X`` works on both the
    default int Series and a labeled Series). ``DisplayIntEnum.__str__`` /
    ``__repr__`` print the member name so notebooks show labels instead of
    raw integers.

    Args:
        series: Integer regime Series (``-1`` = NAN).
        states: ``DisplayIntEnum`` type registered on the classifier.

    Returns:
        Object-dtype Series of ``states`` members aligned to ``series``.
    """

    def _one(value: object) -> IntEnum:
        try:
            code = int(value)  # type: ignore[arg-type]
        except (TypeError, ValueError):
            return states.NAN  # type: ignore[attr-defined, return-value]
        try:
            return states(code)
        except ValueError:
            return states.NAN  # type: ignore[attr-defined, return-value]

    return pd.Series(
        [_one(value) for value in series.to_numpy()],
        index=series.index,
        name=series.name,
        dtype=object,
    )
