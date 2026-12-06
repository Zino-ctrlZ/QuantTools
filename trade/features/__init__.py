"""Deprecated compatibility shim for ``trade.datamanager.feature``.

Prefer::

    from trade.datamanager.feature import FeatureDataManager

Deep imports such as ``trade.features.themes`` are no longer supported; use
``trade.datamanager.feature.themes`` (and similarly for other submodules).
This shim only re-exports the package public API so existing
``from trade.features import ...`` call sites keep working during migration.
"""

from __future__ import annotations

import warnings

warnings.warn(
    "trade.features is deprecated; import from trade.datamanager.feature instead",
    DeprecationWarning,
    stacklevel=2,
)

from trade.datamanager.feature import *  # noqa: F403
from trade.datamanager.feature import __all__ as __all__  # noqa: F401
