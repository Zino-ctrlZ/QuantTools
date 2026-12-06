"""Named historical market regime windows for research slicing and plots.

Holds a small calendar of selloff / crash / recovery / bear windows used by
feature research notebooks. These are analyst event labels, not the computed
feature themes (dollar regime, rolling asset regime, etc.).

Core Classes:
    MarketRegimeId: Stable slug identifiers for registered windows.
    MarketRegimeWindow: Frozen labeled inclusive date window with select/plot helpers.

Core Functions:
    get_market_regime: Look up one window by ``MarketRegimeId`` or slug string.
    list_market_regimes: Return all registered windows in definition order.

Usage:
    >>> from trade.datamanager.feature.regimes import MarketRegimeId, get_market_regime
    >>> crash = get_market_regime(MarketRegimeId.COVID_CRASH)
    >>> crash.label
    'COVID Crash'
    >>> crash.as_tuple()
    ('2020-02-01', '2020-03-31')
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import TYPE_CHECKING, Dict, Optional, Tuple, Union

import pandas as pd

from trade.helpers.helper import to_datetime

if TYPE_CHECKING:
    from matplotlib.axes import Axes

FrameLike = Union[pd.Series, pd.DataFrame]


class MarketRegimeId(str, Enum):
    """Stable identifiers for registered historical market regime windows.

    Members are ``str`` enums so they work as dict keys and compare equal to
    their slug strings (for example ``MarketRegimeId.COVID_CRASH == "covid_crash"``).
    """

    SELLOFF_2018 = "selloff_2018"
    COVID_CRASH = "covid_crash"
    COVID_RECOVERY = "covid_recovery"
    BEAR_2022 = "bear_2022"


def _coerce_regime_id(regime_id: Union[MarketRegimeId, str]) -> MarketRegimeId:
    """Normalize a caller id to ``MarketRegimeId``.

    Args:
        regime_id: Enum member or slug string such as ``covid_crash``.

    Returns:
        Matching ``MarketRegimeId``.

    Raises:
        KeyError: If ``regime_id`` is not a known slug.
    """
    if isinstance(regime_id, MarketRegimeId):
        return regime_id
    try:
        return MarketRegimeId(regime_id)
    except ValueError as exc:
        known = ", ".join(member.value for member in MarketRegimeId)
        raise KeyError(
            f"Unknown market regime {regime_id!r}; known: {known}"
        ) from exc


@dataclass(frozen=True, slots=True)
class MarketRegimeWindow:
    """Named inclusive historical market window for research slicing and plots.

    ``id`` is the stable registry key. ``label`` is the human-facing title for
    charts and notebook output. ``start`` / ``end`` are inclusive ``YYYY-MM-DD``
    calendar bounds.

    Attributes:
        id: Stable ``MarketRegimeId`` slug, for example ``MarketRegimeId.COVID_CRASH``.
        label: Display name, for example ``COVID Crash``.
        start: Inclusive window start as ``YYYY-MM-DD``.
        end: Inclusive window end as ``YYYY-MM-DD``.
    """

    id: MarketRegimeId
    label: str
    start: str
    end: str

    def as_tuple(self) -> Tuple[str, str]:
        """Return ``(start, end)`` for callers that still unpack date pairs.

        Returns:
            Inclusive start and end strings.
        """
        return (self.start, self.end)

    def contains(self, ts: Union[str, pd.Timestamp]) -> bool:
        """Return whether ``ts`` falls inside ``[start, end]`` inclusive.

        Args:
            ts: Timestamp or parseable date string.

        Returns:
            True when ``ts`` is inside this window.
        """
        t = to_datetime(ts)
        return to_datetime(self.start) <= t <= to_datetime(self.end)

    def mask(self, index: pd.DatetimeIndex) -> pd.Series:
        """Build a boolean mask over ``index`` for this window.

        Args:
            index: Datetime index to test against the inclusive bounds.

        Returns:
            Boolean Series aligned to ``index``.
        """
        start = to_datetime(self.start)
        end = to_datetime(self.end)
        return pd.Series((index >= start) & (index <= end), index=index)

    def select(self, data: FrameLike) -> FrameLike:
        """Return ``data`` restricted to this inclusive window.

        Uses label-based ``.loc[start:end]`` so datetime indexes stay inclusive
        on both ends the way notebook date slices usually expect.

        Args:
            data: Series or DataFrame with a datetime-like index (for example close).

        Returns:
            The same type as ``data``, sliced to this window.
        """
        return data.loc[to_datetime(self.start) : to_datetime(self.end)]

    def plot(
        self,
        data: FrameLike,
        ax: Optional[Axes] = None,
        *,
        title: Optional[str] = None,
        **kwargs,
    ) -> Axes:
        """Plot ``select(data)``; default title is ``label``.

        Matplotlib is imported inside the method so importing this module does
        not pull pyplot. Drawing always uses the matplotlib pandas backend so a
        process-wide Plotly (or other) ``plotting.backend`` cannot reject the
        ``ax`` argument. Extra ``kwargs`` are forwarded to pandas plot.

        Args:
            data: Series or DataFrame to slice and plot.
            ax: Optional existing axes; created when omitted.
            title: Override plot title; defaults to ``label``.
            **kwargs: Passed through to pandas matplotlib plot.

        Returns:
            Matplotlib axes with the windowed series drawn.
        """
        import matplotlib.pyplot as plt

        sliced = self.select(data)
        if ax is None:
            _, ax = plt.subplots()
        ## Force matplotlib: notebooks often set pandas plotting.backend to plotly,
        ## and plotly's line() rejects the matplotlib ``ax`` kwarg.
        with pd.option_context("plotting.backend", "matplotlib"):
            sliced.plot(ax=ax, **kwargs)
        ax.set_title(self.label if title is None else title)
        return ax


MARKET_REGIME_WINDOWS: Dict[MarketRegimeId, MarketRegimeWindow] = {
    MarketRegimeId.SELLOFF_2018: MarketRegimeWindow(
        id=MarketRegimeId.SELLOFF_2018,
        label="2018 Selloff",
        start="2018-10-01",
        end="2018-12-31",
    ),
    MarketRegimeId.COVID_CRASH: MarketRegimeWindow(
        id=MarketRegimeId.COVID_CRASH,
        label="COVID Crash",
        start="2020-02-01",
        end="2020-03-31",
    ),
    MarketRegimeId.COVID_RECOVERY: MarketRegimeWindow(
        id=MarketRegimeId.COVID_RECOVERY,
        label="COVID Recovery",
        start="2020-04-01",
        end="2020-08-31",
    ),
    MarketRegimeId.BEAR_2022: MarketRegimeWindow(
        id=MarketRegimeId.BEAR_2022,
        label="2022 Bear Market",
        start="2022-01-01",
        end="2022-10-31",
    ),
}


def get_market_regime(
    regime_id: Union[MarketRegimeId, str],
) -> MarketRegimeWindow:
    """Return one registered window by stable id.

    Args:
        regime_id: ``MarketRegimeId`` member or slug string such as ``covid_crash``.

    Returns:
        The matching ``MarketRegimeWindow``.

    Raises:
        KeyError: If ``regime_id`` is not registered.
    """
    key = _coerce_regime_id(regime_id)
    try:
        return MARKET_REGIME_WINDOWS[key]
    except KeyError as exc:
        known = ", ".join(member.value for member in MarketRegimeId)
        raise KeyError(
            f"Unknown market regime {regime_id!r}; known: {known}"
        ) from exc


def list_market_regimes() -> Tuple[MarketRegimeWindow, ...]:
    """Return all registered windows in definition order.

    Returns:
        Tuple of ``MarketRegimeWindow`` values.
    """
    return tuple(MARKET_REGIME_WINDOWS.values())
