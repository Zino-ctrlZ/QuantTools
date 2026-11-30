"""Integer regime label enums for registered classifiers.

State ``-1`` is always ``NAN`` (missing / reset). Non-zero members are ordered
along the continuous feature axis (low values → low state numbers), matching
``classify_regime`` / ``searchsorted``. Positive states start at ``1``.

All regime enums inherit ``DisplayIntEnum`` so notebooks print member names
while still comparing equal to ints.
"""

from __future__ import annotations

from enum import IntEnum


class DisplayIntEnum(IntEnum):
    """``IntEnum`` that stringifies to the member name for notebook display.

    Pandas / ``print`` often show plain ``IntEnum`` values as integers. Override
    ``__str__`` / ``__repr__`` so labeled Series render as names while
    ``series == Regime.MEMBER`` and ``int(member)`` keep working.
    """

    def __str__(self) -> str:
        """Return the member name (for example ``NORMAL_CONTANGO``)."""
        return self.name

    def __repr__(self) -> str:
        """Return ``ClassName.MEMBER`` for unambiguous debug output."""
        return f"{type(self).__name__}.{self.name}"


class VixTermStructureRegime(DisplayIntEnum):
    """Regimes for ``vix_vs_vix3m`` (VIX / VIX3M - 1)."""

    NAN = -1
    STEEP_CONTANGO = 1
    NORMAL_CONTANGO = 2
    MILD_CONTANGO = 3
    MILD_BACKWARDATION = 4
    STRONG_BACKWARDATION = 5
    EXTREME_BACKWARDATION = 6


class DrawdownFromHighRegime(DisplayIntEnum):
    """Regimes for signed drawdown-from-high features.

    Continuous values are in ``(-inf, 0]``. Low states are deeper drawdowns;
    high states are near the rolling high.
    """

    NAN = -1
    EXTREME_DRAWDOWN = 1
    SEVERE_DRAWDOWN = 2
    DEEP_DRAWDOWN = 3
    CORRECTION = 4
    PULLBACK = 5
    NEAR_HIGHS = 6


class VixLevelRegime(DisplayIntEnum):
    """Regimes for absolute ``vix_level`` (v2, six states)."""

    NAN = -1
    SUPPRESSED = 1
    LOW = 2
    NORMAL = 3
    ELEVATED = 4
    EXTREME = 5
    CRASH = 6


class RelativeVolumeRegime(DisplayIntEnum):
    """Regimes for ``relative_volume_20d`` / ``spy_relative_volume_20d``."""

    NAN = -1
    VERY_LOW = 1
    LOW = 2
    NORMAL = 3
    ELEVATED = 4
    HIGH = 5
    EXTREME = 6


class RangePositionRegime(DisplayIntEnum):
    """Regimes for ``range_position_20d`` / ``spy_range_position_20d``."""

    NAN = -1
    NEAR_RANGE_LOW = 1
    LOWER_RANGE = 2
    MID_RANGE = 3
    UPPER_RANGE = 4
    NEAR_RANGE_HIGH = 5


class VolatilityPercentileRegime(DisplayIntEnum):
    """Regimes for 252d volatility percentile features."""

    NAN = -1
    SUPPRESSED = 1
    LOW = 2
    NORMAL = 3
    ELEVATED = 4
    EXTREME = 5


class DownsidePersistenceRegime(DisplayIntEnum):
    """Regimes for ``downside_persistence_126d`` / spy twin."""

    NAN = -1
    REVERSAL = 1
    NEUTRAL = 2
    CONTINUATION = 3


class DownsideFrequencyRegime(DisplayIntEnum):
    """Regimes for ``down_day_frac_10d`` / spy twin."""

    NAN = -1
    MINIMAL_SELLING = 1
    LOW_SELLING = 2
    BALANCED = 3
    ELEVATED_SELLING = 4
    HEAVY_SELLING = 5


class RelativeMomentumRegime(DisplayIntEnum):
    """Regimes for vol-adjusted relative momentum features."""

    NAN = -1
    STRONG_UNDERPERFORMANCE = 1
    UNDERPERFORMANCE = 2
    NEUTRAL = 3
    OUTPERFORMANCE = 4
    STRONG_OUTPERFORMANCE = 5


class AbsoluteMomentumRegime(DisplayIntEnum):
    """Regimes for vol-adjusted absolute return features."""

    NAN = -1
    STRONG_BEARISH = 1
    BEARISH = 2
    NEUTRAL = 3
    BULLISH = 4
    STRONG_BULLISH = 5


class SmaDistanceRegime(DisplayIntEnum):
    """Regimes for vol-adjusted close-vs-SMA features."""

    NAN = -1
    STRONGLY_BELOW_TREND = 1
    BELOW_TREND = 2
    NEAR_TREND = 3
    ABOVE_TREND = 4
    STRONGLY_ABOVE_TREND = 5


class ZscoreRegime(DisplayIntEnum):
    """Regimes for ratio z-score features."""

    NAN = -1
    EXTREME_NEGATIVE = 1
    NEGATIVE = 2
    NEUTRAL = 3
    POSITIVE = 4
    EXTREME_POSITIVE = 5


class RealizedVolRatioRegime(DisplayIntEnum):
    """Regimes for ``vol_ratio_20d_vs_126d``.

    Positive states are 1-based to match ``classify_regime`` (research notebook
    used 0-based non-NAN codes).
    """

    NAN = -1
    COMPRESSED = 1
    NORMAL = 2
    EXPANDING = 3
    EXTREME = 4


class ImpliedRealizedVolRatioRegime(DisplayIntEnum):
    """Regimes for ``vix_spy_rvol_20_ratio`` (IV / realized vol).

    Positive states are 1-based to match ``classify_regime``.
    """

    NAN = -1
    DISCOUNT = 1
    PARITY = 2
    PREMIUM = 3
    RICH_PREMIUM = 4


class EfficiencyRatioRegime(DisplayIntEnum):
    """Regimes for Kaufman efficiency ratio features."""

    NAN = -1
    CHOPPY = 1
    TRANSITIONAL = 2
    DIRECTIONAL = 3


class AdxRegime(DisplayIntEnum):
    """Regimes for ``adx_20d``."""

    NAN = -1
    WEAK = 1
    DEVELOPING = 2
    STRONG = 3
    VERY_STRONG = 4
    EXTREME = 5


class TrueFalseRegime(DisplayIntEnum):
    """Regimes for boolean 0/1 features such as ``above_sma_200``.

    Continuous inputs are expected as integers ``0`` / ``1``. The single cut
    at ``0.5`` maps ``0 → FALSE`` and ``1 → TRUE``.
    """

    NAN = -1
    FALSE = 1
    TRUE = 2
