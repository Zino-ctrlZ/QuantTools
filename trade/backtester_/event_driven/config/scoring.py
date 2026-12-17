"""Options scoring knobs for the event-driven order picker.

Twin of ``EventDriven.configs.core.ScoringConfigs``. Same field names, defaults,
and DTE-tolerance validation; no WeakSet registry or description hierarchy.
Lives next to ``EngineConfig`` so run settings and scoring knobs share one
config package. The picker deep-copies one instance per request and overwrites
``mid_upper_limit`` from the request budget, so callers can share a single
config safely.

Core Classes:
    ScoringConfigs: Filter bounds, pairing strategy, and per-factor score targets.

Usage:
    >>> cfg = ScoringConfigs(strategy="naked", target_dte=60, dte_tolerance=30)
    >>> cfg.mid_upper_limit = 7.5
"""

from __future__ import annotations

from typing import Literal, Optional

from pydantic import ConfigDict, Field

from trade.backtester_.event_driven.config.base import BaseConfig, pydantic_dataclass


@pydantic_dataclass(config=ConfigDict(arbitrary_types_allowed=True), kw_only=True)
class ScoringConfigs(BaseConfig):
    """Chain filter bounds, structure choice, and scorer targets.

    Field groups mirror the scoring pipeline: chain filters (moneyness and DTE
    window), pairing (``strategy`` / ``spread_ticks`` / mid band / width cap),
    and the six Gaussian-style scores (moneyness, DTE, mid, percent spread,
    open interest, theta burden). Assignment is type-checked after init.

    DTE window rule: pass ``dte_tolerance`` (symmetric) **or** both
    ``above_dte_tolerance`` and ``below_dte_tolerance`` — never a mix.

    Attributes:
        tilt_strength: Score multiplier bump for the preferred side of a target.
        spread_ticks: Strike steps between vertical legs.
        structure_direction: ``long`` buys the structure; ``short`` sells it.
        strategy: ``vertical`` spread or ``naked`` single leg.
        hybrid_strategy_enabled: Retry once with the other strategy on a miss.
        m_target: Moneyness the scorer centres on.
        min_moneyness: Chain filter lower moneyness bound (inclusive).
        max_moneyness: Chain filter upper moneyness bound (inclusive).
        m_sigma: Width of the log-moneyness score.
        m_tilt: Which side of ATM the moneyness score prefers.
        target_dte: Centre of the DTE filter window and DTE score.
        dte_tolerance: Symmetric DTE window half-width.
        above_dte_tolerance: Days allowed above ``target_dte`` (asymmetric).
        below_dte_tolerance: Days allowed below ``target_dte`` (asymmetric).
        dte_sigma: Width of the DTE score in days.
        dte_tilt: Whether the DTE score prefers shorter or longer expiries.
        mid_min: Lower edge of the full-score mid band.
        mid_max: Upper edge of the full-score mid band.
        mid_upper_limit: Hard cap on structure mid (overwritten per request).
        mid_lower_limit: Hard floor on structure mid.
        mid_sigma: Decay width outside the mid band.
        pct_spread_max: Hard cap on bid/ask width as a fraction of mid.
        target_spread_pct: Width that still earns a full spread score.
        pct_spread_sigma: Decay width above ``target_spread_pct``.
        oi_target: Open interest that earns a full OI score.
        theta_burden_max: |theta| / mid that still earns a full theta score.
        theta_burden_sigma: Decay width above ``theta_burden_max``.
    """

    tilt_strength: float = Field(default=0.2, description="Score tilt multiplier.")
    spread_ticks: int = Field(default=2, description="Strike steps between vertical legs.")
    structure_direction: Literal["long", "short"] = Field(
        default="long",
        description="Whether the structure is bought or sold.",
    )
    strategy: Literal["vertical", "naked"] = Field(
        default="vertical",
        description="Primary structure: vertical spread or naked single leg.",
    )
    hybrid_strategy_enabled: bool = Field(
        default=False,
        description="Retry once with the other strategy on a miss.",
    )

    ## --- moneyness ---
    m_target: float = Field(default=0.8, description="Moneyness the scorer centres on.")
    min_moneyness: float = Field(default=0.45, description="Chain filter lower moneyness.")
    max_moneyness: float = Field(default=1.05, description="Chain filter upper moneyness.")
    m_sigma: float = Field(default=0.2, description="Width of the log-moneyness score.")
    m_tilt: Literal["otm", "itm", "atm"] = Field(
        default="otm",
        description="Preferred side of ATM for the moneyness score.",
    )

    ## --- DTE (calendar days) ---
    target_dte: int = Field(default=200, description="Centre of the DTE filter and score.")
    dte_tolerance: Optional[int] = Field(
        default=100,
        description="Symmetric DTE window half-width; mutually exclusive with asymmetric bounds.",
    )
    above_dte_tolerance: Optional[int] = Field(
        default=None,
        description="Days allowed above target_dte when dte_tolerance is None.",
    )
    below_dte_tolerance: Optional[int] = Field(
        default=None,
        description="Days allowed below target_dte when dte_tolerance is None.",
    )
    dte_sigma: float = Field(default=10, description="Width of the DTE score in days.")
    dte_tilt: Literal["flat", "short", "long"] = Field(
        default="short",
        description="Whether the DTE score prefers shorter or longer expiries.",
    )

    ## --- mid price (per-share premium units) ---
    mid_min: float = Field(default=0.5, description="Lower edge of the full-score mid band.")
    mid_max: float = Field(default=3.0, description="Upper edge of the full-score mid band.")
    mid_upper_limit: float = Field(
        default=5,
        description="Hard mid cap; overwritten per request from budget / 100.",
    )
    mid_lower_limit: float = Field(default=0.25, description="Hard floor on structure mid.")
    mid_sigma: float = Field(default=0.25, description="Decay width outside the mid band.")

    ## --- bid/ask width ---
    pct_spread_max: float = Field(
        default=1.0,
        description="Hard cap on bid/ask width as a fraction of mid.",
    )
    target_spread_pct: float = Field(
        default=0.2,
        description="Width that still earns a full spread score.",
    )
    pct_spread_sigma: float = Field(
        default=0.10,
        description="Decay width above target_spread_pct.",
    )

    ## --- open interest ---
    oi_target: int = Field(default=1000, description="Open interest that earns a full OI score.")

    ## --- theta burden ---
    theta_burden_max: float = Field(
        default=0.03,
        description="|theta| / mid that still earns a full theta score.",
    )
    theta_burden_sigma: float = Field(
        default=0.02,
        description="Decay width above theta_burden_max.",
    )

    def __post_init__(self) -> None:
        """Type-check fields and enforce the one-way DTE tolerance rule.

        Raises:
            ValueError: Symmetric and asymmetric tolerances are mixed, or the
                symmetric value is None without both asymmetric bounds.
        """
        super().__post_init__()
        if self.dte_tolerance is not None:
            if self.above_dte_tolerance is not None or self.below_dte_tolerance is not None:
                raise ValueError(
                    "dte_tolerance and above_dte_tolerance/below_dte_tolerance cannot be provided together."
                )
        elif self.above_dte_tolerance is None or self.below_dte_tolerance is None:
            raise ValueError(
                "dte_tolerance is None, so both above_dte_tolerance and below_dte_tolerance must be provided."
            )
