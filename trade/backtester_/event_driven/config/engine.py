"""Top-level run settings for ``EventDrivenBacktest``.

Step 1 kept capital on ``EngineConfig``. Step 2 acceptance tests need percent
sizing, costs, and signal flags on the same object so the intended API is
callable before those behaviours are fully wired. Step 8 adds product sleeve
and options scoring so compose can build ``RiskManager`` / ``OrderPicker``
without a hand-built picker.

Core Classes:
    EngineConfig: Frozen run settings (cash, sizing, costs, product, scoring).
"""

from __future__ import annotations

from typing import Optional, Union

from pydantic import ConfigDict, Field

from trade.backtester_.event_driven.config.base import FrozenBaseConfig, pydantic_dataclass
from trade.backtester_.event_driven.config.scoring import ScoringConfigs
from trade.backtester_.event_driven.enums import (
    EquityPriceSeries,
    ErrorPolicy,
    MissingMarkPolicy,
    OptionUsePrice,
    Product,
    require_supported_equity_price_series,
)
from trade.backtester_.simulator.core import BuyingPowerPolicy


@pydantic_dataclass(config=ConfigDict(arbitrary_types_allowed=True), kw_only=True)
class EngineConfig(FrozenBaseConfig):
    """Run settings for ``EventDrivenBacktest``.

    Pass exactly one of ``trade_size`` or ``percent_of_capital``.

    Attributes:
        initial_cash: Starting capital (must be positive).
        trade_size: Fixed dollar size per open, or None when using percent.
        percent_of_capital: Fraction of equity per open, or None when fixed size.
        min_cash: Cash that must remain after a long open; None = no floor.
        buying_power_policy: Skip or scale opens that breach limits.
        commission_pct: Fraction of fill notional charged as commission (stock).
        slippage_pct: Fraction of fill notional charged as slippage cost (stock).
        option_commission_per_leg: Flat dollars per contract per option leg.
        product: Default open sleeve stamped onto each ``OrderRequest``.
        scoring: Options scoring knobs for the default options ``OrderPicker``.
        fallback_to_stock: Retry failed options picks once as stock.
        start_date: Optional first trade date (string or timestamp).
        validate_events: When True, validate events when they are scheduled.
        run_name: Optional session tag (from ``BaseConfig``).
    """

    initial_cash: float = Field(description="Starting capital in dollars. Must be positive.")
    trade_size: Optional[float] = Field(
        default=None,
        description="Fixed dollar size per open. Mutually exclusive with percent_of_capital.",
    )
    percent_of_capital: Optional[float] = Field(
        default=None,
        description="Open size as a fraction of equity. Mutually exclusive with trade_size.",
    )
    min_cash: Optional[float] = Field(
        default=0.0,
        description="Cash that must remain after a long open. None means no floor.",
    )
    buying_power_policy: BuyingPowerPolicy = Field(
        default=BuyingPowerPolicy.SKIP,
        description="Skip or scale opens that breach cash or leverage limits.",
    )
    commission_pct: float = Field(
        default=0.0,
        description="Stock commission as a fraction of fill notional. Must be >= 0.",
    )
    slippage_pct: float = Field(
        default=0.0,
        description="Stock slippage as a fraction of fill notional. Must be >= 0.",
    )
    option_commission_per_leg: float = Field(
        default=0.65,
        description=(
            "Option commission in dollars per contract per leg. Slippage is 0 "
            "on the initial options path. Must be >= 0."
        ),
    )
    product: Product = Field(
        default=Product.STOCK,
        description=(
            "Default open sleeve for RiskManager. STOCK builds a stock OrderPicker; "
            "OPTIONS builds a scoring OrderPicker over the run calendar using scoring."
        ),
    )
    scoring: ScoringConfigs = Field(
        default_factory=ScoringConfigs,
        description=(
            "Options chain scoring knobs. Used when product is OPTIONS (or when a "
            "custom picker is not supplied). Nested fields stay mutable; the "
            "picker deep-copies per request."
        ),
    )
    fallback_to_stock: bool = Field(
        default=False,
        description=(
            "When True, a failed options pick retries once as stock after "
            "on_failed_order cogs run."
        ),
    )
    start_date: Optional[Union[str, object]] = Field(
        default=None,
        description="Optional first trade date; None uses the strategies' earliest start.",
    )
    validate_events: bool = Field(
        default=False,
        description="When True, run type checks when events are scheduled.",
    )
    wipeout_floor: float = Field(
        default=0.0,
        description="If equity falls to this level or below, close everything and stop.",
    )
    error_policy: ErrorPolicy = Field(
        default=ErrorPolicy.STOP,
        description="Stop and re-raise on actor error (default) or log and continue.",
    )
    missing_mark_policy: MissingMarkPolicy = Field(
        default=MissingMarkPolicy.CARRY_FORWARD,
        description="Carry last mark forward with a warning (default) or raise when a held key has no bar.",
    )
    equity_price_series: EquityPriceSeries = Field(
        default=EquityPriceSeries.SPOT,
        description=(
            "Equity close series for fills and marks. Default spot (continuous "
            "across ordinary splits with current auto-adjusted closes). "
            "chain_spot raises until stock corporate events are implemented. "
            "Frozen after construction — reassignment raises; build a new "
            "EngineConfig instead."
        ),
    )
    option_use_price: OptionUsePrice = Field(
        default=OptionUsePrice.MIDPOINT,
        description=(
            "Option quote field for fills and marks (midpoint, close, bid, or "
            "ask). Default midpoint matches legacy OptionPriceConfig. Passed "
            "to BacktestMarketData, which stamps it on the default option source."
        ),
    )

    def __post_init__(self) -> None:
        """Reject invalid capital and cost settings.

        Raises:
            ValueError: If sizing, capital, or cost fields are invalid.
            NotImplementedError: If ``equity_price_series`` is ``chain_spot``.
        """
        super().__post_init__()
        if self.initial_cash <= 0:
            raise ValueError("initial_cash must be positive")
        if (self.trade_size is None) == (self.percent_of_capital is None):
            raise ValueError("Provide exactly one of trade_size or percent_of_capital")
        if self.trade_size is not None and self.trade_size <= 0:
            raise ValueError("trade_size must be positive")
        if self.percent_of_capital is not None and not 0 < float(self.percent_of_capital) <= 1:
            raise ValueError("percent_of_capital must be in (0, 1]")
        if self.commission_pct < 0 or self.slippage_pct < 0:
            raise ValueError("commission_pct and slippage_pct must be >= 0")
        if self.option_commission_per_leg < 0:
            raise ValueError("option_commission_per_leg must be >= 0")
        if self.min_cash is not None and self.min_cash < 0:
            raise ValueError("min_cash must be >= 0 when set")
        require_supported_equity_price_series(self.equity_price_series)
