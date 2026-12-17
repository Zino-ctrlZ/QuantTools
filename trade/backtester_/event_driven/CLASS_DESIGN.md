# `event_driven` — Class Design

> Living, high-level class plan for `trade/backtester_/event_driven/`.
> Last updated: 2026-12-11 · Status: stock foundation in progress. Steps 7–9 specify the planned options build. See `LIVE_EXTENSION.md` for future live seams.
>
> Companion: detailed redesign notes in [`PLAN.md`](PLAN.md). Step-by-step build: [`audits/2026-12-04/event-driven-build-2026-12-04/fix-checklist.md`](../../../audits/2026-12-04/event-driven-build-2026-12-04/fix-checklist.md).
> The [Steps 7–9 implementation contract](../../../audits/2026-12-04/event-driven-build-2026-12-04/fix-checklist.md#steps-79--implementation-contract-for-the-legacy-options-path) is the reference for option behavior and acceptance. This class map and `PLAN.md` use those same decisions.

This package is an **event-driven** backtester: a day is stages and events (signals, orders, fills, later corporate adjustments). It sits beside:

- **Live `EventDriven`** — options engine used by live trading. Runtime behaviour stays alone. Optional later: re-export shared types from `EventDriven.types` for old imports.
- **`Simulator`** — shared-cash stock day-loop engine. A **different** style. **Not replaced** by this package. Optional cross-checks on overlapping long-only stories are allowed for confidence.

`SystematicMultiAsset` is the only signal source. Stocks and options are supported by the design; Steps 7–9 deliver the options path.
Long-only: an option LONG thesis buys a call package and a SHORT thesis buys a put package. Both submit BUY orders and hold a long net-debit position.

---

## Settled choices

| Topic | Choice |
|---|---|
| Package path | `trade/backtester_/event_driven/` |
| Shared types | Live in this package. Optional later: `EventDriven.types` re-exports them for old imports |
| Direction | Long-only. Shorting any product fails. Long puts are fine |
| Fills | Ordinary options fill at the exact-session close with explicit per-leg commission and zero initial slippage. Step 9 forced exits may use a dated fallback mark. |
| Results | Subclass `SimulationResult` (`EventDrivenResult`) and add the new fields |
| Errors | Configurable: stop the run, or log and continue |
| Portfolio roles | `Portfolio` holds information; `PortfolioManager` only records changes |
| Portfolios per run | One |
| Option sizing | `OrderPicker` selects. `OptionProduct` sizes whole packages against approved dollars and any delta cap. `PortfolioManager` persists entry limits on the fill. |
| Position review | `PositionReviewer` → `PositionAnalyzerRule` → legacy `PositionAnalyzer.analyze()` with one review-only cog and the held lot's limits. |
| Review timing | Analyze after regular trades and fresh marks. Risk exits execute at the next valid engine session's close and bypass book approval. |
| Legacy sizers | Deferred to Step 11. Step 8 bypasses aggregate `RiskManager.get_order()` and `LimitsAndSizingCog`. |
| Corporate unsupported events | Step 9 closes at the most recent valid mark at or before the event and records its date and reason. |
| Type tooling | No mypy. **ruff** plus runtime validation mixins (`typeguard`) |
| Relation to Simulator | Different engine (event-driven). Not a replacement |
| Corporate date meaning and dividend cash timing | Decide later (evidence leans ex-date) |
| Data loading | A `BacktestMarketData` owns accounting closes for a run (default `spot`; `chain_spot` blocked until stock corporate events). Signal bars come from `load_strategy_bars` → `MarketData`. Option snapshots are run-owned, load on demand, and are shared by selection, execution and review. |
| Actor customization | Pass `PipelineSpec` with **ready** role instances (or zero-arg callables resolved in `__post_init__`). Role bases type the slots. `actors=` replaces the whole crew. No `ActorDeps`. Live/runtime seams beyond actors: see `LIVE_EXTENSION.md` |

---

## How one day runs

0. Build the calendar from strategy bars and the run-owned `BacktestMarketData`. Signals use strategy bars. Fills, marks, corporate and rate data load on demand through `BacktestMarketData`.
1. Apply corporate events, revalue at the close, and run the safety check. When several option exits target one lot, corporate forced closes take precedence over expiry, then finalization, then pending review or roll work.
2. Settle review sells due today. Process delayed strategy intents and then new ones, with closes before opens within each pass. Carry one order through the fill or skip before admitting the next.
3. Review held options after regular trading and fresh close marks. Schedule risk exits for the next valid session. The engine enforces the final-session option policy.
4. Check the books and record one daily snapshot.

---

## Events

Kept from EventDriven, same names and meaning:

- `SignalEvent`, `OrderEvent`, and `FillEvent` carry the strategy-to-execution chain. `RollEvent` arrives in Step 9. `MarketEvent` is optional for consumers that need an announcement. `ExerciseEvent` is deferred to Step 11.

New:

- `OrderRejectedEvent` — deferred to Step 11 with the retry policy; the initial option path journals skips
- `PositionChangedEvent` — Step 9 outcome published after the portfolio and strategy state have been updated; identifies the lot, quantity change, parent and roll where applicable
- `CorporateEvent` family — split, dividend, merger, symbol change, delisting, …
- `CorporateAdjustmentEvent` — the portfolio change that follows a corporate event
- `StopEvent` — end the backtest after today (or a run-context stop flag until a second stop source exists)

Day stages are not events. Skip notes go in the journal, not on the event list.

The `EventScheduler` is the ordered to-do list. Events are processed by `(datetime, priority, sequence)`.

---

## Class map

### Engine and wiring

| Class | Role |
|---|---|
| `EventDrivenBacktest` | Builds the pieces, runs the day stages, returns the result |
| `PipelineSpec` | Ready actor overrides per role (instance or zero-arg callable → instance in `__post_init__`), or full `actors` tuple. Omitted slots use stock defaults built in `run` |
| Role bases | `PortfolioManagerBase`, `SignalSourceBase`, `RiskManagerBase`, `BrokerBase` — typed slots; stock defaults subclass them |
| `config/` package | Like `EventDriven/configs`, cleaner: `BaseConfig` / `FrozenBaseConfig` + Field descriptions; no WeakSet registry or vars table. `EngineConfig` first; sibling modules arrive per step |
| `EventScheduler` | Holds and orders events (new heap-based scheduler; not a lift of old `EventDriven.eventScheduler`) |
| `Journal` | Event-driven run notebook: event log, skip notes, daily snapshots. Distinct from simulator `RunJournal` |
| `EventDrivenResult` | Extends `SimulationResult` with corporate-action records and related extras |
| `as_book` | Converts `StrategyBase` / `MultiAssetStrategy` into `SystematicMultiAsset` |

### Data loading

The `BacktestMarketData` owns accounting closes and split factors for fills, marks, and later rates. Step 4A builds its stock side on a `MarketDataSource` ABC (`EquityTimeseriesSource` by default; scripted sources in tests). Default series is `spot`. `chain_spot` raises until stock corporate events exist. Series is locked between `begin_run` and `end_run`. Step 7 adds lazy option snapshots from existing providers, with isolated derived state per run.

| Class | Role |
|---|---|
| `BacktestMarketData` | Owns all timeseries for the run. Lazy lookups for closes and split history in Step 4A; dividends and option series join in Steps 5 and 7. |
| `load_strategy_bars` / `MarketData` | Builds calendar and bar indices from strategies. Removed from the fill and mark path in Step 4A. |
| `OptionDataLoader` | Loads dated option and underlier inputs from existing providers. Owns the run-local derived snapshot cache. |
| `DataRegistry` | Not built in Step 4A. BacktestMarketData picks its source per series. Step 7 decides whether a registry is still needed. |
| `MarketData` | Read-only calendar and price view. Picker, product, broker and reviewer share the same option snapshot by package and session. |

### Shared types (new home)

| Class / type | Role |
|---|---|
| `SignalID`, `StrategyKey`, `TradeID` (`EQ:` equity legs) | Owned in `ids.py` |
| `PositionEffect`, `FillDirection`, `EventTypes`, `SignalTypes` | Owned in `enums.py` |
| Event / Position / CashEntry / PendingSignal / RunContext / PipelineSpec / EventDrivenResult / CorporateEvent | Owned in `dataclasses/` (config stays in `config/`) |
| EventDriven re-export | `EventDriven.types` imports the id/enum vocabulary (no second body) |

### Actors (workers)

Every worker inherits from `Actor`.

| Class | Role |
|---|---|
| `Actor` | Base: start, handle stage, handle event, reset |
| `BookSignalSource` | Uses the engine delay mechanism to release due intents, obtains book decisions, and emits `SignalEvent`s |
| `OrderPlanner` | Routes and admits work, gets the open budget, asks the product to assemble the order, and emits the executable `OrderEvent` |
| `Broker` | Validates executable option quote, quantity, and spend; emits a close-priced `FillEvent` with explicit commission or journals a skip. Step 9 forced orders can carry a dated fallback mark. |
| `PortfolioManager` | Only portfolio writer. Applies fills, persists option limits, updates basis, P&L and cash, and calls `StrategySync` synchronously. Step 9 publishes `PositionChangedEvent`. |
| `PositionReviewer` | Runs `PositionAnalyzerRule` after marks and trading, then schedules next-session risk exits |
| `RollCoordinator` | Step 9 closes the old lot through the planner and waits for its settled full-close outcome before requesting a replacement under the same roll and signal IDs |
| `CorporateEventActor` | Schedules and applies corporate events |
| `WipeoutGuard` | Closes everything and stops if equity hits the floor |
| `ContractLifecycleActor` | Step 9 expiry close on the last tradable session; Step 11 exercise and assignment |

### Portfolio

| Class | Role |
|---|---|
| `Portfolio` | The client's account: cash, positions, trades, corporate records. Answers questions. Enforces long-only and cash identity |
| `PortfolioView` | Read-only face of the portfolio for every other worker |
| `PortfolioManager` | Steward that records changes into the portfolio |
| `Lot`, `Position`, `PositionBook` | Hold instrument, remaining quantity and basis, entry state and funding pool. Option lots also carry the entry limits and a lot identity distinct from the package ID. |
| `TradeLedger` | Completed trades (simulator `TradeRecord` rows; not a lift of old `EventDriven.trade.Trade`) |
| `CashLedger` / `CashEntry` | Every cash movement with a reason. Step 1: `CashEntry` rows on `SharedCash.ledger` |
| `PortfolioChange` | What a fill or adjustment just did (`Opened`, `Reduced`, `Closed`, `Adjusted`) |

### Cash

| Class | Role |
|---|---|
| `CashAllocator` | Owns cash pools and approves an open budget in account dollars |
| `SharedCash` | One shared pool. Default. Uses the simulator `Account` |
| `CashPerAsset` | One pool per ticker from a weight map. Optional; for parity with old EventDriven |

### Products

| Class | Role |
|---|---|
| `Product` | Base: pick instrument, quote, mark, size, tradability |
| `StockProduct` | Stocks |
| `OptionProduct` | Selects through the picker adapter, validates the exact quote, computes quantity, and resolves entry limits |
| `StockInstrument`, `OptionInstrument`, `OptionContract` | Typed instruments. Option packages carry an ID, signed legs, expiry/right/strike, and multiplier. |
| `ProductRegistry`, `ProductRouter` | Register and choose products per run / ticker / sleeve |

### Option selection, sizing, and review

| Component | Ownership |
|---|---|
| Picker adapter / `OrderPicker` | Select a dated package and return its identity and legs |
| `CashAllocator` / `OptionProduct` | Approve dollar budget, then compute whole-package quantity and resolve entry limits |
| `OrderPlanner` / `Broker` | Emit a fully sized executable order, then validate and fill it or journal the skip |
| `PortfolioManager` | Settle cash and basis, store entry limits on the filled lot, and sync strategy state |
| `PositionReviewer` / `PositionAnalyzerRule` | Project held state and limits into one review-only cog and schedule the outcome |

Option orders and fills carry the typed instrument, positive whole quantity, strategy key, signal ID, BUY/SELL, effect, execution session and parent. Open orders and fills carry the resolved limits and approved cash budget.

### Steps 7–9 option workflow

**Step 7 — Option data.** Add a lazy, run-owned `OptionDataLoader` to the `BacktestMarketData` from Step 4A. Stock closes already come from BacktestMarketData by then. Picker, product, broker and reviewer share one read-only `MarketData` view. Key derived snapshots by canonical package ID and session within the run. An exact-session snapshot includes net close premium, spread when available, unscaled net Greeks, dated strike and expiry per leg, spot, and chain spot. A missing required leg makes the package snapshot unavailable. A carried mark retains its observation date and is ineligible for ordinary fills and current-session review. Reuse existing providers through the data adapter and keep derived state separate from live/shared caches.

**Step 8 — Signal to fill.**

1. `SystematicMultiAsset` supplies decisions. `BookSignalSource` releases delayed intents before new decisions using the engine's delay mechanism. Due option review sells drain first. In each pass closes settle before opens and each fill is applied before the next admission. Option T+0 uses today's close; positive delays count engine sessions. Journal missing due dates without clamping to the last session. When finalization is enabled, suppress final-session opens and close held options before recording the final snapshot. With finalization disabled, valid due orders may fill and positions may remain open when the run ends.
2. `OrderPlanner` handles routing, validates the position effect and direction, and asks `CashAllocator` for the approved open budget in account dollars after the strategy multiplier, cash floor, and buying-power rules. An option LONG thesis buys a call package, and a SHORT thesis buys a put package. The engine holds long net-debit packages, including verticals. Reject a genuine short position. An occupied strategy slot is a journaled skip; independent slots can hold the same contract.
3. `OptionProduct` calls the picker adapter around legacy `OrderPicker.get_order()`. Selection runs on the execution date. The premium ceiling is the minimum of the configured scoring ceiling, any signal/product cap, and approved budget divided by the contract multiplier. Pass the ceiling as the picker's premium-unit cash and max-close inputs with `is_tick_cash_scaled=False`. Try a date-matched preset first; otherwise run legacy chain filtering, Greeks/IV enrichment, naked/vertical pairing and scoring, with stable contract-ID tie-breaking and one opposite-structure attempt when hybrid fallback is enabled. The picker returns the package or a failure. Discard its placeholder quantity, apply the same executable-price check to presets, and journal a selection failure without emitting an order.
4. `OptionProduct` checks the exact-session finite positive net close against the open ceiling, then sizes the order. Use the largest whole package quantity that fits approved dollars, including per-leg commission. The default multiplier is 100 and the default commission is $0.65 per contract per leg. A configured delta cap further limits quantity to `floor(cap / abs(net package delta × multiplier))`; finite zero delta is unconstrained and missing/nonfinite delta is ineligible when the cap is active. Freeze the limit policy for the open order and fill: optional absolute delta cap in underlying-share equivalents, minimum calendar DTE (default 120), and maximum directional moneyness (default 1.15). The default delta cap is unset. Journal a zero-sized open without an order. `OrderPlanner` emits a fully sized `OrderEvent` after validation. A close uses the existing lot and never repicks. A review reduction targets the exact lot and a permitted remaining quantity, so a stale instruction cannot affect a replacement.
5. `Broker` checks the quote, quantity, and current pool against the approved open budget. It fills the whole sized order at the close or journals a skip. The initial option path uses explicit per-leg commission and zero slippage. `cash_flow` applies the multiplier once to the premium; commission posts separately. `PortfolioManager` applies the `FillEvent` once, persists open limits on the filled lot, updates cash, holdings, basis and P&L, and runs `StrategySync` synchronously. Partial sells keep residual basis and leave the strategy open. Full closes clear it. The journal links signal, order, fill or skip and records one final snapshot per day.

**Step 8 — Position review.** After regular trading and fresh marks, `PositionReviewer` runs `PositionAnalyzerRule` once per held strategy slot against its stored limits. The rule projects dated option/underlier snapshots, quantity, remaining basis, entry date, cash and position/signal/symbol P&L into the legacy `PositionAnalyzer.analyze()` via one review-only `BaseCog` per run. Keeping each slot separate prevents reconciliation by legacy trade ID from merging positions that share a contract. Use earliest-leg DTE and dated directional moneyness for each leg: chain spot divided by strike for calls, strike divided by chain spot for puts. DTE or moneyness roll recommendations take precedence over delta reductions. For an active delta cap, compare the absolute share-equivalent delta of the whole held lot with the cap and sell only enough to reach the permitted remaining quantity. HOLD creates no order. CLOSE and ADJUST are risk exits due at the next valid session's close, bypass book approval, and revalidate the target at execution. Missing review data follows the error policy; an action with no future session is journaled. ROLL is recorded in Step 8 and executed in Step 9.

**Step 9 — Roll and forced exits.** `RollCoordinator` sells the old lot through `OrderPlanner` and `Broker`. It waits for a matching full-close `PositionChangedEvent` after settlement, then sends the replacement through normal open admission, selection and sizing with the original signal ID, thesis and limits and the same roll ID. Exclude the old package before ranking, including on hybrid fallback. If it is the only candidate, the replacement is unavailable. A failed or partial close never opens a replacement; failed replacement leaves the slot flat; duplicate outcomes do not create duplicates. Ordinary underlying dividends affect model inputs and create no option cash movement. Unsupported contract events use the most recent valid mark at or before the event. Expiry closes on or before the first leg's last tradable session using its close or a dated prior mark. Reject opens after the last tradable session. If no valid price is available for a forced exit, journal the unresolved lot and apply the error policy. Forced exits use the same broker and portfolio path with an explicit reason and mark date where applicable. For the same lot, precedence is corporate forced close, expiry, finalization, then queued review or roll work.

**Reuse and deferrals.** Keep picker, market data and review calls behind narrow adapters. Step 8 bypasses the aggregate `RiskManager.get_order()`, `LimitsAndSizingCog`, and the portfolio shim. The first options release defers `DefaultSizer`, `ZscoreRVolSizer`, liquidity haircuts, retries and `OrderRejectedEvent`, option slippage models, exercise and assignment, and option contract adjustment to Step 11. Ordinary option failures are journaled without automatic retry.

The [Steps 7–9 checklist](../../../audits/2026-12-04/event-driven-build-2026-12-04/fix-checklist.md#steps-79--implementation-contract-for-the-legacy-options-path) defines the legacy branch crosswalk and acceptance cases 7A–7C, 8A–8E, and 9A–9D.

### Routing and fills

| Class | Role |
|---|---|
| `SignalRouting` | Base for how signals are admitted |
| `DirectRouting` | Every signal goes through; closes first |
| `BookRouting` | Uses `PortfolioBook` hooks; one candidate at a time |
| `FillModel` | Base for how a fill price is chosen |
| `CloseFill` | Ordinary exact-session close fills. An explicit Step 9 forced exit may use a dated fallback mark. |
| `QuoteFill` | Step 11 extra, if needed |

### Corporate events

| Class | Role |
|---|---|
| `CorporateEvent` and subtypes | Split, dividend, stock dividend, merger, symbol change, delisting, spin-off |
| `CorporateAdjustment` and subtypes | Scale quantity, credit cash, swap instrument, force close |
| `CorporateEventHandler` | Turns an event into adjustments for a product |
| `CorporateEventSource` | Base for where events come from |
| `NoCorporateEvents` | Default; stock path behaves without corporate adjustments |
| `StaticCorporateEvents` | Fixed list for tests |
| `DataManagerCorporateEvents` | Later, from existing data managers |
| `CorporatePolicy` | Unsupported-event policy and related settings |

### Reused from outside this package

| Item | From |
|---|---|
| `SystematicMultiAsset`, `Sleeve`, `PortfolioBook` | `systematic` |
| `Account` | simulator |
| `SimulationResult` parent, `TradeRecord`, `DailySnapshot`, `DayRecorder`, `ResultBuilder` | simulator |
| `RunJournal` | simulator only — façade over day/trade/skip logs there; not the event-driven `Journal` |
| Validation mixins | `trade.helpers.helper_types` |

---

## Build order (short)

The [audit checklist](../../../audits/2026-12-04/event-driven-build-2026-12-04/fix-checklist.md) holds the detailed work and acceptance gates.

| Step | Delivers | Gate |
|---|---|---|
| 0 | Harness and decisions | Scripted cases A–G; ruff clean |
| 1 | Stock walking skeleton | Case A end to end |
| 2 | Stock delays, sizing, and costs | Remaining direct-routing stock cases |
| 3 | Book routing and wipeout | Cases F–G |
| 4 | Foundation hardening | Error policy, read-only view, determinism and invariants |
| 5 | Stock corporate events | Exact scripted quantity, basis and cash |
| 6 | Strategy conversion and corporate data | Converted book and known split/dividend |
| 7 | Data registry and run-owned option snapshots | **Done** — scripted 7A–7C + real ``OptionTimeseriesSource`` (see PLAN rev 21) |
| 8 | Option selection, sizing, fills and review | 8A–8E: end-to-end cash, quantity, timing and review |
| 9 | Option rolls, corporate policy and expiry | 9A–9D: linked outcomes, failure paths and forced-exit precedence |
| 10 | Reporting and comparison | Document expected differences from legacy backtests |
| 11 | Optional extras | Separate acceptance case per capability |

---

## Open later

- How stock price series relate to splits and dividends when both are applied.
- Exact meaning of dividend dates in the data layer (confirm before live corporate source).
- Whether dividend cash is credited on the ex-date or the pay date.
- Whether to add the deferred legacy sizers, option liquidity/retries/slippage, exercise and assignment, and contract adjustment in Step 11.
- Whether every event should run through the validation mixin, or only configuration objects (measure; keep switchable).
