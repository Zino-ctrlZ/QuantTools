# `event_driven` — Redesign Plan

> **Living document.** Update the progress tracker (§1.11), the decision list (§1.12) and the changelog (Part 2, §M) in the same change as the code they describe.
> Last updated: 2026-12-15 (revision 21) · Status: Step 7 closed (scripted 1–6 / 7A–7C + real OptionTimeseriesSource 7.1–7.6). Step 8 next. Step 5 stock corporate deferred.
>
> Companion: high-level class map in [`CLASS_DESIGN.md`](CLASS_DESIGN.md). Step 8 parts guide: [`STEP8.md`](STEP8.md). Step-by-step build checklist: [`audits/2026-12-04/event-driven-build-2026-12-04/fix-checklist.md`](../../../audits/2026-12-04/event-driven-build-2026-12-04/fix-checklist.md).
>
> The [Steps 7–9 implementation contract](../../../audits/2026-12-04/event-driven-build-2026-12-04/fix-checklist.md#steps-79--implementation-contract-for-the-legacy-options-path) is the reference for option behavior and acceptance. Types live here; legacy sizers are deferred; `Simulator` remains a separate engine.

**How this document is organised.**
**Part 1** explains the plan in plain English. Anyone who works with the strategies and results should be able to read it without knowing how the code is written.
**Part 2** is the developer reference: class rules, typing rules, ordering rules, package layout and the technical risks.

---

# Part 1 — The plan in plain English

## 1.1 What we are building

We are building a new package, `trade/backtester_/event_driven/`: an **event-driven** backtester. A trading day is stages and events (signals, orders, fills, and later corporate adjustments). That is a different style from `Simulator`, which uses a day loop without that event machinery. **This package does not replace `Simulator`.** Both keep their place. Overlapping long-only stock stories may be cross-checked against `Simulator` for confidence; that is a reference check, not the product definition.

Today we also have the live `EventDriven` package: options-focused, depended on by live trading. We leave its runtime behaviour alone. The new package sits beside it and, later, can optionally re-export shared types from `EventDriven.types` so old imports keep working.

What we reuse as ideas or code:

- From **EventDriven**: event terminology, `OrderPicker` for contract selection, existing market-data providers, and `PositionAnalyzer` behind a review adapter. `OptionProduct` owns sizing under D18.
- From **simulator**: ideas of a `Broker`, an `Account`, a router for signals, daily result objects, and a clear order of work within each day — adapted into actors and events, not copied as a clone of `Simulator`.

What neither has today that we add: stocks and options in one event-driven engine (with room for more products), a proper corporate-event process, and a clean split between `Portfolio` (information) and `PortfolioManager` (the only writer).

## 1.2 Decisions made so far

| Decision | Status |
|---|---|
| "Stocks & equity" means **stocks and options**. | Confirmed |
| **Long-only for now, including stocks.** The engine never holds a short position. | Confirmed |
| A **corporate event process** is part of the design. | Confirmed |
| Code is **heavily typed and uses dataclasses**; ambiguous untyped classes are being phased out. | Confirmed |
| `Portfolio` (information) and `PortfolioManager` (the manager) are **two distinct classes**. | Confirmed |
| `OrderPicker` selects contracts. `OptionProduct` sizes them. `PositionReviewer` uses `PositionAnalyzer` with one review-only cog. | Settled for Step 8 (G2/D18) |
| Shared classes use **base classes** (not Protocols), as EventDriven does. | Confirmed |
| **Keep EventDriven's language** wherever it fits (names of events, actions, ledger and so on). | Confirmed |
| `SystematicMultiAsset` is the **only source of signals**. Other strategy types are converted into one. | Confirmed |
| Shared types live in **this package**; `EventDriven.types` re-exports them. | Settled 2026-12-06 (D1); re-export wired 2026-12-14 |
| Typing is enforced with **ruff** and runtime validation mixins; no mypy. | Settled 2026-12-06 (D12) |
| This is **not** a `Simulator` replacement. | Settled 2026-12-06 |
| Timeseries: `BacktestMarketData` owns accounting closes for a run. Default **`spot`** (continuous across ordinary splits with current auto-adjusted closes). **`chain_spot` raises** until stock corporate events exist. Signals keep strategy bars via `load_strategy_bars`. Series locked only during the run (`begin_run`/`end_run`). | Revised 2026-12-14 |

## 1.3 A day in the backtest

For every trading day the engine walks through the same steps in the same order. We call each step a **stage**. Stages are plain steps run by the engine, **not events**.

| # | Stage | What happens |
|---|---|---|
| 1 | Data and calendar | Initialize run data views and load option snapshots on demand. A `MarketEvent` is optional when a consumer needs it. |
| 2 | Corporate events and option lifecycle | Apply due corporate actions. Step 9 handles unsupported option events and expiry before competing work for the same lot. |
| 3 | Revalue positions | Every open position is revalued at **today's closing price**. |
| 4 | Safety check | `WipeoutGuard` checks whether the account has been wiped out. |
| 5 | Due work and signals | Complete due option review sells before the strategy passes. Release delayed intents first, then today's new decisions. |
| 6 | Orders and fills | Route, select, size, fill and settle each order before the next admission. Within each pass, closes complete before opens. |
| 7 | Position review and finalization | Review held options after regular trades and fresh marks. Schedule risk exits for the next valid session. Engine finalization, when enabled, closes held options on the final session and suppresses new option opens. |
| 8 | End of day | The books are checked for consistency and the day's snapshot is saved. |

**Why "one at a time" matters.** The book rules (for example a cap on open trades) and the cash check must see the result of the previous order. If three opens arrived at once and were all checked against the same starting cash, the third could overspend. So the order planner hands over one order, the engine carries it through the broker and into the portfolio, and only then does the planner look at the next signal.

**When are positions revalued?** The engine marks held positions at today's close. A T+0 option order uses that session's close; positive option delays count forward on the engine calendar. Review uses fresh close snapshots after the regular order passes.

## 1.4 The cast: who does what

An **Actor** is one worker with one job. Every Actor is a class that inherits from a common `Actor` base class (§2.A explains why). Each job has its own named subclass.

| Actor | Plain-English job | EventDriven equivalent |
|---|---|---|
| `BookSignalSource` | Releases due intents through the engine delay mechanism, asks `SystematicMultiAsset` for new decisions, and emits `SignalEvent`s. | The strategy object |
| `OrderPlanner` | Routes and admits work, gets the approved cash budget, and emits a sized `OrderEvent`. `OptionProduct` handles selection and sizing. | `OptionSignalPortfolio.analyze_signal()` and `create_order()` |
| `Broker` | Validates a sized option order, executes at the close with explicit commission, and emits `FillEvent` or journals a skip. | `SimulatedExecutionHandler.execute_order()` |
| `PortfolioManager` | The only worker allowed to change the `Portfolio`. Records fills and corporate adjustments, revalues positions, checks the books at day end. | The state-changing half of `OptionSignalPortfolio` |
| `PositionReviewer` | Applies the lot's stored limits after trading and schedules risk actions. `PositionAnalyzerRule` invokes the reused analyzer with one review-only cog. | `RiskManager.analyze_position()` → `PositionAnalyzer.analyze()` |
| `RollCoordinator` | Carries out a roll: close the old position, then open the new one, as one connected action. | `execute_roll` and the "walk up the parent events" check |
| `CorporateEventActor` | Reads the list of corporate events for the run and applies each one on its ex-date. | Nothing (new) |
| `WipeoutGuard` | A circuit breaker. If the account equity falls to the floor or below (default zero, as in the simulator), it closes every position and ends the backtest. | Simulator wipeout check |
| `ContractLifecycleActor` | Exits held options at expiry in Step 9. Exercise and assignment are Step 11. | Legacy `EXERCISE` branch |

Two more pieces are not Actors:

- **`Journal`** is the run's notebook. The scheduler writes every event into it and workers write skip reasons into it. It never creates events.
- **`EventScheduler`** is the single ordered to-do list (see §1.5).

**What is the "bus"? (your question 5).** It was my word for the list that holds everything waiting to be processed and hands it out in a fixed order. EventDriven already calls this idea `EventScheduler` (with an `EventQueue` inside), so the new package uses that name too. In the old version, the order was decided on the fly and could change depending on what had happened; in the new one it is fixed by rule (§2.D).

**What are `StopEvent` and `WipeoutGuard`? (your question 11).** `WipeoutGuard` is the circuit breaker described above. The simulator already has this rule: if equity falls to the floor, close everything and stop, because after that the numbers stop meaning anything. `StopEvent` is the message the guard sends to say "end the backtest after today". It is rarely sent.

**Option review.** The reviewer runs after regular trading and fresh option marks. It uses persisted entry limits and schedules next-session risk exits that bypass book approval. Finalization is an engine rule and expiry is a lifecycle rule.

**Trade size.** `CashAllocator` approves the available budget and `OptionProduct` chooses a whole package quantity using the execution-session premium, per-leg fees, and any delta cap. The picker chooses legs. The planner turns the product result into an order. The full technical flow is in [Product details](#i-product-details).

## 1.5 Events: the complete list (your question 4)

**Not everything is an event.** A thing is an event only when it is something that happens in trading and either more than one part of the system cares or we want a permanent record of it. Day stages, "go ahead with the next signal", and status checks are not events. I removed the phase markers, the "admit next" event, the "retry signal" event, and the four separate position events from my earlier draft.

The original event names are reused as the steps introduce their consumers.

| Event | Status | Created by | Handled by | Plain meaning |
|---|---|---|---|---|
| `MarketEvent` | Optional | Engine | Interested consumers | A session announcement when needed. Step 7 loads option snapshots on demand. |
| `SignalEvent` | Kept | `BookSignalSource` | `OrderPlanner` | A due entry or exit intent with strategy key, option thesis, signal ID and timing. |
| `OrderEvent` | Kept | `OrderPlanner` | `Broker` | Fully sized option order with instrument, BUY/SELL, effect, due session and parent. Open orders carry approved budget and limits. |
| `FillEvent` | Kept | `Broker` | `PortfolioManager` | Executed instrument and quantity, price, explicit commission, slippage and parent. Option opens carry the resolved limits. |
| `RollEvent` | Step 9 | `PositionReviewer` | `RollCoordinator` | A next-session close and conditional replacement under a common roll ID. |
| `ExerciseEvent` | Deferred to Step 11 | Contract lifecycle | Deferred | Exercise/assignment is separate from the Step 9 expiry close. |
| `OrderRejectedEvent` | Deferred to Step 11 | `Broker` | Later retry workflow | Terminal rejection after retries. The initial option path journals skips. |
| `PositionChangedEvent` | Step 9 | `PortfolioManager` | `RollCoordinator`, `Journal` | Applied change with lot, before/after quantity, parent and roll ID. Published after synchronous strategy state updates. |
| `CorporateEvent` family: `SplitEvent`, `DividendEvent`, `StockDividendEvent`, `MergerEvent`, `SymbolChangeEvent`, `DelistingEvent`, `SpinOffEvent` | **New** | `CorporateEventActor` (from the data source) | `CorporateEventActor` | Something happened to the company that changes what holders own. |
| `CorporateAdjustmentEvent` | **New** | `CorporateEventActor` | `PortfolioManager` | The result of a corporate event for one position: change quantity, add cash, swap instrument or force a close. |
| `StopEvent` | **New** | `WipeoutGuard` | The engine | End the backtest after today. |

Two names were changed to avoid confusion with EventDriven. The corporate "adjustment" is called `CorporateAdjustmentEvent` because EventDriven's `ADJUST` action already means "change a position's size". The simulator's `SkipEvent` becomes a plain note in the `Journal`, not an event, because nothing reacts to it.

```mermaid
flowchart LR
    S[BookSignalSource] -- Due SignalEvent --> O[OrderPlanner]
    O -- Approved dollar budget --> P[OptionProduct]
    P -- Select package --> K[Picker adapter]
    P -- Sized package and limits --> O
    O -- OrderEvent --> B[Broker]
    B -- FillEvent --> PM[PortfolioManager]
    PM -- Synchronous StrategySync --> S
    PM -- Held lots and stored limits --> R[PositionReviewer]
    R -- Due close or reduction --> O
    R -- Due RollEvent in Step 9 --> RC[RollCoordinator]
    PM -- Settled full-close outcome --> RC
    RC -- Close then conditional open --> O
    C[Corporate or lifecycle forced exit] --> O
```

## 1.6 Portfolio and PortfolioManager

| | `Portfolio` | `PortfolioManager` |
|---|---|---|
| What it is | The client's account: what is held, how much cash there is, what has happened. The object you ask questions of. | The steward. The only class allowed to record changes into the portfolio. |
| What it can do | Answer questions (equity, cash, exposure, positions, completed trades, dividend income). Refuse impossible changes. | Apply a fill, apply a corporate adjustment, revalue positions, check the books, and announce each change. |
| What it does not do | It knows nothing about events, the clock, products or other workers. | It does not decide what to trade. |

Everyone else gets a **read-only `PortfolioView`**: a small class that can answer questions but physically has no way to change anything.

The `Portfolio` guards a few always-true rules and stops the run if one is broken:

1. Every position holds a positive quantity (long-only).
2. A sale never exceeds what is held, and never targets a position that does not exist.
3. At most one open position per strategy slot (as in the simulator).
4. Equity equals cash plus the value of all positions.
5. Cash equals starting capital plus every recorded cash movement (so no money can move without a note).
6. Every cash movement has a stated reason, and corporate cash is never recorded as a fill.

These are the same checks that, in the old code, were skipped or silently swallowed.

## 1.7 Cash: shared, or per asset (your question 3)

The simulator uses **one shared pool** of cash. The old EventDriven code splits capital into **one pool per ticker** (`weight_map` gives each symbol a share, and `allocated_cash_map` holds each symbol's dollars; fills debit or credit that symbol's pool, and any unallocated remainder stays aside). The old `Sizer` and `RiskManager` both read the per-ticker cash (`tick_cash`).

We will make this a **plug-in family** called `CashAllocator`, with the choice made by one setting:

| Class | Behaviour |
|---|---|
| `SharedCash` (default) | One pool. Wraps the simulator's `Account`, so buying power, minimum cash and cost handling stay as they are. |
| `CashPerAsset` | One pool per ticker, sized from a weight map (equal weights by default, with the same optional haircut as the old code). A ticker can only spend from its own pool. |

**How hard is it?** Moderate, and it is cheap only if it is built in from the start.

- **Why it is not hard:** the old code already works this way, the concept is simple (a pool per ticker), and nothing else in the design needs to change as long as all cash goes through the allocator.
- **Where the work is:** the portfolio must never touch cash directly; every cash movement is tagged with its pool; the end-of-day check is done per pool; each position remembers which pool funded it; corporate cash goes back to that pool; and "equity of a pool" means pool cash plus the value of the positions it funded.
- **Why now rather than later:** if cash is touched in every fill path before the allocator exists, retrofitting it means changing all of those paths.
- **Things to watch:** cash stranded in an idle pool cannot fund another ticker (same as the old code); a ticker with no weight needs a clear rule (skip with a reason); new tickers mid-run need a policy; moving cash between pools is out of scope.
- **Option orders:** either allocator supplies the planner with its approved open budget in account dollars. Selection receives an explicit premium ceiling and the product retains the approved budget for quantity. The first options slice needs no legacy portfolio shim.
- **Schedule:** the foundation uses `SharedCash`. `CashPerAsset` arrives with option orders in Step 8.

## 1.8 Products: stocks, options and more

A **product** knows everything specific to one kind of instrument: how to pick the instrument, how to get its prices, how big a trade should be, and how many units a contract covers. The rest of the engine never checks "is this an option?".

| | `StockProduct` | `OptionProduct` |
|---|---|---|
| Signal handling | `LONG` signal buys the stock. A `SHORT` signal is skipped (long-only). | `LONG` buys a call. `SHORT` buys a put. Both are long positions. |
| Choosing the instrument | The ticker. | `OptionProduct` calls the adapter around `OrderPicker`; exits use the held contract. |
| Trade size | Simulator-style rule (fixed size or percent of capital, times leverage multiplier). | `OptionProduct` sizes against approved dollars, execution premium, per-leg fees and any configured delta cap. |
| Prices | Signals read strategy bars. Fills and marks read `BacktestMarketData` closes (`spot` default; `chain_spot` blocked until stock corporate events). | Run-owned option snapshot from the `BacktestMarketData` for the exact package and session. |
| Units per contract | 1 | 100 (applied once, in the cash calculation) |
| Reviewing positions | Finalize and stop rules. | `PositionReviewer` applies the lot's persisted limits through `PositionAnalyzerRule`. |

**Choosing the product.** One setting picks the product for the whole run, or a per-ticker or per-sleeve mapping lets stocks and options coexist. **Adding a product** (futures, say) means writing one new product class and registering it. No worker or event changes.

**Option integration.** Step 8 uses separate picker, market data and review adapters. The legacy aggregate `RiskManager.get_order()` and `LimitsAndSizingCog` are bypassed. [`Product details`](#i-product-details) specifies order generation, cash, quantity and review.

## 1.9 Corporate events

A corporate event is something that happens to the company and changes what a holder owns or receives. The process has four parts:

1. **Event objects** describe what happened: a split, a cash dividend, a stock dividend, a spin-off, a merger (cash or stock), a symbol change, or a delisting.
2. A **source** supplies the list of events for the tickers and dates in the run. `NoCorporateEvents` is the default and makes the engine behave exactly like the simulator. `StaticCorporateEvents` is a fixed list for tests. `DataManagerCorporateEvents` reads the existing dividend and split data.
3. A **handler** per event type and product says what to do (scale the quantity, credit cash, swap the instrument, or force a close).
4. The **`CorporateEventActor`** schedules every event on its ex-date, runs the handler, and passes the result to the `PortfolioManager` as a `CorporateAdjustmentEvent`.

Rules worth knowing:

- **Who is entitled.** Events are applied at the start of the ex-date, before any trading that day. A buyer on the ex-date gets nothing; a seller on the ex-date is still paid.
- **No double counting.** If the price data is already adjusted for splits or dividends, applying the event again would count it twice. Each product declares its **price basis** (raw, split-adjusted, or total-return adjusted) and handlers record "not applied, prices already adjusted" instead of changing anything.
- **Options.** A normal underlying dividend affects models and makes no option cash movement. Splits, special dividends requiring adjustment, and other unsupported events force a close using the most recent valid mark at or before the event. Record its date and the reason. Step 11 defers contract adjustment.
- **Closed positions and strategies.** A forced close tells the strategy that the position is gone, and cancels any roll in progress.
- **Dividend timing.** By default cash is credited on the ex-date (smooth equity). Crediting on the pay date is more realistic but needs a receivable line; it is a later option.

## 1.10 How strategies get in

`SystematicMultiAsset` is the only signal source. If someone passes something else, a converter turns it into one before the run starts.

| You pass | What happens |
|---|---|
| `SystematicMultiAsset` | Used as is. |
| `MultiAssetStrategy` | Becomes one sleeve; data, start date and `tplusn` are copied; rules already added are re-applied. |
| `StrategyBase` | Becomes a one-ticker sleeve using its own class and `get_bt_params()`. |
| A list of `StrategyBase` | One sleeve per class. |

The converter stops with a clear error if the strategy already holds an open position or has settings that cannot be copied, because the new book always starts from fresh strategy objects. A strategy that produces `SHORT` signals can still be passed in; those signals are skipped on stocks and the skips are logged.

## 1.11 Build order and progress

The [audit checklist](../../../audits/2026-12-04/event-driven-build-2026-12-04/fix-checklist.md) owns the build order, acceptance cases and progress log. Step 4 gates the stock foundation. The options build uses the same step numbers in all three documents.

| Step | Delivers | Gate |
|---|---|---|
| 0 | Harness and decisions | Scripted cases A–G; ruff clean |
| 1 | Stock walking skeleton | Case A end to end |
| 2 | Stock delays, sizing, and costs | Remaining direct-routing stock cases |
| 3 | Book routing and wipeout | Cases F–G |
| 4 | Foundation hardening | Error policy, read-only view, determinism and invariants |
| 4A | BacktestMarketData (stock data) | Lazy closes, split history, run-owned cache; `chain_spot`/`spot` switch; no StrategySync conversion |
| 5 | Stock corporate events | **Deferred** (no vendor; see § deferred stock corporate). Next stock work skips to converters / options path. |
| 6 | Strategy conversion and corporate data | Converted book and known split/dividend |
| 7 | Data registry and run-owned option snapshots | **Done** — 7A–7C scripted + real ``OptionTimeseriesSource`` (load/AtTime/close, ``OptionUsePrice``, BMD default, engine window, isolation) |
| 8 | Option selection, sizing, fills and review | 8A–8E: end-to-end cash, quantity, timing and review |
| 9 | Option rolls, corporate policy and expiry | 9A–9D: linked outcomes, failure paths and forced-exit precedence |
| 10 | Reporting and comparison | Document expected differences from legacy backtests |
| 11 | Optional extras | Separate acceptance case per capability |

## 1.12 Decisions

### Settled

| ID | Decision |
|---|---|
| D1 | Shared types live in this package. `EventDriven.types` re-exports them for old imports (wired Pre-7). |
| D12 | No mypy. Use **ruff** plus runtime validation mixins (`typeguard`). |
| D11 | Step 9 closes options on unsupported contract events at the last valid dated mark. |
| D17 | Review CLOSE, ADJUST and actionable rolls are due at the next valid engine session's close. The engine owns finalization separately. |
| D18 / G2 | `OptionProduct` owns sizing; `PositionReviewer` uses a review-only cog and persisted entry limits. Defer the legacy sizers to Step 11. |
| Framing | Event-driven backtester; not a `Simulator` replacement. |

### Still open

| ID | Question | Recommendation |
|---|---|---|
| D2 | The folder is `event_driven` next to `EventDriven`. Keep? | Yes, and add a README table for EventDriven, event_driven, and Simulator. |
| D4 | Default fill timing for stocks. | Close. Next-open is deferred to Step 11. |
| D5 | Where do corporate action records and dividend income appear in the result? | Subclass `SimulationResult` (`EventDrivenResult`) with typed extras. |
| D7 | What happens when a worker fails? | Stop the run. The old default was to log and carry on, which hid wrong numbers. |
| D9 | What happens to a `SHORT` signal on a stock? | Skip it with a logged reason, so existing strategies keep running. |
| D10 | Price basis for stock data. | **Revised 2026-12-14.** Default **`spot`**. Verified on AAPL 2020-08-31: yfinance auto-adjusted `spot` is continuous across the 4-for-1; our `chain_spot` (`close × split_factor`) jumps (~−74%). `chain_spot` raises `NotImplementedError` until stock corporate events exist. |
| D13 | Corporate event data: are the dividend dates ex-dates or pay dates? | Confirm before building `DataManagerCorporateEvents` (evidence leans ex-date). |
| D14 | Dividend cash timing. | Ex-date by default. |
| D15 | How much of "managing" belongs to `PortfolioManager`? | Stewardship only: record outcomes and keep the books straight. |
| D16 | One portfolio per run or several? | One now; `PortfolioId` is already in the model. |
| D19 | Validate every event, or only configuration and records? | Measure cost early; keep event validation switchable. |

---

# Part 2 — Technical reference (for developers)

## A. Class families and base classes

**Why base classes, not Protocols (your questions 1, 9 and 14).** A `Protocol` describes what a class must be able to do, and any class that happens to have those methods qualifies without inheriting anything. I first chose it because it keeps plug-ins independent of our parent class. That reason does not apply here: every worker, product and rule lives in this repository, they share real code (logging, error context, dispatch, reset), and `EventDriven` already uses base classes for exactly this (`Event`, `BaseSizer`, `RMAction`), as does the wider repo (`StrategyBase`, `BaseDataManager`). A base class also lets the engine check at wiring time that a plug-in really is the right kind. So the rule is:

> **Every extension point is an abstract base class. Every concrete implementation inherits from it.** There are no `Protocol` classes in this package.

`Actor` is one general base class. Each named job (`Broker`, `PortfolioManager`, ...) is a subclass of it. Extra intermediate base classes are added only when two subclasses really share code.

| Base class | Subclasses (first release in bold) | What the base provides |
|---|---|---|
| `Event` | `SignalEvent`, `OrderEvent`, `FillEvent`; `PositionChangedEvent` and `RollEvent` in Step 9; corporate events as needed; `ExerciseEvent` and `OrderRejectedEvent` deferred | `event_id`, `parent_event_id`, `datetime`, priority class constant, validation |
| `Actor` | **`BookSignalSource`, `OrderPlanner`, `Broker`, `PortfolioManager`, `PositionReviewer`, `WipeoutGuard`, `CorporateEventActor`, `RollCoordinator`**, `ContractLifecycleActor` | `name`, `listens_to`, `start`, `on_stage`, `on_event`, `reset`, module logger, error context |
| `Product` | **`StockProduct`**, `OptionProduct` | Shared checks, price-basis declaration, default "no contract events" |
| `CashAllocator` | **`SharedCash`**, `CashPerAsset` | Pool bookkeeping interface, cash ledger tagging |
| `SignalRouting` | **`DirectRouting`**, `BookRouting` | Closes-before-opens ordering, skip logging |
| `FillModel` | **`CloseFill`**, `QuoteFill` | Cost application, seeded random generator |
| `ReviewRule` | `PositionAnalyzerRule` for options in Step 8; later stock stop rules | Projects stored limits and market state into a review decision. Finalization is engine-owned. |
| `CorporateEventHandler` | Stock handlers, option handlers | Registry registration, policy lookup |
| `CorporateEventSource` | **`NoCorporateEvents`**, `StaticCorporateEvents`, `DataManagerCorporateEvents` | Date-window filtering |
| `PortfolioView` | (one class) | A read-only wrapper around a `Portfolio`; enforced at runtime, not only by the type checker |

The `Actor` base class:

```python
class Actor(ABC):
    name: str
    listens_to: ClassVar[tuple[type[Event], ...]] = ()

    def start(self, ctx: RunContext) -> None: ...
    def on_stage(self, stage: Stage, ctx: RunContext) -> Iterable[Event]: return ()
    def on_event(self, event: Event, ctx: RunContext) -> Iterable[Event]: return ()
    def reset(self) -> None: ...
```

An Actor's `on_stage` may return a lazy iterator. The engine takes one event, processes everything it causes, and only then asks for the next. That is the "one at a time" rule of §1.3.

## B. Typing standards and the validation mixin (your questions 6 and 8)

| Concern | Rule |
|---|---|
| Records | A frozen `@dataclass` that inherits `FrozenTypeValidationMixin`. Never a bare `dict`, plain `tuple`, or `tuple` subclass (the legacy `ScheduleEntry` is the counter-example). |
| Stateful objects (`Portfolio`, `Account`-like) | A normal `@dataclass` that inherits `DataclassTypeValidationMixin` (construction check only; in-place list edits are guarded by the invariants instead). |
| Categories | A `StrEnum`. No raw strings such as `"stock"` or `"illiquid"` in code. |
| Identifiers | `NewType` aliases for new ids; existing `SignalID` and `TradeID` are reused. |
| Collections inside records | `tuple` or `Mapping`, never `list` or `dict`. |
| Free-form bags | None: no `meta` dictionaries, no `**kwargs` pass-through in public signatures, no `Any` in public APIs. |
| Options | Always `Optional[T]`. |
| Legacy contact | Only inside adapter modules, each returning typed records. |

**How `trade/helpers/helper_types.py` is used.** The file already provides what we need:

- `DataclassTypeValidationMixin` (and its alias `FrozenTypeValidationMixin`) checks every annotated field against its type hint after a dataclass is built, using `typeguard.check_type`, and raises `IncorrectTypeError`. It works for standard and pydantic dataclasses.
- `DataclassAssignmentValidationMixin` adds the same check on later assignments, for mutable dataclasses.
- Every record in this package (events, corporate events and adjustments, instruments, lots, fills, configuration pieces) inherits `FrozenTypeValidationMixin`. Configuration also stays a pydantic dataclass where it enters from users.

Three practical points from reading the mixin:

1. **Do not use `slots=True`.** The mixins have no `__slots__`, so slotted subclasses would still carry a `__dict__`, and the assignment mixin reads `__dict__` directly. The earlier draft's "frozen, slotted" standard is dropped; the rule is simply "frozen dataclass".
2. **Custom checks must call the parent first.** A record with its own rule (for example a lot's quantity must be positive) defines `__post_init__`, calls `super().__post_init__()` to run the type check, and then checks its own rule.
3. **Cost is unmeasured.** `check_type` runs once per field per object, which is cheap for configuration and rare records but may add up for hundreds of thousands of events. Phase 0 includes a small benchmark and a switch so event validation can be turned off for large runs and kept on in tests (decision D19).

**Enforcement.** No mypy (D12). A Phase 0 test confirms every record inherits the validation mixin and is frozen, every category is a `StrEnum`, and every `Event` subclass declares its priority. Ruff lints the package.

## C. Names: EventDriven and the new package

| Concept | EventDriven name | Name used here | Note |
|---|---|---|---|
| Event list and queue | `EventScheduler`, `EventQueue` | `EventScheduler` | Same role; one ordered list instead of per-date queues |
| Events | `MarketEvent`, `SignalEvent`, `OrderEvent`, `FillEvent`, `RollEvent`, `ExerciseEvent` | Same | Typed; same field names (`symbol`, `datetime`, `signal_type`, `signal_id`, `direction`, `quantity`) |
| Link to the cause | `parent_event` (object) | `parent_event_id` | An id, not an object, so no walking up chains |
| Strategy direction | `signal_type` (LONG, SHORT) | Same | Earlier drafts said "view side" |
| Order direction | `direction` (BUY, SELL) | Same | Earlier drafts said "order side" |
| Position review result | `RMAction`, `HOLD`, `CLOSE`, `ROLL`, `ADJUST`, `EXERCISE` | Same | Reused as the common result of every review rule |
| Position review | `RiskManager.analyze_position()` → `PositionAnalyzer.analyze()` | `PositionReviewer` → `PositionAnalyzerRule` | Same analyzer API, new review-only cog and stored entry limits |
| Signal to order | `OptionSignalPortfolio.analyze_signal()` / `create_order()` | `OrderPlanner` + `OptionProduct` | Planner emits; product selects and sizes |
| Trade record | `Trade`, `TradeLedger` | `TradeLedger` (inside `Portfolio`), `TradeRecord` | |
| Cash per ticker | `weight_map`, `allocated_cash_map` | `CashPerAsset` | |
| Execution | `SimulatedExecutionHandler` | `Broker` | Simulator term |
| Book approval | (none) / simulator `FillRouter` | `SignalRouting` (`DirectRouting`, `BookRouting`) | |
| Option machinery | `RiskManager`, `OrderPicker`, `PositionAnalyzer`, cogs, sizers | Picker, data and review adapters | First slice bypasses aggregate `RiskManager` and `LimitsAndSizingCog`. Legacy sizers are deferred. |

## D. How the scheduler orders events

The `EventScheduler` hands out events by the key `(datetime, priority, sequence)`.

| Priority | Events | Reason |
|---|---|---|
| 0 | `FillEvent`, `CorporateAdjustmentEvent`, later `OrderRejectedEvent` | Outcomes are recorded first |
| 1 | `PositionChangedEvent` | Strategies and rolls learn the outcome before anything new starts |
| 2 | `OrderEvent`, `RollEvent`, `ExerciseEvent` | Work already in motion finishes before new work |
| 3 | `SignalEvent` | New requests wait |
| 4 | `CorporateEvent` family | Applied at their own stage |
| 5 | `MarketEvent`, `StopEvent` | Announcements |

The engine drains staged work in order. For options, corporate forced closes, expiry and finalization take precedence over review/roll work for the same lot. Due review sells settle before delayed strategy intents, which settle before new strategy intents. Option delays count valid engine sessions; dates beyond the run are journaled instead of clamped.

Errors stop the run by default and include the parent-event chain in the message. A logging-only mode is opt-in (D7).

## E. Package layout

```text
trade/backtester_/event_driven/
├── PLAN.md
├── __init__.py              ← public surface: EventDrivenBacktest, EngineConfig, as_book
├── ids.py                   ← NewType ids
├── dataclasses/             ← Event*, Position, CashEntry, PendingSignal, RunContext, PipelineSpec, …
├── enums.py                 ← Stage, FillDirection, PositionEffect, EventTypes, SignalTypes, ...
├── events.py                ← Event base and concrete events
├── scheduler.py             ← EventScheduler
├── engine.py                ← EventDrivenBacktest: wires everything, runs the stages
├── config/                  ← config package (like EventDriven/configs); EngineConfig first
├── journal.py               ← Journal (event-driven run notebook; not simulator RunJournal)
├── adapters.py              ← as_book(): converters into SystematicMultiAsset
├── actors/
│   ├── base.py              ← Actor, RunContext
│   ├── signal_source.py     ← BookSignalSource
│   ├── order_planner.py     ← OrderPlanner
│   ├── broker.py            ← Broker
│   ├── portfolio_manager.py ← PortfolioManager
│   ├── position_reviewer.py ← PositionReviewer
│   ├── roll.py              ← RollCoordinator
│   ├── guards.py            ← WipeoutGuard
│   ├── corporate.py         ← CorporateEventActor
│   └── contract_lifecycle.py← ContractLifecycleActor
├── routing/                 ← SignalRouting, DirectRouting, BookRouting
├── review/                  ← ReviewRule, PositionAnalyzerRule; stock stop rules later
├── cash/                    ← CashAllocator, SharedCash, CashPerAsset
├── fills/                   ← FillModel, CloseFill, QuoteFill, slippage, commission, RetryPolicy
├── products/                ← Product, StockProduct, OptionProduct, registry, router
├── data/                    ← BacktestMarketData (all timeseries), option data adapter and run-owned snapshots
├── corporate/               ← events, adjustments, handlers, sources, policy
└── portfolio/               ← Portfolio, PortfolioView, positions, TradeLedger, CashLedger, changes, errors
```

Import rules: `ids` and `enums` import nothing from the package. Data-only modules (`portfolio.*`, `corporate.events`, `corporate.adjustments`, `products.base`) import only those two and each other, with no cycles. `Portfolio` never imports the scheduler or any Actor. `engine.py` is the only module that knows every Actor and the only one that holds both the writable `Portfolio` and its `PortfolioView`.

## F. Portfolio details

**Read API** (the `PortfolioView`): `portfolio_id`, `initial_capital`, `cash`, `equity`, `market_value`, `realized_pnl`, `unrealized_pnl`, `income`, `gross_exposure`, `net_exposure`, `long_exposure`, `short_exposure` (always `0.0`), `leverage`, `n_open`, `positions()`, `position_for(strategy_key)`, `holdings_in(symbol)`, `running_pnl(strategy_key)`, `trades()`, `corporate_actions()`, `cash_ledger()`, `context(datetime)` (the object the book's `should_open` and `should_close` hooks read), and `snapshot(...)` (a `DailySnapshot` that `Journal` appends to the reused `DayRecorder` rows).

**Changes** are applied through `apply_fill(fill)`, `apply_adjustment(adjustment)`, `mark(datetime, marks)`, `check_books()` and `reset()`. Starting in Step 9, the manager publishes one `PositionChangedEvent` for each successfully applied change (`Opened`, `Reduced`, `Closed` or `Adjusted`) after synchronous strategy updates. The manager maps change to event with an exhaustive `match`, so a new change type cannot be forgotten.

**Position model.** A position is identified by its strategy slot and `signal_id`. Each lot carries an instrument, positive quantity, remaining basis and entry costs, entry date, and funding pool. Option lots also carry the frozen entry limits and an identity distinct from the package ID. A roll replaces the old lot under the same signal ID, which retains combined P&L.

**Missing prices.** `MissingMarkPolicy` can carry forward the last observed mark with its date or stop the run. Ordinary option fills and current-session reviews require exact-session data. Step 9 forced-close orders can explicitly use a dated fallback mark.

**Naming hazards.** The simulator already has `Portfolio` (positions only) and `Broker` (cash, positions and execution together); the old package has `OptionSignalPortfolio`. Always import the new class by its full module path and never import two `Portfolio` names into one module.

**Multiple portfolios.** `ponytail:` one portfolio per run; ceiling is sub-accounts or several clients in one run; upgrade is a mapping of portfolios inside the manager with `portfolio_id` added to fills and adjustments (D16).

**Tests.** The `Portfolio` is tested alone (scripted fills and adjustments, one test per always-true rule, a property test with random valid buys and sells). The manager is tested with a real `Portfolio` and fake events, including that a failing change stops the run and that the end-of-day check runs before the journal reads the portfolio.

## G. Cash allocation details

`CashAllocator` interface: `pool_for(symbol)`, `pool_cash(pool)`, `total_cash`, `cash_by_symbol()`, `fit_open(request) -> approved dollars or zero with a reason`, `debit(pool, amount, reason)`, `credit(pool, amount, reason)`, `pool_equity(pool, positions)`, `reset()`.

- `SharedCash` holds one simulator `Account` and uses its trade-size rule, leverage cap, minimum cash and buying-power policy (`SCALE_DOWN` or skip) unchanged, long-side paths only.
- `CashPerAsset` holds one `Account` per symbol, sized as `weight × initial capital × (1 − haircut)`, with unallocated cash left aside as in the old `__construct_weight_map`.
- The `CashLedger` entry carries `pool` and a `CashReason` (`FILL_BUY`, `FILL_SELL`, `COMMISSION`, `DIVIDEND`, `MERGER_PROCEEDS`, `CASH_IN_LIEU`, ...).
- The book's caps and `WipeoutGuard` use total equity. Per-pool wipeout is not planned (`ponytail:` revisit if a ticker's pool going to zero should stop only that ticker).
- Legacy sizer cash-memory policies are deferred with the sizers to Step 11.

## H. Corporate event details

**Event classes** (frozen records, each inheriting `CorporateEvent`, which carries `symbol`, `ex_date` and `source`): `SplitEvent(ratio_new, ratio_old)`, `DividendEvent(amount_per_share, pay_date, is_special)`, `StockDividendEvent(new_shares_per_share)`, `SpinOffEvent(child_symbol, child_shares_per_share, parent_basis_fraction)`, `MergerEvent(acquirer_symbol, exchange_ratio, cash_per_share)` (cash-only is `exchange_ratio` absent), `SymbolChangeEvent(new_symbol)`, `DelistingEvent(last_price, reason)`. Each checks its own numbers (ratios positive, amounts not negative).

**Adjustment classes** (carried inside `CorporateAdjustmentEvent`): `QuantityScale`, `CashCredit`, `InstrumentSwap`, `ForcedClose`, `NewPosition` (placeholder). Each applied or skipped adjustment writes a `CorporateActionRecord` with quantity before and after, cash change, and the skip reason when not applied.

**Handlers.** A `CorporateEventHandler[E]` is a pure function of the event, the held positions in that symbol (from the `PortfolioView`) and the policy. A registry binds (event type, product kind) to a handler. A missing registration follows `UnsupportedEventPolicy`: `RAISE`, `FLAG_AND_CLOSE` or `IGNORE_WITH_WARNING`.

| Event | Stock handler | Option handler |
|---|---|---|
| `SplitEvent` | Scale quantity if prices are raw; record as not applied otherwise | Unsupported policy |
| `DividendEvent` | Credit `qty × amount` unless prices are total-return adjusted | Ordinary dividend stays in model inputs. A special dividend requiring a contract adjustment follows the unsupported-event policy. |
| `StockDividendEvent` | Scale quantity (as a split) | Unsupported policy |
| `MergerEvent` | Cash: force close at the cash price. Stock: swap instrument at the exchange ratio, credit any cash | Unsupported policy |
| `SymbolChangeEvent` | Swap instrument at ratio 1 (strategy slot unchanged) | Unsupported policy |
| `DelistingEvent` | Force close at `last_price` | Unsupported policy |
| `SpinOffEvent` | Unsupported policy until `NewPosition` is built | Unsupported policy |

**Price basis (D10 revised 2026-12-14).** Stock fills and marks default to `EquityPriceSeries.SPOT`. `CHAIN_SPOT` is rejected until stock corporate events exist. There is no mid-run conversion layer.

### Deferred — stock corporate events (come back later)

**Why deferred (2026-12-14):** No dedicated corporate-event vendor for mergers/symbol changes/delistings, and no clean stock path that pairs `chain_spot` with qty/cash handlers yet. Ordinary cash-dividend credits on stocks are also deferred (ex-div drop is already in the close; equity is light by ~dividend until credited).

**Come back when:** a stock corporate source exists (or `DataManagerCorporateEvents` is trusted for ex-dates), and/or `chain_spot` accounting is needed with split qty scales.

**Until then:**

- Stock path: `NoCorporateEvents` wired as the default source; `CorporateEventActor` at `Stage.CORPORATE` (before revalue) is a no-op. Accounting = `spot` only.
- Options path (later): corporate events that matter first are **splits** and **special dividends** (contract/strike adjustment — keep the lot). Ordinary underlier dividends stay model inputs, not option cash. Interim: journal/refuse if a held option hits such an event before adjustment lands.
- Re-enable `chain_spot` only together with stock split (and related) handlers so marks do not cliff without a qty scale.

| `PriceBasis` | Splits | Cash dividends |
|---|---|---|
| `RAW` | Quantity scaled | Credited |
| `SPLIT_ADJUSTED` | Not applied (recorded) | Credited |
| `TOTAL_RETURN_ADJUSTED` | Not applied (recorded) | Not applied (recorded) |

**Sources.** `DataManagerCorporateEvents` is an adapter over `trade.datamanager` (dividend schedules, split factors, raw versus `chain_spot` prices) and the `dividends` and `split_ratio` columns in `trade.helpers.helper`. The legacy `ScheduleEntry` is an untyped `(date, amount)` tuple whose date meaning must be confirmed first (D13).

**Cash timing.** `ponytail:` credit on the ex-date; add a receivable line to the cash ledger if pay-date accuracy matters.

## I. Product details

`Product` owns instrument selection, quotes, marks, sizing and tradability. `ProductRouter` chooses the product per run, ticker or sleeve. The option instrument identifies one net package with a canonical ID, signed legs, expiries, strikes, rights and a multiplier. Option orders and fills carry the instrument, positive whole quantity, strategy key, signal ID, BUY/SELL, position effect, execution session and parent. Open orders and fills carry resolved limits and the approved budget.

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

## J. Strategy conversion details

`as_book(source, options) -> SystematicMultiAsset` is the single entry point (`options` is a typed `AdapterOptions` record).

- `MultiAssetStrategy` uses `Sleeve.from_multiasset`; rules on `asset_strategies[t].rules` are re-applied through `book.set_rules`.
- `StrategyBase` uses `type(s)`, `s.get_bt_params()`, `{s.ticker: s.data}`, `s.start_date`, `s.tplusn`.
- `tplusn` defaults differ (`1` and possibly `None` on the source classes, an integer on the book); the adapter copies the source value and replaces `None` with the engine default, logging the replacement.
- Rule carry-over reads `RuleFilter._rules`, a private list. Preferred fix is a small public accessor on `RuleFilter`; until then the adapter marks the access with a `ponytail:` comment.
- Instance state is discarded. The adapter raises `AdapterError` for open positions or constructor arguments `get_bt_params` does not capture.
- Trades-frame input is not supported.

## K. Configuration

`EngineConfig` is a pydantic frozen dataclass of typed nested records, with no free-form dictionaries.

| Group | Contents |
|---|---|
| Capital | `cash_allocation` (`SharedCash(...)` or `CashPerAsset(weights, haircut)`), initial cash, minimum cash, costs |
| Products | `ProductSelection` by run, symbol or sleeve; typed product settings for price basis, option scoring, premium caps and review limits |
| Fills | Initial option close fills with explicit per-contract-per-leg commission. Option liquidity, retries, and slippage models are Step 11. |
| Signals | `tplusn` override and short-signal policy. Option delays count engine sessions. |
| Corporate | source, default price basis, unsupported-event policy, cash timing, fractional-share policy |
| Policy | Option review limits, finalization, and wipeout floor. Review exits bypass book approval. |
| Reporting | `record_events`, `validate_events` (D19), error policy (stop by default) |

## L. What we reuse, wrap or drop

| Item | From | Action |
|---|---|---|
| `SystematicMultiAsset`, `Sleeve`, `PortfolioBook`, `PortfolioContext` | `systematic` | Reuse unchanged |
| `Account` | simulator | Reuse inside `SharedCash` and `CashPerAsset` |
| `SimulationResult`, `TradeRecord`, `DailySnapshot`, `DayRecorder` rows, `ResultBuilder` | simulator | Reuse unchanged |
| Simulator `Portfolio`, `Broker`, `ExecutionEngine` | simulator | Do not reuse as classes; the ideas become `Portfolio`, `Broker` actor and `PortfolioManager` |
| `OrderPicker`, option data providers, `PositionAnalyzer.analyze()` | `EventDriven` and `trade.datamanager` | Reuse through narrow adapters. Create per-run picker and reviewer; one review-only cog evaluates held lots. |
| `BaseSizer` / `DefaultSizer` / `ZscoreRVolSizer` | `EventDriven` | Deferred to Step 11 (D18). |
| `RiskManager.get_order()`, `LimitsAndSizingCog`, `LegacyPortfolioShim` | Legacy aggregate and older bridge design | Bypassed by Step 8. `OptionProduct` sizes; `PortfolioManager` persists limits; `PositionReviewer` applies them. |
| `RMAction` and `OrderRequest` | `EventDriven` | Translate at review and picker adapter boundaries. `NewPositionState` and `LiquidityPolicy` are outside the first options slice. |
| Event names (`MarketEvent`, `SignalEvent`, `OrderEvent`, `FillEvent`, `RollEvent`, `ExerciseEvent`) | `EventDriven.event` | Recreate as typed classes with the same names and meaning; the old classes stay untouched |
| `SignalID`, `TradeID`, `PositionEffect`, `FillDirection`, `EventTypes`, `SignalTypes` | this package | **Own them here** (D1). `EventDriven.types` re-exports for old imports. Stock `TradeID` uses `&L:EQ:{TICKER}` / `&S:EQ:{TICKER}` |
| Dividend schedules, split factors | `trade.datamanager`, `trade.helpers.helper` | Wrap in `DataManagerCorporateEvents` |
| Old `EventScheduler` and per-date queues, `new_portfolio`, old `Trade` | `EventDriven` | Not used |

## M. Risks, defects removed, and changelog

**Verified defects in the old engine that the new design removes.**

| # | Defect | Answer |
|---|---|---|
| 1 | `calculate_ib_commission` is called in `event.py` but defined nowhere, so a `FillEvent` without a commission fails | Commission is always supplied by the `FillModel` |
| 2 | The SELL path in `update_positions_on_fill` reads state before checking and does `return ValueError` instead of raising | The `Portfolio` validates first and raises; the manager never swallows errors |
| 3 | `analyze_multiasset_strategy` uses attributes before its `None` check | Conversion happens once, up front |
| 4 | Liquidity failures reschedule an order with no limit | Step 8 journals ordinary failures without retry. Step 11 can add bounded retries and `OrderRejectedEvent`. |
| 5 | A random number is drawn even when unused, changing results | Step 8 uses zero option slippage. Seeded option models are deferred to Step 11. |
| 6 | Module-level caches contaminate runs in one process | No module-level state in the new package |
| 7 | `TradeLedger.update` rebuilds a DataFrame on every entry | The ledger appends to a list and builds the table once |
| 8 | Symbol conflicts are resolved by recursive requeue | A fixed priority rule |
| 9 | Rolls are detected by walking parent events | An explicit `roll_id` and `RollCoordinator` |
| 10 | Cash is split per symbol with no alternative | `CashAllocator` family |
| 11 | `raise_errors` defaults to false | Stop by default |
| 12 | The ×100 contract size is scattered | One normalized premium cash-flow path. Step 8 compares a fixed order with legacy cash flow under matching costs. |
| 13 | No corporate event handling | The corporate event process |
| 14 | A legacy README that is out of date | This plan |

**Risks.**

| Risk | Impact | Mitigation |
|---|---|---|
| Import cycle if this package and `EventDriven.types` / `_strategy` / simulator pull each other | Import failure | Types owned here; optional EventDriven re-export only later; keep data-only modules free of Actor imports; Phase 0 import test |
| A sequential dependency inside a day that the rules miss | Wrong fills or cash | Event-loop acceptance cases; ordering tests; optional Simulator cross-check only where stories are meant to line up |
| Legacy option code keeps global state | Runs contaminate each other | Run-owned derived caches and picker/review instances. Step 7 tests overlapping runs and verifies shared caches survive. |
| Sizing and review lookup drift | Accepted orders lack usable limits, or slots with a common package collide | Persist resolved limits on each held lot and exercise independent slots in Step 8. |
| Splits or dividends counted twice | Wrong quantity, cash and profit | Declared price basis, "not applied" records, a no-double-counting test |
| Ambiguous dividend dates | Wrong entitlement day | Confirm date meaning (D13); keep `StaticCorporateEvents` for tests |
| A short signal reaching a stock sleeve | A position the engine cannot represent | Skip with a reason; the portfolio raises if one slips through; both tested |
| Options through a split without contract adjustment | Marks jump, equity wrong | Step 9 closes at a recorded dated mark; contract adjustment is a Step 11 extra. |
| Treating this package as a Simulator replacement | Wrong product goal; false "parity" failures | Framing settled: different engine; cross-checks are optional and long-only only |
| Validation cost on large runs | Slow runs | Benchmark early; switchable event validation (D19) |
| Name confusion with the simulator's `Portfolio`/`Broker`/`SkipEvent` and old `EventScheduler` | Wrong class imported | Import by full module path; tests import both and assert they differ |
| Live repos broken by accident | Production risk | No live-behaviour edits under `EventDriven/`; optional types re-export is separate |

**Changelog.** Earlier entries describe the design at the time of each revision.

| Date | Change |
|---|---|
| 2026-11-01 | Plan created from a full read of `EventDriven` and `simulator`. |
| 2026-11-01 | Revision 2: long-only invariant, corporate event process, typing standards, phases renumbered. |
| 2026-11-01 | Revision 3: `Portfolio` (information) and `PortfolioManager` (steward) as two classes. |
| 2026-11-01 | Revision 4: restructured into a plain-English Part 1 and a developer Part 2. Protocols replaced by base classes everywhere. Phase markers, `AdmitNext`, retry and skip events removed; the complete event list now reuses all six EventDriven events. "Bus" replaced by `EventScheduler`. `Sizer` renamed `OrderPlanner`; trade size is decided by the product and the legacy sizers, affordability by `CashAllocator`. `ReviewActor` renamed `PositionReviewer` and built on `PositionAnalyzer` and the existing `RMAction` family. `CashAllocator` family added (`SharedCash`, `CashPerAsset`). Legacy `RiskManager`, `OrderPicker`, `PositionAnalyzer`, cogs and sizers kept behind a compatibility layer. Validation mixin guidance added, and `slots=True` dropped from the standard. Decisions D17 to D19 added. |
| 2026-12-06 | Revision 5: D1 settled (types live here; optional EventDriven re-export later). D12 settled then revised: no mypy; ruff + runtime mixins. Clarified that `event_driven` is not a Simulator replacement — it is a different, event-driven style of backtest. |
| 2026-12-06 | Revision 6: Folded CLASS_DESIGN and stakeholder decisions through Part 1 and Part 2. D18 settled (legacy sizers later). Build order points at the audit thin-slice checklist; Phase 2/3 acceptance is event-loop first, Simulator cross-check optional. |
| 2026-12-06 | Revision 7: D12 revised — drop mypy; keep ruff and runtime validation mixins. |
| 2026-12-06 | Revision 8: `config/` package (like EventDriven/configs). Step 1 bar preload is temporary; fill/mark data later loads on demand (see market_timeseries). Types in use moved into `ids`/`enums`. `CashEntry` is the CashLedger row. New `EventScheduler` is heap-based (not old Queue scheduler). `Trade`/`trade.py` not lifted — use simulator `TradeRecord` + `TradeLedger`. |
| 2026-12-11 | Revision 9: Align Steps 7–9 with the audit checklist. Define picker, product, cash, planner, broker, and review ownership; add option data isolation, next-session review, and the roll and forced-exit workflow. |
| 2026-12-11 | Revision 10: `BacktestMarketData` owns all timeseries for a run and loads on demand (fill, mark, corporate and rate lookups). The book keeps signal data on adjusted prices. The portfolio uses raw prices and converts to adjusted at `StrategySync`. Step 4A added before Step 5. D10 reopened until the loader review. No start-of-run cross-check between the book and BacktestMarketData. BacktestMarketData sits on `MarketTimeseries` from the data manager, not on `retrieve_timeseries`. |
| 2026-12-13 | Revision 11: Step 4A Option A shipped. Fills/marks read `BacktestMarketData` (`chain_spot` default, switchable to `spot`). `load_strategy_bars` for calendar/bar index/signals only. No StrategySync conversion. `EquityPriceSeries` frozen on config; run-scoped lock on `BacktestMarketData`. D10 closed. |
| 2026-12-14 | Revision 12: D10 revised after AAPL check — default `spot`; `chain_spot` raises until stock corporate events. Step 5 stock corporate deferred; option special-div/split remain on the options timeline. |
| 2026-12-14 | Revision 13 (Pre-7): Canonical shared types in this package (`FillDirection` replaces local `Direction`; `TradeID` + `EQ:` equity legs; `EventTypes` / `SignalTypes`). `EventDriven.types` re-exports. Stock fills/positions store `trade_id`. |
| 2026-12-15 | Revision 21: Step 7 real option path closed. ``OptionTimeseriesSource`` loads via ``load_position_data_new``, maps AtTime, fast close, ``OptionUsePrice`` on ``EngineConfig``/BMD. BMD builds default option source; engine passes calendar window + use_price on all market-data paths. Isolation tests for stubbed adapters; shared disk option/position caches remain intentional. |
