# Build checklist — event_driven package (revision 2)

**Parent audit:** [audit.md](./audit.md) (code evidence E1–E13, tooling T1–T7, gaps G1–G3)

**Fix flow (trees):** [fix-flow.md](./fix-flow.md)

**Implementation reports:** append **Implementation report — Step N** to [fix-flow.md](./fix-flow.md) as each step merges.

**Post-completion:** `post-completion.md` is written when Step 4 (foundation gate) merges, not before.

**Goal:** Ship an **event-driven** backtester (signals, orders, fills, and later corporate adjustments as events). Start with long-only stocks on that event loop, then grow book rules, corporate events, converters, and options, without changing live `EventDriven` trading behaviour.

**Not a Simulator replacement.** `Simulator` is a different day-loop style of backtest. Both keep existing. Overlapping long-only stock stories may be **cross-checked** against `Simulator` for confidence; that is a reference check, not the product definition.

**Design authority:** Stakeholder decisions in [audit.md](./audit.md) win first. Then `CLASS_DESIGN.md` over `PLAN.md` on remaining conflicts. The [Steps 7–9 implementation contract](#steps-79--implementation-contract-for-the-legacy-options-path) resolves the first-options-build wiring and behavior within those decisions.

---

## How this plan differs from PLAN.md §1.11

`PLAN.md` builds in layers: all types and enums first (Phase 0), then the scheduler (Phase 1), then everything that trades (Phase 2). That means the dataclasses, enums and config fields are designed before any code has needed them, and nothing runs end to end until the end of Phase 2.

This plan builds in **thin vertical slices**. Each step ends with a working event-driven backtest and its acceptance tests. Where a long-only stock story also runs cleanly on `Simulator`, we may cross-check results for confidence. Types, enums, config fields and base classes are created in the step whose test first needs them, and they live in this package.

### Build rules (apply to every step)

1. **Born when needed.** A dataclass, enum member, config field, or event class is added in the step where a test first needs it. No placeholders and no "we will need this later" fields. Step 1 has fewer than ten records; the rest arrive with the steps that use them.
2. **Base class at the second implementation.** `PLAN.md` §A says every extension point is an abstract base class. We keep that rule but apply it when the second implementation arrives. Until then the single implementation is a concrete class behind one name. `Event` and `Actor` are the exceptions: the engine dispatches on them from Step 1. Extracting a base class later is cheap because there is only one existing subclass to move.
3. **One door for cash from day one.** The base class can wait, but cash discipline cannot. In Step 1 every cash movement goes through `SharedCash`, and the portfolio never changes cash itself. That stops cash handling spreading into the fill paths, which is the retrofit risk `PLAN.md` §1.7 worries about, without designing `CashAllocator` before `CashPerAsset` exists.
4. **Stages and events grow with the steps.** Step 1 has three stages (revalue, signals and orders, end of day) and three events (`SignalEvent`, `OrderEvent`, `FillEvent`). Each later step adds the stage or event it needs, plus a test that pins its position in the day.
5. **The test comes first.** Each step starts by writing its acceptance test, which fails at first. Stock steps may also cross-check overlapping stories against a `Simulator` reference run from Step 0.
6. **Build by concern inside a step,** in this order, as separate commits where practical:
   - (a) pure state and maths, unit-tested with no engine;
   - (b) the worker classes (actors) that wrap that state;
   - (c) engine wiring;
   - (d) the acceptance test passes;
   - (e) docs updated (the `PLAN.md` progress list, this checklist, an implementation report).
7. **Every step leaves the tree green:** `ruff check trade/backtester_/event_driven trade/tests/event_driven` and `pytest trade/tests/event_driven -q` both pass, and earlier acceptance cases still pass.

### Simplifications compared with the design docs

| # | Simplification | Ceiling | Upgrade path |
|---|----------------|---------|--------------|
| S1 | No `MarketEvent` until something listens to it. Data is loaded once before the calendar starts (CLASS_DESIGN), so nothing needs a per-day announcement in the stock path. | A product that loads data lazily each day | Add `MarketEvent` with that product |
| S2 | No `StopEvent`. `WipeoutGuard` returns "stop after today" through the run context, and the engine checks it once per day. | A second source that can stop a run | Promote the flag to an event once two sources exist |
| S3 | No `PositionChangedEvent` in the stock path. Strategy state is synced inside the fill (gap G1). The event is created in Step 9, when `RollCoordinator` needs to hear about outcomes. | Several listeners that need position changes | Already planned for Step 9 |
| S4 | No `PositionReviewer` or `FinalizeRule` for stocks. The engine closes everything on the last day, exactly as `Simulator` does (E10). The reviewer is created in Step 8, with `PositionAnalyzer`. | Stop rules for stocks | `StopRule` arrives with the reviewer |
| S5 | Steps 1–4 read stock prices from the strategies' own bars through `load_strategy_bars`. Step 4A moves fill, mark, corporate and rate data to one `BacktestMarketData`. | Custom user data before options exist | Step 7 adds an `OptionDataLoader` to the `BacktestMarketData` |
| S6 | Liquidity limits, retries, `OrderRejectedEvent` and seeded random cost models are optional and come after options. CLASS_DESIGN fixes fills at the close, and the stock path does not need them. | Realistic small-cap or option fills | Step 11, scheduled on demand |
| S7 | Events are type-checked only when `validate_events=True` (on in tests, off by default). Config and records are always checked (T2). | Silent wrong types in large production runs | Turn it on per run; the cost is measured in Step 1 |
| S8 | Strategies are converted into `SystematicMultiAsset` (`as_book`) after the engine is proven. Steps 1–5 build books by hand in tests. | Callers who only have `StrategyBase` | Step 6 |

---

## Decisions (settled and still open)

| ID | Status | Decision |
|----|--------|----------|
| D1 / G3 | **Settled 2026-12-06** | Shared types live in this package. Optional later: `EventDriven.types` re-exports them for old imports. |
| D12 | **Settled 2026-12-06 (revised)** | No mypy. Use **ruff** plus runtime validation mixins. |
| Framing | **Settled 2026-12-06** | This is an event-driven backtester, not a Simulator replacement. |
| T1 | Open until needed | Property tests use a seeded stdlib `random` loop unless `hypothesis` is approved. |
| T3 | Settled in plan | Test root is `trade/tests/event_driven/`. |
| G1 | Settled in plan | `PortfolioManager` calls `StrategySync` right after applying the fill (E7). |
| S1–S8 | Proposed (explain to stakeholder) | Eight “cut until later” items — leave unused events and registries out until a listener exists. |
| G2 / D18 | **Settled 2026-12-06** | Legacy sizers later. Step 8 assigns sizing to `OptionProduct` and review to `PositionReviewer` with persisted entry limits. The wiring is specified below. |

---

## Step overview

| Step | Name | Ends with | Gate |
|------|------|-----------|------|
| 0 | Harness and decisions | Scripted cases A–G, optional Simulator cross-check helper, types home recorded | harness green; ruff clean |
| 1 | Walking skeleton | One ticker, no delay, no costs, direct routing, last-day close on the event loop | Case A acceptance |
| 2 | Real stock semantics | Delays, re-check flags, two passes per day, sizing, costs, skips, several tickers | Cases B–E acceptance |
| 3 | Book routing and wipeout | `BookRouting`, `WipeoutGuard` | Cases F–G acceptance |
| 4 | Hardening (**foundation gate**) | Error policy, read-only view, determinism, two runs in one process, invariant loop, public API | A–G green; ruff clean; post-completion doc |
| 4A | BacktestMarketData (stock data) | Lazy closes, split history, run-owned cache; chain_spot/spot switch; no StrategySync conversion | Loader acceptance 4A-1 to 4A-6; A–G unchanged |
| 5 | Corporate events for stocks | **Deferred** comprehensive handlers. **Shipped:** `NoCorporateEvents` + `CorporateEventActor` no-op at `CORPORATE` | Empty source; A–G unchanged; full stock/option corp later |
| 6 | Converters and real corporate data | `as_book`, `DataManagerCorporateEvents` | Converted run equals hand-built run; known split and dividend found |
| 7 | Data registry and option data | One run-owned option snapshot view shared by selection, execution, and review | Exact dated snapshots, registry substitution, and cache isolation |
| 8 | Options: orders, fills, and review | Picker adapter, `OptionProduct`, `CashPerAsset`, persisted limits, and review adapter | Selection → sizing → fill → mark → review with exact cash, quantity, and date |
| 9 | Options: rolls, corporate policy, and expiry | `RollCoordinator`, `PositionChangedEvent`, forced closes, and expiry exit | Linked roll outcomes, failure paths, and exactly one forced close |
| 10 | Reporting | `EventDrivenResult` extras, comparison write-up | Written list of expected differences; optional EventDriven re-export later |
| 11 | Optional extras | Liquidity, retries, seeded cost models, expiry, next-open fills | Scheduled one at a time |

---

## Step 0 — Harness and decisions

**Why first:** Lock the settled decisions and write the scripted cases before any engine code. Optional Simulator cross-checks are a confidence tool for overlapping long-only stories, not proof that this package replaces Simulator.

**Build (by concern)**

| Concern | Asset | Location |
|---------|-------|----------|
| Types home | Minimal package + empty `ids.py`. **No enums yet** — `CashReason` / `Direction` / `Stage` / `CloseReason` arrive in Step 1 with the skeleton that needs them. Document that EventDriven re-export is optional later. | `trade/backtester_/event_driven/` |
| Fixtures | Move `_make_dataset` and `_ScriptedStrategy` from `test_simulator.py` into a shared module. Scripted strategies take explicit open and close bar lists, plus `tplusn`, a multiplier and a side. | `trade/tests/event_driven/fixtures.py` |
| Scripted cases | One builder per case A–G. Each returns strategies or book, engine config, and optional Simulator kwargs for a cross-check. | `trade/tests/event_driven/cases.py` |
| Cross-check helper | `assert_close_results(a, b)` compares equity, cash, trades, skips, and open counts to a tight tolerance and reports the first divergent date. Used when a story is meant to line up with Simulator. | `trade/tests/event_driven/cross_check.py` |
| Decisions | Fold stakeholder decisions into `PLAN.md` §1.12 and the changelog. | `PLAN.md` |

**Parity cases defined now (used in Steps 1–3)**

| Case | Shape | First used |
|------|-------|------------|
| A | One ticker, `tplusn=0`, two round trips, `trade_size` fixed, no costs | Step 1 |
| B | Case A with `tplusn=1` | Step 2 |
| C | Two tickers, `percent_of_capital=0.5`, `tplusn=1`, `commission_pct` and `slippage_pct` non-zero | Step 2 |
| D | ~~Removed~~ — `enforce_*` dropped; delayed fills always execute when due | — |
| E | Tight `min_cash` with `buying_power_policy` set to `SKIP` and `SCALE_DOWN` (two runs), plus an open and a close for the same strategy on the same bar | Step 2 |
| F | `SystematicMultiAsset` with a max-open-trades cap, run as `Simulator(book)` | Step 3 |
| G | Leveraged case that hits the wipeout floor | Step 3 |

Cases A–E are plain strategy lists. F and G use a book. When a cross-check against Simulator is used, A–E use `Simulator(list)` and F–G use `Simulator(book)` (E11).

**Tests**

- `test_harness.py`: cross-check helper passes when both sides are the same run; a hand-perturbed equity series fails and names the first divergent date.

**Done when:** decisions are recorded in `PLAN.md`, the harness is green, ruff is clean, and the package owns its types home.

**Continue:** Step 1 imports `cases.case_a` and writes its failing acceptance test first.

---

## Step 1 — Walking skeleton (case A)

**Goal:** the smallest **event-driven** engine that can open, fill, and close one ticker with no delay and no costs, and return a usable result.

**Acceptance test written first:** `test_step1_skeleton.py::test_case_a`. Optional Simulator cross-check is allowed, but the primary proof is the event loop itself.

**Build (by concern, in order)**

**(a) Pure state and maths: no engine, no events.**

| Asset | Kind | Notes |
|-------|------|-------|
| `CashReason` | `StrEnum` | Only `FILL_BUY` and `FILL_SELL` for now |
| `CloseReason` | `StrEnum` | `SIGNAL` and `FINALIZE` (simulator strings, so `trades_df` matches) |
| `Direction` | `StrEnum` | `BUY` and `SELL` |
| `cash_flow(direction, quantity, price, contract_size)` | function | The only place cash sign and contract size are applied (`PLAN.md` §I) |
| `CashEntry` | frozen record | `date`, `amount`, `reason`, `strategy_key` |
| `SharedCash` | concrete class | Wraps simulator `Account`. Methods: `debit`, `credit`, `resolve_notional`, `total_cash`, `ledger`. The only code that changes cash. |
| `Position` | mutable validated dataclass | Strategy key, ticker, units, entry price and date, signal id, multiplier, last price, entry and last index, `MarkPoint` path (E13). One lot is enough until rolls exist. |
| `TradeLedger` | class | Appends simulator `TradeRecord` on open and replaces it on close. Reuses `extremes_from_mark_path`. A list, not a DataFrame (defect 7). |
| `Portfolio` | class | `apply_fill`, `mark`, `close_all_prices`, `check_books`, read properties. Enforces: positive units, no oversell, one open per strategy key, equity = cash + market value, cash = initial + ledger sum. Raises `PortfolioInvariantError`. |

Unit tests: `test_portfolio.py` has one test per invariant and a scripted open, mark and close sequence checked against hand arithmetic. `test_shared_cash.py` checks that every movement writes a ledger entry and that totals match `Account`.

**(b) Engine core and the three events.**

| Asset | Kind | Notes |
|-------|------|-------|
| `Event` | frozen base | `event_id`, `parent_event_id`, `datetime`, `ClassVar priority`. Skips the automatic type check (S7). |
| `SignalEvent`, `OrderEvent`, `FillEvent` | frozen events | Only fields the case A path reads. `FillEvent.commission` and `slippage` are required, with no default (defect 1). |
| `EventScheduler` | class | Heap keyed by `(datetime, priority, sequence)`. Methods: `push`, `pop_due(today)`, `has_due(today)`. Validates on push when asked. |
| `Stage` | `StrEnum` | `REVALUE`, `SIGNALS`, `END_OF_DAY` |
| `Actor` | abstract base | `listens_to`, `on_stage`, `on_event`, `reset`. `on_stage` may return a lazy iterator. |
| `RunContext` | frozen record | `today`, scheduler handle, per-run id counter (no module state). Error policy arrives in Step 4. |
| `Journal` | class | Event log plus skip notes, which convert to simulator `SkipEvent` for `ResultBuilder`. `chain(event_id)` returns the parent chain. |

Unit tests: `test_scheduler.py` checks ordering by date, then priority, then sequence; that future-dated events stay hidden until their day; and that equal keys keep insertion order. `test_engine_loop.py` uses fake actors to check stage order per day and the one-at-a-time rule: an actor yields three events lazily, and the consequences of the first are drained before the second is requested.

**(c) Actors and engine wiring.**

| Asset | Kind | Notes |
|-------|------|-------|
| `load_strategy_bars` + `MarketData` | function + class | Reads `_index` / `_dates_map` from the built strategies once before the calendar. `MarketData` is read-only (`bar_index`, `calendar`). |
| `BookSignalSource` | actor | Stage `SIGNALS`: for each strategy key with a bar today, call `should_open` / `should_close` and emit at most one `SignalEvent`, with an open winning over a close (E2). |
| `StrategySync` | class | Calls `open_action` / `close_action` and returns entry and exit info (G1, E7). Owned by the signal source and handed to the manager. |
| `OrderPlanner` | actor | `SignalEvent` → `OrderEvent`. Skips an open if the key is already held or has no bar (E8). Sizes through `SharedCash.resolve_notional`. |
| `Broker` | actor | `OrderEvent` → `FillEvent` at today's close for buys and at the last mark for sells (E6). Zero costs in Step 1. |
| `PortfolioManager` | actor | `FillEvent` → `Portfolio.apply_fill` → `StrategySync` → `TradeLedger`. Stage `REVALUE`: mark every position. The only writer of the portfolio. |
| `ViewDayRecorder` | `DayRecorder` subclass | `snapshot(ts, portfolio)` reads our portfolio instead of the simulator broker (E12). |
| `EventDrivenBacktest` | engine | Builds the calendar exactly as `Simulator._build_calendar` does, seeds the flat prior day (E9), runs the stages, closes everything on the last day and replaces the last row (E10), then calls `ResultBuilder`. Returns a plain `SimulationResult` for now. |
| `EngineConfig` | pydantic frozen | Only `initial_cash`, `trade_size`, `start_date`, `validate_events`. Fields are added per step. |

**Tests**

- `test_case_a`: the event-driven run completes for case A with expected opens, closes, and equity shape.
- Optional: cross-check case A against Simulator when the story is meant to line up.
- `test_validation_cost`: build 100,000 `FillEvent`s with and without validation and log both timings (D19).
- `test_import_hygiene`: importing the package does not pull in `EventDriven.riskmanager`, and record modules import no actor modules.

**Done when:** case A acceptance is green, ruff is clean, and there are no more than about ten records and three enums in the package.

**Continue:** Step 2 adds behaviour to these same classes. It should mostly add methods and enum members, not new modules. If Step 2 needs a new module, write down why in its implementation report.

---

## Step 2 — Real stock semantics (cases B–E)

**Goal:** event-driven long-only stocks with delays, sizing, costs, and skips under direct routing.

**Acceptance tests written first:** `test_step2_semantics.py` runs cases B, C, D and E.

**Build (by concern)**

| Concern | Change | Born in this step |
|---------|--------|-------------------|
| Delays (E3) | `BookSignalSource` puts delayed signals on the scheduler at `strategy._index[min(i + tplusn, n - 1)]`. | `SignalConfig.tplusn_override` |
| Re-check (E4) | ~~Dropped~~ — no fill-bar signal re-check; `tplusn` delay only | — |
| Two passes per day (E1) | The `SIGNALS` stage first releases delayed signals due today and drains them, then reads today's new decisions and drains those. Each pass sends closes before opens. | `DirectRouting` (a concrete class; its base class waits for Step 3) |
| Sizing | `percent_of_capital`, multiplier, `max_gross_leverage`, `min_cash`, `buying_power_policy`, all through `SharedCash` wrapping `Account.apply_buying_power`. A small private adapter builds the `PendingOrder` that `Account` expects. | `CapitalConfig` (moves the Step 1 fields here) |
| Costs (E5) | `Broker` asks `SharedCash.transaction_costs(notional)` and puts the result on the `FillEvent`. `PortfolioManager` debits the costs as separate ledger entries. | `CashReason.COMMISSION`, `CashReason.SLIPPAGE` |
| Skips | `Account` skip records and planner skips go to `Journal`, and come out as `SkipEvent` rows that are identical to the simulator's. | `SkipReason` members, only those the cases hit |
| Short signals (D9) | A `SHORT` stock signal is skipped with a reason. A `SELL` order larger than the holding raises. | `SkipReason.SHORT_NOT_SUPPORTED` |

**Tests**

- Cases B–E acceptance green; A still green. Optional Simulator cross-checks where useful.
- `test_short_signal_skipped`: a scripted strategy that emits `side=-1` produces no trade and one journal skip.
- `test_two_passes_order`: a delayed close and a new open for different keys on the same day. The journal order matches E1.

**Done when:** A–E acceptance is green and ruff is clean.

**Continue:** Step 3 is the first time a second routing implementation appears, so it is where the `SignalRouting` base class is extracted.

---

## Step 3 — Book routing and wipeout (cases F–G)

**Acceptance tests written first:** `test_step3_book.py` runs cases F and G on the event-driven engine (optional Simulator(book) cross-check).

**Build (by concern)**

| Concern | Change | Born in this step |
|---------|--------|-------------------|
| Routing base | Extract `SignalRouting` from `DirectRouting`, which now has a sibling. | `SignalRouting` |
| Book routing | `BookRouting` copies `BookFillRouter` behaviour: closes through `should_close`; opens collected, `rank_opens` checked for invented or duplicate candidates, dropped candidates journaled in original order, `should_open` asked one at a time with a **fresh context after each fill**, and the hook allowed to change side, signal id and multiplier. Reuses simulator `Veto`, `BookHookError`, `OpenCandidate`. | `BookRouting` |
| Context | `Portfolio.context(ts)` returns simulator `PortfolioContext`. | — |
| Wipeout | `WipeoutGuard` actor at a new `SAFETY` stage after `REVALUE`. When equity is at or below the floor, it closes everything with `CloseReason.WIPEOUT` (bypassing routing), and sets "stop after today" (S2). The engine records the day and skips the last-day close. | `Stage.SAFETY`, `CloseReason.WIPEOUT`, `PolicyConfig.wipeout_floor` |

**Tests**

- Parity F and G; A–E unchanged.
- `test_rank_opens_bad_list_raises`: a book that returns a duplicate candidate raises `BookHookError`.
- `test_wipeout_stops_without_finalize`: the last daily row is the wipeout day, and every trade has `close_reason == "wipeout"`.

**Continue:** Step 4 hardens what exists before anything new is added.

---

## Step 4 — Hardening (foundation gate)

**Why a separate step:** Steps 1–3 prove the event loop for stocks. This step makes the foundation safe to build on, while there is only one product and one cash model to change.

**Build (by concern)**

| Concern | Change | Born in this step |
|---------|--------|-------------------|
| Error policy (D7) | The engine wraps every actor call. With `STOP` it re-raises with the journal parent chain in the message. With `LOG_AND_CONTINUE` it logs at `ERROR`, journals the failure and moves on. | `ErrorPolicy`, `ReportingConfig.error_policy` |
| Read-only view | `PortfolioView` wraps `Portfolio` behind an attribute allow-list, and raises on any attribute assignment. Every actor except `PortfolioManager` now receives the view. | `PortfolioView` |
| Missing prices | A held position with no bar today follows `MissingMarkPolicy` (carry last price forward with a warning, or raise). The default matches the simulator, which skips the mark. | `MissingMarkPolicy` |
| Determinism and isolation | No module-level state. Two runs of the same case in one process give identical results. | — |
| Invariant loop | 500 seeded random open and close sequences, checking the cash and equity identities after every fill. | — |
| Public surface | `__init__.py` exports `EventDrivenBacktest`, `EngineConfig` and nothing else. | — |
| Result type | `EventDrivenResult(SimulationResult)` with an empty `corporate_actions` tuple, so the type exists before Step 5 fills it. | `EventDrivenResult` |
| Reporting | `README.md` table for `EventDriven` versus `event_driven`; `PLAN.md` progress updated. | — |

**Tests:** `test_error_policy.py`, `test_view_read_only.py`, `test_two_runs_one_process.py`, `test_invariant_loop.py`, `test_missing_mark.py`, and parity A–G.

**Done when:** all of the above are green, `post-completion.md` is written with the foundation day-loop diagram, and `/ponytail-review` has been run on the package with its delete findings applied.

**Continue:** Step 4A (BacktestMarketData) comes next. Step 5 needs the loader's return shape, so it waits for Step 4A. Steps 6 and 7 follow the same rule.

---

## Step 4A — BacktestMarketData (stock data)

**Why now:** `BacktestMarketData` gives every price the engine reads for fills, marks, corporate events and rates. Step 5 depends on what this object returns, so it comes first.

**Decided (Option A, 2026-12-13)**

- The `BacktestMarketData` owns accounting prices for a run. Fills and marks read it by **ticker + date**.
- Default series is **`spot`**. **`chain_spot` raises** until stock corporate events exist (AAPL check: spot continuous across splits; chain_spot jumps).
- `equity_price_series` is frozen on `EngineConfig` after construction. `BacktestMarketData.price_series` is locked only between `begin_run` and `end_run`. Mid-run changes raise; before/after a run is allowed.
- No `to_adjusted` and no price conversion at `StrategySync`. The book already has the prices strategies need. Sync receives the fill price as-is.
- `load_strategy_bars` / `MarketData` stay for **calendar, bar index, and signals only**. They leave the fill and mark price path.
- Loads are lazy. Exact-date misses return `None` (no carry-forward). Missing fill price → journal skip. Marks keep `MissingMarkPolicy`.
- No start-of-run book vs market-data cross-check.
- Default production source: `EquityTimeseriesSource` over `MarketTimeseries`. Tests inject `ScriptedMarketDataSource` (ABC source seam, not a Protocol).
- Stock only for now. Option series join in Step 7. D10 closed as Option A.

**Build (by concern)**

| Concern | Asset | Born in this step |
|---|---|---|
| Lookups | `BacktestMarketData` with `close(ticker, date)` and `split_factor(ticker, date)`. Missing → None. | `BacktestMarketData` |
| Series switch | `EquityPriceSeries` on frozen `EngineConfig`; run-scoped lock on `BacktestMarketData` (`begin_run`/`end_run`) | `EquityPriceSeries` |
| Source ABC | `MarketDataSource` with abstract `close` / `split_factor`; `ScriptedMarketDataSource`; `EquityTimeseriesSource` | `trade/backtester_/event_driven/data/` |
| Engine wiring | `FillBroker` and `PortfolioManager` read accounting; bars stay for indices | — |

**Tests**

- 4A-1 Lazy loading; 4A-2 Split history; 4A-3 chain_spot raises / spot supported; 4A-4 Isolation; 4A-5 A–G parity with scripted spot = strategy closes; 4A-6 Missing close → skip.

**Done when:** the 4A tests pass, ruff is clean, and cases A to G are unchanged with scripted accounting.

---

## Step 5 — Corporate events for stocks

**Status: deferred 2026-12-14.** No corporate-event vendor for a full stock path; accounting defaults to `spot` so ordinary splits do not require qty scales. Come back when a source exists — see PLAN § deferred stock corporate events. Option **splits** and **special dividends** stay on the options timeline (Step 9), not this stock step.

**Original acceptance (parked):** `test_corporate_stock.py` has hand-built cases. A 2-for-1 split on a held position gives double the units, half the entry price and unchanged cost. A $0.50 dividend on 100 shares credits $50 with reason `DIVIDEND`. A cash merger force-closes at the cash price. A symbol change keeps the strategy key. A delisting closes at the last price.

**Build (by concern)**

| Concern | Asset | Born in this step |
|---------|-------|-------------------|
| Records | `SplitEvent`, `DividendEvent`, `StockDividendEvent`, `MergerEvent`, `SymbolChangeEvent`, `DelistingEvent` (spin-off waits until it is supported). `QuantityScale`, `CashCredit`, `InstrumentSwap`, `ForcedClose`. `CorporateActionRecord`. Each checks its own numbers after the type check. | All of these |
| Price basis (D10 revised) | Fills/marks default to `spot`; `chain_spot` blocked until stock corporate events. | Revised 2026-12-14 |
| Sources | `NoCorporateEvents` (default) and `StaticCorporateEvents`. The base class is extracted now, because there are two. | `CorporateEventSource` |
| Handlers | One function per event type for stocks, in a dict registry keyed by event type. Unsupported events follow `UnsupportedEventPolicy`. | `UnsupportedEventPolicy` |
| Actor | `CorporateEventActor` at a new `CORPORATE` stage, **before** `REVALUE`. It emits `CorporateAdjustmentEvent` (priority 0). `Portfolio.apply_adjustment` applies it, and `StrategySync` is told about forced closes. | `Stage.CORPORATE`, `CorporateAdjustmentEvent`, `CashReason.DIVIDEND`, `CashReason.MERGER_PROCEEDS`, `CloseReason.CORPORATE` |
| Result | `EventDrivenResult.corporate_actions` and per-strategy dividend income. | — |

**Tests:** the hand-built cases; an entitlement test (a buy on the ex-date gets nothing, a sale on the ex-date is still paid); a price-basis table test; parity A–G with `NoCorporateEvents`.

**Continue:** Step 6 supplies real event data.

---

## Step 6 — Converters and real corporate data

**Build (by concern)**

| Concern | Asset |
|---------|-------|
| Converters | `as_book(source, options) -> SystematicMultiAsset` for `MultiAssetStrategy`, `StrategyBase`, and a list of `StrategyBase`. `AdapterOptions` and `AdapterError`. Copies `tplusn` and replaces `None` with the engine default, logging the change. Re-applies rules (add a public accessor to `RuleFilter`, or mark the private access with `ponytail:`). |
| Corporate data | `DataManagerCorporateEvents` over `DividendDataManager.get_discrete_dividend_schedule` and the helper `split_ratio` column. |
| D13 check | Confirm the ex-date meaning on one ticker with a known split and dividend (for example AAPL around the 2020-08-31 4-for-1 split). |

**Tests:** `test_as_book.py` checks that a converted run equals the hand-built book run, and that open positions or uncopyable settings raise `AdapterError`. `test_dm_corporate.py` is marked as an integration test and is skipped without data access; it finds the known split and dividend on the right ex-dates.

**Continue:** Step 7.

---

## Steps 7–9 — Implementation contract for the legacy options path

Use this section as the build contract for the first options release. It resolves audit G2 within the settled D18 decision to defer the legacy sizers. **Keep** preserves observable behavior, **Change** gives the replacement behavior, and **Defer** identifies an omitted capability and its consequence. Keep all production changes in `trade/backtester_/event_driven/` and tests in `trade/tests/event_driven/`. The legacy source links below are references.

### G2 / D18 — Resolve sizing and review before wiring options

- **Selection belongs to `OptionProduct` through a narrow picker adapter.** Reuse `OrderPicker.get_order()` and its scored-chain implementation. Build its request explicitly. Treat its output as a selected package of legs or a selection failure. The picker's quantity of one is a placeholder. The adapter extracts the instrument identity, legs, and result and discards that quantity.
- **Sizing belongs to `OptionProduct`.** `CashAllocator` supplies an approved open budget in account dollars after the strategy multiplier, pool, cash floor, and buying-power rules. The product sizes in whole packages using the execution-date net close premium and the broker's shared commission schedule. Compute the largest integer quantity whose total debit fits the approved budget. With fixed per-contract-per-leg commission, this is `floor(budget / (net premium × contract multiplier + commission per package))`. The default option multiplier is 100 and the default commission is $0.65 per contract per leg. Each application of the multiplier converts premium units to account dollars exactly once. A zero quantity is a journaled skip.
- **Limits originate from the same option policy used at entry.** Resolve and freeze the position's optional absolute delta cap in underlying-share equivalents, minimum DTE in calendar days, and maximum directional moneyness when planning an open. Defaults are no delta cap, 120 DTE, and 1.15 moneyness. If configured, cap entry quantity at `floor(delta_cap / abs(net package delta × contract multiplier))`. Net package delta is the signed, unscaled sum across legs; a finite zero delta adds no quantity constraint. If a delta cap is active, absent or nonfinite delta makes the open ineligible. Carry the resolved limits on the open order and fill so `PortfolioManager` can persist them on the filled lot. A skipped or failed open creates no limits or position. A roll carries the old lot's policy to its replacement and recalculates size using the replacement snapshot and current buying power.
- **Review belongs to `PositionReviewer` through `PositionAnalyzerRule`.** Use a fresh legacy `PositionAnalyzer` per run with one review-only cog implementing the existing `BaseCog` analysis hook. Its input is a typed projection built from the held lot and its stored limits, the dated option/underlier snapshots, and portfolio state. Translate to legacy analysis records at the adapter boundary. Pass entry date and remaining cost basis, current quantity, cash, current P&L, and signal/symbol total P&L; the legacy `trades` field can be `None`. Invoke analysis per held strategy slot so two slots holding the same contract keep distinct limits and outcomes; the legacy analyzer reconciles by trade ID. Reuse the legacy pure decision helper for DTE, moneyness, and enabled delta review where it fits this contract, using already-resolved snapshot values. The execution date comes from the engine calendar. `PortfolioManager` remains the sole writer of portfolio state.
- **The legacy aggregate `RiskManager.get_order()` and `LimitsAndSizingCog` are bypassed.** That constructor automatically registers a cog that builds the legacy sizers, calculates quantity, and stores the limits its reviewer later reads. The new product and review rule cover all three responsibilities. D18 continues to defer `DefaultSizer`, `ZscoreRVolSizer`, and their cash-memory and Greek-sizing policies. The earlier three-field `LegacyPortfolioShim` is unnecessary for this slice. Keep legacy imports inside the picker, data, and review adapters; convert at those boundaries. [Legacy wiring](../../../EventDriven/riskmanager/new_base.py#L304) · [Sizing and limits](../../../EventDriven/riskmanager/position/cogs/limits.py#L523) · [Analyzer](../../../EventDriven/riskmanager/position/analyzer.py#L306)

## Step 7 — Data registry and option data

**Build first:** an `OptionDataLoader` that plugs into the `BacktestMarketData` from Step 4A, and the read-only option view of `MarketData`. Stock closes already come from BacktestMarketData. Create one option loader and one derived-snapshot store per run. The picker adapter, product, broker, and reviewer get the same dated market-data view. Load option data lazily for the execution or review session. An exact-date snapshot identifies the canonical contract package and date and contains net close premium, bid/ask/spread when available, unscaled net Greeks, each leg's expiry and strike for that date, and spot and chain spot. A close and a mark use the same net premium basis. Calculate spread marks and Greeks from all legs together. Missing required legs make the snapshot unavailable.

| Legacy branch | Disposition | New owner and contract |
|---|---|---|
| `pre_run_setup()` → risk and market-data cache clears, then scheduler starts | **Change** | `EventDrivenBacktest` creates fresh run state and derived caches, then fresh picker and reviewer instances when Step 8 adds them. Key option snapshots by canonical package and session inside the run. Provider caches for raw data may be reused through existing provider APIs. Run setup must never clear a live/shared legacy cache or use its adjusted-strike store as run state. |
| `HistoricTradeDataHandler` seeds trades-frame signals and `MarketEvent` | **Defer** trades-DataFrame input and a daily announcement | `as_book` / `SystematicMultiAsset` supply decisions. The engine calendar and `MarketData` supply session data. A trades frame is rejected clearly at input. Introduce a daily announcement only when a consumer needs it. |
| `BacktestTimeseries.calculate_option_data()`, per-leg generation, `MarketTimeseries.get_at_index()`, `get_at_time_position_data()` | **Keep** dated price, spread, Greeks, and underlier semantics. **Change** storage and ownership | `OptionDataLoader` adapts the existing market/option data providers and reuses tested leg-loading calculations such as `load_position_data_new()` with a run-owned cache. Avoid constructing a legacy owner that writes to or clears shared derived caches. Ordinary fills require an exact-date valid premium. A mark with no row follows `MissingMarkPolicy`; any carried mark includes its actual observation date. A carried mark never silently becomes a regular executable quote or a current-day review input. |
| Split and special-dividend adjustments in per-leg series and review | **Keep** dated inputs and consistent price/strike basis. **Change** held-contract treatment in Step 9 | Preserve dated strikes and chain spot on the correct basis. Keep data normalization separate from position mutations. Step 9 owns the forced-close behavior for unsupported adjustments. |

**Acceptance — `test_step7_option_data.py`**

- **7A — Loading and substitution.** The stock loader still substitutes through the registry. A stock-only run initializes no option loader. An option fixture uses injected providers and loads no option package until first requested.
- **7B — Exact snapshot.** Two signed legs give the expected net premium and delta, leg expiries and strikes, spread, and chain spot. Quote, mark, and review reads agree for the same package and session and share one derived load. A missing leg or missing date makes executable data unavailable. If the mark policy carries a price, it retains its original observation date.
- **7C — Isolation.** Run two overlapping fixtures in the same process with the same package and timestamp but different provider values and run windows, then repeat the first. Results match each fixture. Existing shared/live derived-cache contents survive all three runs. A–G remain green.

**Continue:** Step 8 builds on this interface. Use scripted providers in acceptance tests; real data access can have a supplemental integration test.

## Step 8 — Options: orders, fills, and review

Add `OptionProduct`, typed option contracts and leg packages, `ProductRouter`, `CashPerAsset`, and the `REVIEW` stage. An option instrument carries a canonical package ID, signed legs, each leg's expiry/right/strike, and its contract multiplier. `OrderEvent` and `FillEvent` carry that instrument, positive integer package quantity, strategy key, signal ID, effect, direction, execution session, and parent linkage. Option opens also carry the resolved limits and approved cash budget. Keep the stock path's existing record behavior. New fields must be typed and consumed by an acceptance case.

### Order generation through settlement

1. **Decision and due date.** `SystematicMultiAsset` supplies decisions. After marks and safety, `BookSignalSource` uses the existing delay mechanism to release due intents, then emits new decisions. Within each pass closes finish before openings, with deterministic ordering and the resulting cash visible to the next order. Positive option delays count forward on the engine's valid session calendar. If the due session does not exist within the run, journal it as out of range, without clamping. T+0 means today's close. Review sells due today drain before the strategy passes. At the final session, the engine can finalize held options at that close when enabled, suppress new opens, and save the resulting state. With finalize disabled, valid due orders can still execute and positions can remain open. A positive-delay decision on the final session has no execution date.
2. **Admission and package selection.** `OrderPlanner` applies routing and validates the effect and direction. An ordinary option open buys a call package for a LONG thesis or a put package for a SHORT thesis. Both orders are BUY; a vertical is one long net-debit package with a short leg. Reject a genuine short position. An already-open strategy slot gets a journaled skip; separate slots may hold the same symbol or package. Compute the effective ceiling in premium units as the minimum of the configured scoring ceiling, any explicit signal/product premium cap, and approved dollar budget divided by the multiplier. Use that ceiling as the legacy picker's premium-unit cash and max-close inputs, with `is_tick_cash_scaled=False`; retain the full approved dollar budget separately for sizing. A date-matched preset is tried first and passes the same package and actual-quote checks. Otherwise use the legacy chain filters, Greeks/IV enrichment, naked/vertical pairing and scoring. If enabled, the hybrid fallback tries the opposite structure once. Evaluate on the execution date and use a stable contract-ID tie-break for equal scores. The picker adapter takes the chain provider as a test seam. A selection failure journals a reason and creates no order. Test the real picker against a fixed chain by substituting its provider inputs.
3. **Price, size, emit.** `OptionProduct` reads the exact execution-date option snapshot. Validate a finite positive net close and the effective premium cap for opens. Apply the sizing and limits rules above. Only then does `OrderPlanner` emit an executable option order. Ordinary closes and review reductions resolve the existing lot by slot and signal ID and use its contract and current held quantity, without selecting again. A CLOSE exits the whole remaining lot; an ADJUST sells only the reduction still required. At due time, a missing or different target lot makes a scheduled risk instruction stale and journaled. An invalid oversell fails validation. Carry a target lot identity on scheduled risk work and an allowed remaining quantity on ADJUST so intervening sales reduce the amount to sell.
4. **Execute and settle.** `Broker` checks the current executable quote, the approved open budget against the current pool for a BUY, and the order's quantity. Ordinary orders fill all sized packages at the close or skip without a fill if validation fails. Commission is explicit and based on quantity and leg count; initial option slippage is zero. Premium notional is `cash_flow` at the option multiplier and commission is a separate cash-ledger entry. `PortfolioManager` applies the fill once, updates cost basis, cash, positions and realized/unrealized P&L, and invokes `StrategySync` before the next admission. A partial sale retains the remaining entry basis and leaves the strategy open. A full close clears the strategy position. Keep signal-level P&L across option package changes. The journal records the linked signal/order/fill or the skip and one final daily snapshot.
5. **Review and schedule.** After regular orders and fresh close marks, `PositionReviewer` applies the frozen limits to each held lot. Use the earliest leg expiry for DTE, and compare chain spot/dated strike for calls and dated strike/chain spot for puts against the moneyness limit. A DTE or moneyness breach takes precedence over a delta reduction. For configured delta, compare `abs(net package delta × multiplier × open quantity)` with the cap. Schedule the sell needed to reach the allowed quantity, including a full close if it is zero. HOLD creates no event. CLOSE and ADJUST execute at the next valid engine session's close, bypass book approval and recheck target identity and remaining quantity at execution. If market inputs required for review are missing, journal that review is unavailable and apply the error policy. An action with no future session is journaled and handled by the final-session rule. Step 8 records ROLL decisions without orders; Step 9 consumes them.

### Legacy branch crosswalk

| Legacy branch from `run()` | Disposition | New owner |
|---|---|---|
| T+0 pre-signal and T+n post-review strategy calls, queue empty → marks/review → advance date | **Change** | Engine stages plus `BookSignalSource` drive decisions and settlement as specified above. `PositionReviewer` runs once per session. The heap and ordered passes replace recursive requeue and same-symbol-only conflict checks. An empty stage advances normally; once the calendar is exhausted the run returns its result. An unsupported incoming event is journaled under the error policy. |
| `SIGNAL` → `analyze_signal()` → `create_order()` / close path | **Keep** option thesis, selection, affordability, and held-contract closes. **Change** duplicate-open, holiday, failed-pick, and unusable-close retry behavior | `OrderPlanner`, `OptionProduct`, and the picker adapter. Off-calendar due dates are excluded by the engine. Skip ordinary opens/closes with a reason on failure; keep an unfilled close's position intact. No implicit next-day retry. |
| `ORDER` → `execute_order()`, level-1 quantity haircut, level-2 reschedule, randomized/fixed/spread slippage | **Change** to close premium and explicit per-leg fee. **Defer** liquidity haircuts, resubmission, and option slippage models to Step 11 | `Broker` validates and either emits one fill or journals failure. Picker spread filters still apply during selection. |
| `FILL` → `update_fill()` → ledger, strategy hooks, and repeated `update_timeindex()` | **Keep** synchronous state and cash updates and review's access to fresh state. **Change** reporting shape | `PortfolioManager`, `StrategySync`, and `Journal`. Mark per stage and save one end-of-day row; use the post-fill ledger and snapshots to expose per-fill activity. |
| Queue drain → `analyze_positions()` / `extract_events()`; force final-day CLOSE; fetch or dispatch errors | **Change** | `PositionReviewer` maps actions and owns next-session risk exits. Engine owns finalization, terminal boundaries, and stop/log-and-continue. Catch failures at the actor boundary and journal the event and parent. A failed event must never be redrained indefinitely. |
| `ROLL` / `EXERCISE` dispatch | **Defer** roll execution to Step 9, exercise and assignment to Step 11 | Step 8 journals a roll recommendation. No exercise fill is emitted. Step 9 adds an expiry exit. |

### Acceptance — `test_step8_option_orders.py` and `test_step8_option_review.py`

- **8A — Real entry-to-review path.** Drive a scripted opening decision through the actual planner, picker on a fixed chain, broker, portfolio, and reviewer. With $350 approved cash, a one-leg package at 1.00, multiplier 100, $0.65 per leg, delta 0.40 and cap 150, require exactly 3 contracts, $301.95 debit and $48.05 cash. Mark at 1.20 with delta 0.60 on a later session; with 3 held the review schedules a one-contract sell at the next valid session's close. At 1.25 it credits $124.35 net, leaves 2 contracts, $172.40 cash, and a still-open strategy. Assert the selected package, event chain and dates, remaining cost basis of $201.30, realized P&L of $23.70, and one daily row per session. Keep DTE and moneyness inside their limits in this fixture.
- **8B — Picker branches and admission.** Exercise a naked call, a SHORT-thesis long put, a net-debit vertical, a date-matched and stale preset, and hybrid fallback on/off. Assert the picked legs, directions, cap at both selection and executable-quote checks, and per-leg fee for the vertical. Contract identity stays fixed for closes. Verify no order/fill for genuine short, existing slot, no candidate, insufficient cash, missing required delta, or an invalid open quote; assert one relevant journal reason per failure. Two slots holding the same package receive independent limits and review decisions.
- **8C — Ordering and end of run.** Run T+0 and T+2 across a holiday, with due closes and a same-day new open. Assert review sells first, then due intents, then new intents; each close funds only later admissions. Assert finalization on/off, expiry/range checks on scheduled work, that no positive-delay order is clamped to the last day, and one final snapshot under both policies.
- **8D — Review mapping and failure.** Cover HOLD, a negative ADJUST, full liquidation when the allowed quantity reaches zero, DTE or moneyness ROLL recommendation, missing review inputs, and a queued exit whose lot has already closed or changed. Verify next-session timing independent of strategy T+n, no stale instruction against a replacement lot, and no synthetic exercise fill.
- **8E — Accounting and error handling.** For a fixed order and matching input costs, compare normalized legacy cash flow and new cash flow to catch double ×100. Assert long call and long put complete round trips, both cash policies, zero-quantity rejection, failed event handling under both error policies, deterministic reruns, and A–G regressions.

**Done when:** the above gate passes without constructing the legacy aggregate risk manager or loading its sizers.

## Step 9 — Options: rolls, corporate policy, and expiry

| Legacy or new branch | Disposition | New owner and contract |
|---|---|---|
| `ROLL` → `execute_roll()` → sell → `get_event_ancestor()` → `execute_roll_buy()` | **Keep** close then reopen, one signal ID. **Change** correlation and failure semantics | `PositionReviewer` schedules a roll for the next valid session. `RollCoordinator` identifies the old package and lot, assigns one `roll_id`, and routes a SELL through the same planning and broker flow as a close. It waits for `PositionChangedEvent.Closed` on that lot, then sends an opening intent through the Step 8 selection/price/sizing path with the original thesis and signal ID. The old sale proceeds are posted before sizing the replacement. The replacement follows normal open admission. Filter the old package out before choosing the top candidate, including on hybrid fallback. If only the old package qualifies, the replacement is unavailable. A failed close leaves the lot in place. A partial reduction leaves the remaining lot and emits no replacement. A failed replacement leaves the strategy flat and is journaled under the same roll ID. Repeated or unrelated outcome events never submit another replacement. |
| Fill → strategy plus roll outcome | **Keep** fill-driven updates. **Change** event payload | `PortfolioManager` emits one typed `PositionChangedEvent` only after cash, holdings, P&L, and strategy state have been updated. Include lot identity, before/after quantity, parent event and roll ID where relevant. A successful roll links both legs and their fees in the journal and retains total P&L under the signal ID. |
| Corporate event on the underlier | **Change** to explicit handling | `CorporateEventActor` leaves an ordinary dividend to the data/model inputs and makes no portfolio cash change for the option holder. A split, special dividend requiring a contract adjustment, or another unsupported contract event closes at the most recent valid marked premium at or before the event, records the source mark date and reason, and cancels outstanding work for that lot. This is an explicit forced-exit policy. If there is no valid prior mark, apply the error policy and journal an unresolved position. |
| `EXERCISE` → exercise fill, broken in the old engine; expiring position | **Defer** exercise, assignment, and contract conversion to Step 11. **Change** expiry behavior now | `ContractLifecycleActor` closes held packages no later than the first leg's last tradable engine session on or before expiry. Use that session's valid close; otherwise use the last valid mark with its observation date recorded. With neither, apply the error policy and journal the unresolved lot. Never open a package after its last tradable session. Forced closes still go through Broker and PortfolioManager. Carry the forced-close reason and, when used, the fallback mark and observation date on the order so the broker can make the dated-mark exception explicit. For the same lot, process corporate forced closes first, then expiry, then finalization; all run before pending review/roll work for that lot. Full closure invalidates the remaining work. |

**Acceptance — `test_step9_option_rolls_and_lifecycle.py`**

- **9A — Successful roll.** A DTE or moneyness action on day D reaches the next valid session. Assert the old sell, cash credit and full-close outcome occur before the new pick/size/buy. Exactly one replacement opens under the original signal ID and one roll ID. New position limits exist, quantities reflect current buying power, and P&L includes both packages and all fees.
- **9B — Failures and duplicate outcomes.** A failed close leaves the old lot intact, a partial close leaves only the remaining lot, and neither reaches replacement selection. A rejected replacement after a full close leaves the strategy flat. Duplicate/unrelated outcomes produce no extra order. The normal broker is all-or-skip in this slice; inject a partial outcome directly into the roll-coordinator test.
- **9C — Corporate/expiry priority.** A normal dividend leaves quantity and cash alone. A split forces exactly one close at the recorded mark and invalidates a same-lot queued roll. A contract expiring between trading sessions exits on the last tradable session, including fallback to a dated prior mark, and produces no exercise or assignment fill. A missing last mark exercises the configured failure policy. Expiry/finalize overlap produces one close.
- **9D — Regression.** Steps 7–8 and stock A–G remain green. The journal links signal, roll, close and replacement outcomes even when the replacement fails. Capture the declared behavior changes for Step 10's comparison while validating the tests.

---

## Step 10 — Reporting

| Concern | Asset |
|---------|-------|
| Result | Trade list with dividend income; attribution hooks on `EventDrivenResult`. |
| Comparison | A write-up of expected and unexpected differences versus old option runs and versus Simulator cross-checks where used. |
| Optional later | Re-export shared types from `EventDriven.types` for old imports only. Types already live in this package (D1 settled). |

---

## Step 11 — Optional extras (scheduled one at a time)

Each is its own small pull request with its own acceptance test: liquidity caps with `RetryPolicy` and `OrderRejectedEvent`; seeded random slippage models; `QuoteFill`; next-open fills; exercise; option contract adjustment for splits; spin-offs through `NewPosition`; legacy sizers deferred by D18; pay-date dividend receivables; multiple portfolios.

---

## When a cross-check or acceptance case fails

1. Use the first divergent date the helper reports, or the journal for the failing day.
2. For Simulator cross-checks, print both journals side by side. Remember the engines are different styles; only treat a mismatch as a bug when the story was meant to line up.
3. Check the evidence table E1–E13 for an ordering or price rule the step missed.
4. Fix the event-driven engine when its own acceptance contract failed. If Simulator differs for a good reason, record that as an expected difference.

---

## How to continue after each step

1. Tick the step's boxes here and add a progress-log row.
2. Append **Implementation report — Step N** to `fix-flow.md`, covering the types born, the files touched, the test command, and the acceptance mapping.
3. Update `PLAN.md` §1.11 and the changelog in the same change.
4. Run `/ponytail-review` on the step's diff.
5. Commit through the commit-strategy skill, with one commit per concern (a)–(e) where practical.
6. Start the next step by writing its acceptance test.

---

## Out of scope (EPIC)

- Everything listed in Step 11.
- Short positions for any product.
- Moving cash between pools.

## Ops cleanup

- [ ] Confirm D13 on a real ticker (Step 6).
- [ ] Fold `CLASS_DESIGN.md` and stakeholder decisions into `PLAN.md` (Step 0).
- [ ] `README.md` table for three engines: live EventDriven, new event_driven, and Simulator (Step 4).
- [ ] Optional later: EventDriven.types re-exports new type homes.

---

## Progress log

| Date | Steps done | Notes |
|------|------------|-------|
| 2026-12-04 | Plan revision 2 | Vertical slices; types born when needed; delays and costs moved to Step 2 |
| 2026-12-06 | Decisions locked | Types live here; no mypy; not a Simulator replacement |
| 2026-12-06 | D12 revised | Drop mypy; keep ruff + runtime mixins |
| 2026-12-06 | Step 0 harness | Fixtures, cases A–G, cross-check helper, package stub without enums; harness green |
| 2026-12-06 | Step 1 skeleton | EventDrivenBacktest walking skeleton; case A + Simulator cross-check green |
