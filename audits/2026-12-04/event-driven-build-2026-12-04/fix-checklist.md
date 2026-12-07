# Build checklist — event_driven package (revision 2)

**Parent audit:** [audit.md](./audit.md) (code evidence E1–E13, tooling T1–T7, gaps G1–G3)

**Fix flow (trees):** [fix-flow.md](./fix-flow.md)

**Implementation reports:** append **Implementation report — Step N** to [fix-flow.md](./fix-flow.md) as each step merges.

**Post-completion:** `post-completion.md` is written when Step 4 (foundation gate) merges, not before.

**Goal:** Ship an **event-driven** backtester (signals, orders, fills, and later corporate adjustments as events). Start with long-only stocks on that event loop, then grow book rules, corporate events, converters, and options, without changing live `EventDriven` trading behaviour.

**Not a Simulator replacement.** `Simulator` is a different day-loop style of backtest. Both keep existing. Overlapping long-only stock stories may be **cross-checked** against `Simulator` for confidence; that is a reference check, not the product definition.

**Design authority:** Stakeholder decisions in [audit.md](./audit.md) win first. Then `CLASS_DESIGN.md` over `PLAN.md` on remaining conflicts.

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
7. **Every step leaves the tree green:** `ruff check`, `mypy` on the package, and `pytest trade/tests/event_driven -q` all pass, and earlier acceptance cases still pass.

### Simplifications compared with the design docs

| # | Simplification | Ceiling | Upgrade path |
|---|----------------|---------|--------------|
| S1 | No `MarketEvent` until something listens to it. Data is loaded once before the calendar starts (CLASS_DESIGN), so nothing needs a per-day announcement in the stock path. | A product that loads data lazily each day | Add `MarketEvent` with that product |
| S2 | No `StopEvent`. `WipeoutGuard` returns "stop after today" through the run context, and the engine checks it once per day. | A second source that can stop a run | Promote the flag to an event once two sources exist |
| S3 | No `PositionChangedEvent` in the stock path. Strategy state is synced inside the fill (gap G1). The event is created in Step 9, when `RollCoordinator` needs to hear about outcomes. | Several listeners that need position changes | Already planned for Step 9 |
| S4 | No `PositionReviewer` or `FinalizeRule` for stocks. The engine closes everything on the last day, exactly as `Simulator` does (E10). The reviewer is created in Step 8, with `PositionAnalyzer`. | Stop rules for stocks | `StopRule` arrives with the reviewer |
| S5 | No `DataLoader` registry until a second loader exists. Steps 1–5 read prices from the strategies' own bars through one `StrategyBarsLoader`. | Custom user data before options exist | Step 7 adds `DataRegistry` and `OptionDataLoader` |
| S6 | Liquidity limits, retries, `OrderRejectedEvent` and seeded random cost models are optional and come after options. CLASS_DESIGN fixes fills at the close, and the stock path does not need them. | Realistic small-cap or option fills | Step 11, scheduled on demand |
| S7 | Events are type-checked only when `validate_events=True` (on in tests, off by default). Config and records are always checked (T2). | Silent wrong types in large production runs | Turn it on per run; the cost is measured in Step 1 |
| S8 | Strategies are converted into `SystematicMultiAsset` (`as_book`) after the engine is proven. Steps 1–5 build books by hand in tests. | Callers who only have `StrategyBase` | Step 6 |

---

## Decisions (settled and still open)

| ID | Status | Decision |
|----|--------|----------|
| D1 / G3 | **Settled 2026-12-06** | Shared types live in this package. Optional later: `EventDriven.types` re-exports them for old imports. |
| D12 | **Settled 2026-12-06** | Always type-check. Step 0 installs and wires **mypy** in strict mode for this package (plus ruff and runtime mixins). |
| Framing | **Settled 2026-12-06** | This is an event-driven backtester, not a Simulator replacement. |
| T1 | Open until needed | Property tests use a seeded stdlib `random` loop unless `hypothesis` is approved. |
| T3 | Settled in plan | Test root is `trade/tests/event_driven/`. |
| G1 | Settled in plan | `PortfolioManager` calls `StrategySync` right after applying the fill (E7). |
| S1–S8 | Proposed (explain to stakeholder) | Eight “cut until later” items — leave unused events and registries out until a listener exists. |
| G2 / D18 | **Settled 2026-12-06** | Legacy sizers later. First options build does not wrap `DefaultSizer` / `ZscoreRVolSizer`; revisit after the path runs. |

---

## Step overview

| Step | Name | Ends with | Gate |
|------|------|-----------|------|
| 0 | Harness, type checker, decisions | Scripted cases A–G, optional Simulator cross-check helper, mypy wired, types home recorded | mypy runs; harness green |
| 1 | Walking skeleton | One ticker, no delay, no costs, direct routing, last-day close on the event loop | Case A acceptance |
| 2 | Real stock semantics | Delays, re-check flags, two passes per day, sizing, costs, skips, several tickers | Cases B–E acceptance |
| 3 | Book routing and wipeout | `BookRouting`, `WipeoutGuard` | Cases F–G acceptance |
| 4 | Hardening (**foundation gate**) | Error policy, read-only view, determinism, two runs in one process, invariant loop, public API | A–G green; mypy clean; post-completion doc |
| 5 | Corporate events for stocks | Static source, stock handlers, price basis | Hand-built cases exact; A–G still match |
| 6 | Converters and real corporate data | `as_book`, `DataManagerCorporateEvents` | Converted run equals hand-built run; known split and dividend found |
| 7 | Data registry and option data | `DataRegistry`, `OptionDataLoader`, `MarketData` for options | Custom loader replaces the default; option marks load |
| 8 | Options: open and review | `OptionProduct`, `CashPerAsset`, compatibility shim, `PositionReviewer` + `PositionAnalyzerRule` | Long call and long put run; cash matches the legacy engine |
| 9 | Options: rolls and corporate policy | `RollCoordinator`, `PositionChangedEvent`, option close-on-unsupported-event | Roll under one id; split closes the option |
| 10 | Reporting | `EventDrivenResult` extras, comparison write-up | Written list of expected differences; optional EventDriven re-export later |
| 11 | Optional extras | Liquidity, retries, seeded cost models, expiry, next-open fills | Scheduled one at a time |

---

## Step 0 — Harness, type checker, and decisions

**Why first:** Lock the settled decisions, wire the type checker, and write the scripted cases before any engine code. Optional Simulator cross-checks are a confidence tool for overlapping long-only stories, not proof that this package replaces Simulator.

**Build (by concern)**

| Concern | Asset | Location |
|---------|-------|----------|
| Type checker | Install mypy if missing; add package config (strict) and a CI or Taskfile command for `trade/backtester_/event_driven`. | `pyproject.toml` / `mypy.ini` / Taskfile as fits the repo |
| Types home | Empty or minimal `ids.py` / `enums.py` owned by this package (members arrive when steps need them). Document that EventDriven re-export is optional later. | `trade/backtester_/event_driven/` |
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
| D | Case C with `enforce_open_on_signal=True` and a signal that flips off before its fill bar | Step 2 |
| E | Tight `min_cash` with `buying_power_policy` set to `SKIP` and `SCALE_DOWN` (two runs), plus an open and a close for the same strategy on the same bar | Step 2 |
| F | `SystematicMultiAsset` with a max-open-trades cap, run as `Simulator(book)` | Step 3 |
| G | Leveraged case that hits the wipeout floor | Step 3 |

Cases A–E are plain strategy lists. F and G use a book. When a cross-check against Simulator is used, A–E use `Simulator(list)` and F–G use `Simulator(book)` (E11).

**Tests**

- `test_harness.py`: cross-check helper passes when both sides are the same run; a hand-perturbed equity series fails and names the first divergent date.
- `test_mypy_wired.py` or a Taskfile check: mypy runs clean on the (still tiny) package surface.

**Done when:** mypy is wired, decisions are recorded in `PLAN.md`, the harness is green, and the package owns its types home.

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
| `StrategyBarsLoader` + `MarketData` | classes | Reads `_close`, `_index`, `_dates_map` from the built strategies once before the calendar. `MarketData` is read-only (`close`, `bar_index`, `calendar`). |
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
- mypy clean on the Step 1 surface.

**Done when:** case A acceptance is green, mypy is clean, and there are no more than about ten records and three enums in the package.

**Continue:** Step 2 adds behaviour to these same classes. It should mostly add methods and enum members, not new modules. If Step 2 needs a new module, write down why in its implementation report.

---

## Step 2 — Real stock semantics (cases B–E)

**Goal:** event-driven long-only stocks with delays, sizing, costs, and skips under direct routing.

**Acceptance tests written first:** `test_step2_semantics.py` runs cases B, C, D and E.

**Build (by concern)**

| Concern | Change | Born in this step |
|---------|--------|-------------------|
| Delays (E3) | `BookSignalSource` puts delayed signals on the scheduler at `strategy._index[min(i + tplusn, n - 1)]`. | `SignalConfig.tplusn_override` |
| Re-check (E4) | Delayed signals due today are re-checked with `should_open` / `should_close` when the matching flag is set. | `enforce_open_on_signal`, `enforce_close_on_signal` |
| Two passes per day (E1) | The `SIGNALS` stage first releases delayed signals due today and drains them, then reads today's new decisions and drains those. Each pass sends closes before opens. | `DirectRouting` (a concrete class; its base class waits for Step 3) |
| Sizing | `percent_of_capital`, multiplier, `max_gross_leverage`, `min_cash`, `buying_power_policy`, all through `SharedCash` wrapping `Account.apply_buying_power`. A small private adapter builds the `PendingOrder` that `Account` expects. | `CapitalConfig` (moves the Step 1 fields here) |
| Costs (E5) | `Broker` asks `SharedCash.transaction_costs(notional)` and puts the result on the `FillEvent`. `PortfolioManager` debits the costs as separate ledger entries. | `CashReason.COMMISSION`, `CashReason.SLIPPAGE` |
| Skips | `Account` skip records and planner skips go to `Journal`, and come out as `SkipEvent` rows that are identical to the simulator's. | `SkipReason` members, only those the cases hit |
| Short signals (D9) | A `SHORT` stock signal is skipped with a reason. A `SELL` order larger than the holding raises. | `SkipReason.SHORT_NOT_SUPPORTED` |

**Tests**

- Cases B–E acceptance green; A still green. Optional Simulator cross-checks where useful.
- `test_short_signal_skipped`: a scripted strategy that emits `side=-1` produces no trade and one journal skip.
- `test_two_passes_order`: a delayed close and a new open for different keys on the same day. The journal order matches E1.

**Done when:** A–E acceptance is green and mypy is clean.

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

**Continue:** Steps 5, 6 and 7 can proceed in parallel after this gate, because they touch separate folders (`corporate/`, `adapters.py`, `data/`).

---

## Step 5 — Corporate events for stocks

**Acceptance tests written first:** `test_corporate_stock.py` has hand-built cases. A 2-for-1 split on a held position gives double the units, half the entry price and unchanged cost. A $0.50 dividend on 100 shares credits $50 with reason `DIVIDEND`. A cash merger force-closes at the cash price. A symbol change keeps the strategy key. A delisting closes at the last price.

**Build (by concern)**

| Concern | Asset | Born in this step |
|---------|-------|-------------------|
| Records | `SplitEvent`, `DividendEvent`, `StockDividendEvent`, `MergerEvent`, `SymbolChangeEvent`, `DelistingEvent` (spin-off waits until it is supported). `QuantityScale`, `CashCredit`, `InstrumentSwap`, `ForcedClose`. `CorporateActionRecord`. Each checks its own numbers after the type check. | All of these |
| Price basis (D10) | `PriceBasis` with no default. The stock product config must declare it. Handlers record "not applied" when the prices already include the event. | `PriceBasis`, `StockProductConfig.price_basis` |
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

## Step 7 — Data registry and option data

**Why now:** options are the second data source, so the registry finally has two members (S5).

**Build (by concern)**

| Concern | Asset |
|---------|-------|
| Loader base | Extract `DataLoader` from `StrategyBarsLoader`. |
| Registry | `DataRegistry.register(kind, loader)`, where `kind` is a new `ProductKind` enum with `STOCK` and `OPTION`. |
| Option data | `OptionDataLoader` over `BacktestTimeseries`, created **per run** (T6). |
| Store | `MarketData` gains option quotes and marks. Still read-only. |

**Tests:** a custom stock loader replaces the default and its prices appear in marks; option marks load for a fixed sample contract; parity A–G unchanged.

**Continue:** Step 8, after the G2 decision.

---

## Step 8 — Options: open and review

**Decision at the start (G2):** `LimitsAndSizingCog` builds `DefaultSizer` / `ZscoreRVolSizer` itself (T5). Either keep the cog, so the sizers come along behind the compatibility shim, or run `RiskManager` without the limits cog. Record the choice in `PLAN.md` D18.

**Build (by concern)**

| Concern | Asset | Born in this step |
|---------|-------|-------------------|
| Instruments | `StockInstrument`, `OptionInstrument`, `OptionContract`. Position lots now hold an instrument and its contract size. | All three |
| Product base | Extract `Product` from the stock path, now that `OptionProduct` exists. Add `ProductRouter` (default product, with per-symbol and per-sleeve mapping). | `Product`, `ProductRouter`, `ProductSelection` |
| Option product | `OptionProduct` calls `RiskManager.get_order(OrderRequest)` and turns `NewPositionState` into typed instruments and quantities. Contract size is applied once, in `cash_flow`. | `OptionProduct` |
| Cash base | Extract `CashAllocator` from `SharedCash`; add `CashPerAsset` (weight × capital × (1 − haircut)). | `CashAllocator`, `CashPerAsset` |
| Compatibility shim | Gives legacy code exactly `allocated_cash_map`, `get_underlier_data` and `initial_capital`. A test pins that list. | `LegacyPortfolioShim` |
| Review | `PositionReviewer` at a new `REVIEW` stage after `SIGNALS`. It runs `PositionAnalyzerRule`, and its exits are scheduled for the next trading day, bypassing routing (D17). | `Stage.REVIEW`, `ReviewRule`, `PositionAnalyzerRule` |
| Product checks | A shared conformance test runs for every registered product. | — |

**Tests:** a long call and a long put run end to end; cash for a fixed order matches the legacy engine (no double ×100); two option runs in one process give identical results; a review exit fills on the next trading day; parity A–G unchanged.

**Continue:** Step 9.

---

## Step 9 — Options: rolls and corporate policy

| Concern | Asset | Born in this step |
|---------|-------|-------------------|
| Outcome event | `PositionChangedEvent` (S3), sent by `PortfolioManager` after every applied change. | `PositionChangedEvent`, `PortfolioChange` (`Opened`, `Reduced`, `Closed`, `Adjusted`) |
| Rolls | `RollEvent` from the reviewer; `RollCoordinator` closes, then opens, under one `roll_id` and keeps the `signal_id`. It cancels the roll if the close fails. | `RollEvent`, `RollId` |
| Option corporate events | A dividend on the underlying needs no action. Anything else follows `FLAG_AND_CLOSE` at the last price, with a reason (D11). | Option handler entries |
| Lifecycle | `ContractLifecycleActor` stub: at expiry, close at the last price with `CloseReason.EXPIRY` (`ponytail:` until exercise is built). | `CloseReason.EXPIRY` |

**Tests:** a roll swaps lots under one id; a failed roll close leaves the old position intact; a split on the underlying closes the option with a recorded reason; parity A–G unchanged.

---

## Step 10 — Reporting

| Concern | Asset |
|---------|-------|
| Result | Trade list with dividend income; attribution hooks on `EventDrivenResult`. |
| Comparison | A write-up of expected and unexpected differences versus old option runs and versus Simulator cross-checks where used. |
| Optional later | Re-export shared types from `EventDriven.types` for old imports only. Types already live in this package (D1 settled). |

---

## Step 11 — Optional extras (scheduled one at a time)

Each is its own small pull request with its own acceptance test: liquidity caps with `RetryPolicy` and `OrderRejectedEvent`; seeded random slippage models; `QuoteFill`; next-open fills; exercise; option contract adjustment for splits; spin-offs through `NewPosition`; legacy sizers if G2 deferred them; pay-date dividend receivables; multiple portfolios.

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
| 2026-12-06 | Decisions locked | Types live here; mypy required; not a Simulator replacement |
