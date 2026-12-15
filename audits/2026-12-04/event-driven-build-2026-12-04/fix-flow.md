# Build flow — event_driven package (revision 2)

**Audit:** [audit.md](./audit.md) · **Checklist:** [fix-checklist.md](./fix-checklist.md)

**Implementation reports:** append only below. The trees and the type-birth table are frozen once Step 1 coding starts; changes after that go into an implementation report.

---

## Step dependency tree

```mermaid
flowchart TD
  S0[Step 0 Golden harness and decisions] --> S1[Step 1 Walking skeleton case A]
  S1 --> S2[Step 2 Stock semantics cases B to E]
  S2 --> S3[Step 3 Book routing and wipeout cases F G]
  S3 --> S4[Step 4 Hardening - foundation gate]
  S4 --> S4A[Step 4A BacktestMarketData stock]
  S4A --> S5[Step 5 Corporate stocks]
  S4 --> S6[Step 6 Converters and DM corporate data]
  S4 --> S7[Step 7 Data registry and option data]
  S5 --> S6
  S7 --> S8[Step 8 Options open and review]
  S5 --> S9[Step 9 Rolls and option corporate policy]
  S8 --> S9
  S9 --> S10[Step 10 Reporting]
  S6 --> S10
  S10 --> S11[Step 11 Optional extras]
```

Step 4A (BacktestMarketData) runs next, because Step 5 needs its loader contract. After Step 4A, Steps 5 and 7 can run in parallel, because they touch separate folders. Step 6's converter half can also start right after Step 4; only its corporate-data half needs Step 5.

---

## Day loop growth by step

Stages are added when a step needs them, so the day gets longer as the build proceeds.

```mermaid
flowchart LR
  subgraph step1 [Step 1 and 2]
    R1[REVALUE] --> G1[SIGNALS two passes] --> E1[END_OF_DAY]
  end
  subgraph step3 [Step 3]
    R3[REVALUE] --> W3[SAFETY] --> G3[SIGNALS] --> E3[END_OF_DAY]
  end
  subgraph step5 [Step 5]
    C5[CORPORATE] --> R5[REVALUE] --> W5[SAFETY] --> G5[SIGNALS] --> E5[END_OF_DAY]
  end
  subgraph step8 [Step 8 onward]
    C8[CORPORATE] --> R8[REVALUE] --> W8[SAFETY] --> G8[SIGNALS] --> V8[REVIEW] --> E8[END_OF_DAY]
  end
```

---

## Type-birth table

Each type, enum, event and base class is created in exactly one step. If a step needs something that is not on its row, the implementation report says why.

| Step | Records and state | Enums (members) | Events | Base classes extracted |
|------|-------------------|-----------------|--------|------------------------|
| 1 | `CashEntry`, `Position`, `TradeLedger`, `Portfolio`, `SharedCash`, `MarketData`, `RunContext`, `Journal`, `EngineConfig` (four fields) | `CashReason` (FILL_BUY, FILL_SELL), `CloseReason` (SIGNAL, FINALIZE), `Direction`, `Stage` (3) | `Event`, `SignalEvent`, `OrderEvent`, `FillEvent` | `Event`, `Actor` |
| 2 | `CapitalConfig`, `SignalConfig` | `CashReason` (+COMMISSION, SLIPPAGE), `SkipReason` (members the cases hit) | — | — |
| 3 | `PolicyConfig` | `Stage` (+SAFETY), `CloseReason` (+WIPEOUT) | — | `SignalRouting` |
| 4 | `PortfolioView`, `ReportingConfig`, `EventDrivenResult` | `ErrorPolicy`, `MissingMarkPolicy` | — | — |
| 5 | Corporate events (6), adjustments (4), `CorporateActionRecord`, `StockProductConfig` | `PriceBasis`, `UnsupportedEventPolicy`, `Stage` (+CORPORATE), `CashReason` (+DIVIDEND, MERGER_PROCEEDS), `CloseReason` (+CORPORATE) | `CorporateAdjustmentEvent` | `CorporateEventSource` |
| 6 | `AdapterOptions` | — | — | — |
| 7 | — | `ProductKind` | — | `DataLoader` |
| 8 | `StockInstrument`, `OptionInstrument`, `OptionContract`, `ProductSelection`, `LegacyPortfolioShim` | `Stage` (+REVIEW) | — | `Product`, `CashAllocator`, `ReviewRule` |
| 9 | `PortfolioChange` family, `RollId` | `CloseReason` (+EXPIRY) | `PositionChangedEvent`, `RollEvent` | — |
| 11 | On demand | On demand | `OrderRejectedEvent`, `ExerciseEvent`, `MarketEvent` if a lazy product needs it | `FillModel` if `QuoteFill` is built |

---

## Parity cases and where they gate

```mermaid
flowchart TD
  A[Case A one ticker t0] --> ST1[Step 1 gate]
  B[Case B t plus 1] --> ST2[Step 2 gate]
  C[Case C two tickers costs percent sizing] --> ST2
  D[Case D enforce open on signal] --> ST2
  E[Case E cash floor skip and scale down] --> ST2
  F[Case F book with max open cap] --> ST3[Step 3 gate]
  G[Case G wipeout] --> ST3
  ST1 --> REG[Regression suite run on every later step]
  ST2 --> REG
  ST3 --> REG
```

---

## Risk to the step that prevents it

```mermaid
flowchart TD
  subgraph risks [Risk]
    R1[Cash changed outside one door]
    R2[Types designed before use]
    R3[Event ordering bugs on stock path]
    R4[Price basis guessed]
    R5[Legacy option caches bleed across runs]
    R6[Treating this as a Simulator clone]
  end
  subgraph guards [Where it is prevented]
    P1[Step 1 SharedCash is the only cash writer]
    P2[Born when needed rule and type-birth table]
    P3[Step 0 harness plus evidence E1 to E13]
    P4[Step 5 PriceBasis has no default]
    P5[Step 7 and 8 per-run objects and two-run test]
    P6[Framing settled: event-driven, not a Simulator replacement]
  end
  R1 --> P1
  R2 --> P2
  R3 --> P3
  R4 --> P4
  R5 --> P5
  R6 --> P6
```

---

## Target day after Step 8

```mermaid
sequenceDiagram
  participant Eng as Engine
  participant Corp as CorporateEventActor
  participant PM as PortfolioManager
  participant Guard as WipeoutGuard
  participant Sig as BookSignalSource
  participant Plan as OrderPlanner
  participant Br as Broker
  participant Rev as PositionReviewer
  participant J as Journal

  Eng->>Corp: CORPORATE stage
  Corp->>PM: CorporateAdjustmentEvent
  Eng->>PM: REVALUE stage marks at close
  Eng->>Guard: SAFETY stage equity floor
  Eng->>Sig: SIGNALS pass 1 delayed signals due today
  Sig->>Plan: SignalEvent
  Plan->>Br: OrderEvent one at a time
  Br->>PM: FillEvent
  PM->>Sig: StrategySync open or close action
  Eng->>Sig: SIGNALS pass 2 new decisions
  Eng->>Rev: REVIEW stage exits scheduled next day
  Eng->>PM: END_OF_DAY check books
  Eng->>J: daily snapshot
```

---

## Implementation reports

| Report | Status | Completed |
|--------|--------|-----------|
| Step 0 | done | 2026-12-06 |
| Step 1 | done | 2026-12-06 |
| Step 2 | pending | |
| Step 3 | pending | |
| Step 4 | pending | |
| Step 4A | done | Option A: chain_spot default, spot switch, no StrategySync conversion |
| Step 5 | pending | |
| Step 6 | pending | |
| Step 7 | pending | |
| Step 8 | pending | |
| Step 9 | pending | |
| Step 10 | pending | |

<!-- Append "### Implementation report — Step N" sections below as steps merge. -->

### Implementation report — Step 0

**What shipped.** Package stub (`__init__.py`, empty `ids.py`) with no enums. Shared `ScriptedStrategy` / `make_dataset` under `trade/tests/event_driven/fixtures.py`. Cases A–G in `cases.py`. `assert_close_results` + `perturb_equity` in `cross_check.py`. Harness tests in `test_harness.py`. `test_simulator.py` now imports the shared fixtures.

**Enums deferred.** `CashReason`, `Direction`, `Stage`, and `CloseReason` wait for Step 1 with the walking skeleton.

**Verification.** `pytest trade/tests/event_driven/test_harness.py -q` → 12 passed. `pytest trade/tests/test_simulator.py -q` → 28 passed. `ruff check` on the touched packages → clean.

### Implementation report — Step 1

**What shipped.** Walking skeleton under `trade/backtester_/event_driven/`: enums, cash, portfolio, events, scheduler, actors, `EventDrivenBacktest`, `EngineConfig`. Case A opens/closes on the event loop and matches Simulator via `assert_close_results`.

**Verification.** `pytest trade/tests/event_driven/ -q` → 14 passed (harness + Step 1). `ruff check` → clean.
