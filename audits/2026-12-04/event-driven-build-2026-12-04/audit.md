# Audit — event_driven greenfield build — 2026-12-04

**Environment:** QuantTools branch workspace · package path `trade/backtester_/event_driven/` · status **design only, no code yet**

**Primary evidence:** [`PLAN.md`](../../../trade/backtester_/event_driven/PLAN.md), [`CLASS_DESIGN.md`](../../../trade/backtester_/event_driven/CLASS_DESIGN.md), existing `trade/backtester_/simulator/`, `EventDriven/`, `trade/backtester_/systematic/`

**Scope:** Turn the living design into an ordered, concern-separated build with per-phase assets and acceptance tests. Follow-up: **[fix-checklist.md](./fix-checklist.md)**.

**Numbering:** "Phase N" in this audit means `PLAN.md` §1.11 phases. The build order is the checklist's Steps 0–11. Old phases map to new steps as follows: Phases 0–2 become Steps 0–2 (types are created inside them); Phase 3 becomes Step 3; the hardening Step 4 is new; Phase 5 becomes Step 5; Phase 6 becomes Step 6; Phase 7 becomes Steps 7–9; Phase 8 becomes Step 10; Phases 4 and 9 become Step 11.

**Fix already in tree (verify deployed):** None. Only markdown design docs exist under `event_driven/`.

---

## Executive summary

We need a new **event-driven** backtester beside the live `EventDriven` package. It is a different kind of backtest from `Simulator`: the new engine revolves around events (signals, orders, fills, and later corporate adjustments). `Simulator` does not. The two can share strategies and can be cross-checked on overlapping long-only stock stories, but the new package does **not** replace `Simulator`.

The design is settled enough to build: long-only stocks first on the event loop, then book rules, corporate events, converters, and options via lifted legacy machinery. Types live in the new package from the start. A type checker is required from Step 0.

The two design docs disagree in a few places. **`CLASS_DESIGN.md` wins** until `PLAN.md` is folded forward, except where stakeholder decisions below override both. The primary risk is building cash, portfolio mutation, and data loading the wrong way early — those three concerns are hard to retrofit.

---

## Stakeholder decisions (2026-12-06)

| ID | Decision |
|----|----------|
| D1 / G3 | Shared types live in `trade/backtester_/event_driven/`. Do not keep the source of truth in `EventDriven.types`. Optional later: re-export from `EventDriven.types` for old imports. |
| D12 | Always run a type checker on this package. Step 0 installs and wires **mypy** (strict) if it is missing. Runtime `typeguard` mixins stay as well. |
| Framing | `event_driven` is not a Simulator replacement. It is an event-driven backtester. Simulator stays for its own day-loop style. |

---

## Primary code defect

Not a defect: **missing package**. The first change is Step 0: install or wire the type checker, record settled decisions, and build a scripted reference harness (including optional Simulator cross-checks). The first engine code is Step 1: a walking skeleton that runs the event loop for one ticker. Types are created in the step that first needs them, and they live in this package.

**Location:** `trade/tests/event_driven/` (Step 0), then `trade/backtester_/event_driven/` (Step 1 onward)

**Default patch scope:** one step per pull request. Steps 0–10 are sequenced `P0-code` for this EPIC because the user asked for the full build plan; Step 11 is `EPIC`.

---

## Resolution (tiered)

| Action | Tier | Location | Notes |
|--------|------|----------|-------|
| Step 0 harness, type checker, decisions | `P0-code` | tests + mypy config + `ids`/`enums` home | Types owned here; mypy required |
| Step 1 walking skeleton | `P0-code` | portfolio, cash, scheduler, three events, five actors, engine | Case A event-loop path |
| Step 2 real stock semantics | `P0-code` | same classes | Delays, re-check, two passes, sizing, costs (E1–E5) |
| Step 3 book routing and wipeout | `P0-code` | routing, guard | Cases F–G |
| Step 4 hardening | `P0-code` | view, error policy, result type | **Foundation gate** |
| Step 5 corporate stocks | `P0-code` | `corporate/` | Static source first |
| Step 6 converters and DM corporate data | `P0-code` | `adapters.py`, `DataManagerCorporateEvents` | Confirms D13 |
| Step 7 data registry and option data | `P0-code` | `data/` | Second loader justifies the registry |
| Step 8 options open and review | `P0-code` | products, cash allocators, shim, reviewer | Decide G2 first |
| Step 9 rolls and option corporate policy | `P0-code` | roll coordinator, option handlers | `PositionChangedEvent` created here |
| Step 10 reporting | `P0-code` | result + comparison write-up | Optional EventDriven re-export later |
| Step 11 extras | `EPIC` | liquidity, retries, cost models, expiry, next-open | One at a time, on demand |
| Fold CLASS_DESIGN + stakeholder decisions into PLAN.md | `ops` | `PLAN.md` | Done in Step 0 |
| Confirm dividend date meaning (D13) | `ops` | datamanager / helper columns | Done in Step 6 |
| README table: three engines (EventDriven, event_driven, Simulator) | `ops` | `trade/backtester_/README.md` | Different roles, not replacements |
| Optional later: `EventDriven.types` re-exports new homes | `ops` | `EventDriven/types.py` | Backward compatibility only; not the source of truth |

---

## 1. Current state

### Timeline

| Time | Event | System state | Expected |
|------|--------|--------------|----------|
| 2026-11-01 | PLAN revisions 1–4 | Full redesign written | Ready to code |
| 2026-11-01 | CLASS_DESIGN written | Settled choices differ from PLAN in places | CLASS_DESIGN wins |
| 2026-12-04 | This audit | Still **zero** Python under `event_driven/` | Build Phase 0 |

### Mechanism

Live trading depends on `EventDriven/`. Stocks today use `trade/backtester_/simulator/` (shared cash, close fills, book router). The new package must reproduce Simulator for long-only stocks, then grow options and corporate actions without touching the live package’s behavior.

---

## 2. Doc reconciliation (CLASS_DESIGN wins)

| Topic | PLAN.md | CLASS_DESIGN.md (authoritative) | Build implication |
|-------|---------|----------------------------------|-------------------|
| Shared types home | Keep importing from `EventDriven.types` (D1) | Live in new package; old package re-exports | **Settled:** CLASS_DESIGN + stakeholder — types live here; EventDriven re-export is optional later |
| Legacy sizers | Keep behind compat (D18) | **Not in first build** | Phase 7 sizes via `RiskManager` path without wrapping `DefaultSizer` / `ZscoreRVolSizer` until revisit |
| Data loading | Mentioned as companion note | **Inside backtester**; registerable `DataLoader` | Phase 1 delivers `DataLoader` / `DataRegistry` / `MarketData` + stock loader |
| Fills | Close default; QuoteFill in Phase 4 | **Always at the close** for now | Phase 2–3 use `CloseFill` only; QuoteFill stays EPIC until needed |
| Position review | `PositionReviewer` + rule list | Lift `PositionAnalyzer` as-is | Phase 2: `FinalizeRule` only; Phase 7: analyzer-driven exits next day |
| Results | Optional `extras` on `SimulationResult` | Subclass `EventDrivenResult` | Phase 2 returns subclass; Phase 5+ fills corporate extras |
| Errors | Stop by default (D7) | Configurable stop vs log-continue | Config flag in Phase 0; default stop |

---

## 3. Code evidence (verified 2026-12-04)

These facts were read from the code, not the design docs. Several of them change the phase order or add assets the docs do not mention.

### 3.1 Simulator behaviour that stock parity must reproduce

| # | Fact | Location | Build implication |
|---|------|----------|-------------------|
| E1 | Day loop is: mark → wipeout check → **fill delayed orders due today** → read today's decisions and fill immediate orders → record the day. | `trade/backtester_/simulator/engine.py:375-392` | Stage 5/6 must run two routing passes per day (due delayed orders first, then today's immediate orders), each with closes before opens. "Closes before opens" is per pass, not per day. |
| E2 | For one strategy on one day, **an open decision beats a close decision** (at most one order per strategy per day). | `simulator/engine.py:492-513` | `BookSignalSource` must copy `_decision_to_order` exactly. |
| E3 | `StrategyBase.tplusn` defaults to **1**, and delay is counted in the strategy's own bars, clamped to its last bar. | `trade/backtester_/_strategy.py:340`, `simulator/engine.py:482-487` | Delayed signals are required for Phase 2 parity, **not Phase 4** as `PLAN.md` §1.11 says. |
| E4 | `enforce_open_on_signal` / `enforce_close_on_signal` re-check the decision on the fill bar for delayed orders. | `simulator/engine.py:520-530` | Belongs to Phase 2 with E3. |
| E5 | Commission and slippage are already percent-of-notional cash costs charged by `Account.charge_costs`. Fill prices stay at the bar close. | `simulator/broker/execution.py:110-114`, `account.py:126-149` | Percent costs can be in Phase 2 parity for free through `SharedCash`. Phase 4 shrinks to liquidity, retries, and seeded models. |
| E6 | Closes fill at the position's **last mark**, not a fresh bar lookup. Finalize and wipeout close on the last marked bar. | `simulator/broker/execution.py:152-209` | `CloseFill` for a SELL reads the lot's last mark. |
| E7 | The fill path calls `strategy.open_action(...)` **before** building the trade record, and reads `additional_on_entry_info` **after** it. On close, the trade record is finished first, then `strategy.close_action(...)` runs. | `simulator/broker/execution.py:131-149, 185-209` | Strategy state sync is synchronous with the fill. See gap G1. |
| E8 | An open is silently skipped when the strategy already holds a position or has no bar today. | `simulator/broker/execution.py:96-98`, `fill_router.py:200-203` | Same rule in `OrderPlanner`. Journal the skip, which is a deliberate improvement on the simulator. |
| E9 | Before trading, one flat cash-only row is seeded one business day before the first trading day. | `simulator/engine.py:441-454` | The engine shell (Phase 1) seeds the same row. |
| E10 | Finalize runs after the last day is recorded, then **replaces** the last daily row. Wipeout closes everything on that day, records it, and stops without finalize. | `simulator/engine.py:385-399` | `FinalizeRule` + engine replace-last-row; `WipeoutGuard` skips finalize. |
| E11 | Passing any `PortfolioBook` (and `SystematicMultiAsset` is one) to `Simulator` always uses `BookFillRouter`. A plain list uses `DirectFillRouter`. | `simulator/fill_router.py:259-275`, `systematic/book.py:139` | Phase 2 parity (direct routing) compares against `Simulator(list(book.build().values()), strategy_keys=list(book.build()))`. Book parity is Phase 3. |
| E12 | `DayRecorder.snapshot` reads the broker through plain attributes (`equity`, `cash`, `gross_exposure`, `positions[key].market_value`, `portfolio.running_pnl(key)`, exposures). `ResultBuilder` takes strategies, a `DayRecorder`, `Dict[StrategyKey, List[TradeRecord]]`, and `List[SkipEvent]`. | `simulator/recorder.py:51-107`, `result_builder.py:55-77` | Reuse both. Add a `DayRecorder` subclass whose `snapshot` reads the `PortfolioView`. The trade ledger must emit simulator `TradeRecord`s and the journal must emit `SkipEvent`s. |
| E13 | MAE / MFE come from `extremes_from_mark_path(position.return_path, entry_index)` with `MarkPoint` rows appended on every mark. | `simulator/core.py:183`, `broker/portfolio.py:76-98` | `Position` keeps a `MarkPoint` path; reuse the function. |

### 3.2 Tooling and reuse facts

| # | Fact | Build implication |
|---|------|-------------------|
| T1 | Installed in `openbb_new_use`: `pytest`, `ruff`, `typeguard`. **Not installed yet:** `mypy`, `pyright`, `hypothesis`. | D12 settled: Step 0 installs and configures mypy strict for this package. Property tests use a seeded stdlib `random` loop unless `hypothesis` is approved later. |
| T2 | `TypeValidatedMixin.__post_init__` always runs `_validate_all_fields`; the mixin has no on/off switch. | D19 answer: events skip the automatic check and the scheduler calls `_validate_all_fields()` on push when `validate_events=True`. Records and config keep the automatic check. |
| T3 | Existing tests live in `trade/tests/`; `test_simulator.py` already has `_make_dataset` and `_ScriptedStrategy`. | Test root `trade/tests/event_driven/`; promote those two helpers into a shared fixtures module there. |
| T4 | `EventDriven.types` is imported by the simulator (`core.py`, `engine.py`, `fill_router.py`) and `_strategy.py`. | Moving shared types into the new package (CLASS_DESIGN) and re-exporting from `EventDriven.types` creates an import cycle risk, because the new package imports the simulator. See D1 conflict below. |
| T5 | `LimitsAndSizingCog` builds `DefaultSizer` / `ZscoreRVolSizer` itself. | "Lift `RiskManager` as-is" and "no legacy sizers in the first build" conflict for options. See gap G2. |
| T6 | `RiskManager` imports `load_riskmanager_cache` and `CustomCache`. | Two-runs-in-one-process test in Phase 7 is required, not optional. |
| T7 | `DividendDataManager.get_discrete_dividend_schedule` documents its `ScheduleEntry` dates as **ex-dates**; the helper `dividends` column comes from yfinance, which indexes by ex-date. | D13 is likely "ex-date". Confirm with one known ticker in Phase 6 before trusting it. |

### 3.3 Design gaps found while sequencing

- **G1 — Strategy state sync timing.** The design sends `PositionChangedEvent` to `BookSignalSource`, which would call `open_action` / `close_action`. But E7 needs the strategy's entry info **after** `open_action` and **inside** the same trade record that the portfolio writes. Recommendation: `PortfolioManager` calls a `StrategySync` collaborator (owned by `BookSignalSource`, handed over through `RunContext`) synchronously right after the fill is applied, and gets back the entry/exit info to store. `PositionChangedEvent` stays for the journal and rolls.
- **G2 — Legacy sizers vs lifted `RiskManager`.** See T5. Decide before Phase 7 (either include the cog and its sizers behind the compatibility shim, or run `RiskManager` without the limits cog).
- **G3 — D1 conflict.** **Settled 2026-12-06:** types live in the new package (CLASS_DESIGN). Optional EventDriven re-export later for old imports. Avoid import cycles by keeping data-only modules free of Actor imports and not importing the new package from Simulator.

---

## Root-cause chain

This is a capability gap, not a production incident:

```mermaid
flowchart TD
  A[Live EventDriven options-only monolith] --> C[Need unified stocks plus options engine]
  B[Simulator stocks only no corp actions] --> C
  C --> D[Design docs complete]
  D --> E[No package code yet]
  E --> F[Build Phase 0 then stock parity]
```

---

## Contributing issues (design risks to respect while building)

| Issue | Location | Effect |
|-------|----------|--------|
| Cash touched before `CashAllocator` | portfolio / fill paths | Retrofit tax; use interface from Phase 2 even with `SharedCash` only |
| Name collision `Portfolio` / `Broker` | simulator vs new package | Always import by full module path |
| Import cycles with `EventDriven.types` / `_strategy` | package edges | Data-only modules import only `ids`/`enums`; Phase 0 import test |
| Double-counting splits/dividends | corporate handlers | Require declared `PriceBasis`; no silent default |
| SHORT stock signal | `OrderPlanner` / product | Skip + journal; portfolio raises if SHORT order slips through |
| Module-level caches in legacy option code | Phase 7 | Construct per run; two-runs-in-one-process test |

---

## External ground truth

| Source | Role in verification |
|--------|----------------------|
| `Simulator` long-only runs | Gold trades + daily equity for Phases 2–3 |
| Hand-built corp action cases | Quantity, cost basis, cash for Phase 5 |
| Legacy `RiskManager.get_order` cash for a fixed order | Phase 7 cash parity (no double ×100) |
| Real ticker split + dividend from datamanager | Phase 6 after D13 |

---

## Open questions

1. D13 — Are dividend dates in datamanager / helper columns ex-dates or pay dates? → Evidence T7 says ex-dates; **ops** confirmation with one known ticker gates Step 6 `DataManagerCorporateEvents`.
2. D19 — Validate every event or only config/rare records? → Answered by T2 (scheduler-time switch); the Step 1 benchmark sets the default.
3. D17 — Confirm review-exit timing vs old option engine in Step 8.
4. ~~G2~~ — **Settled 2026-12-06:** legacy sizers later. First options build does not bring `DefaultSizer` / `ZscoreRVolSizer` along.
5. ~~G3 / D1~~ — **Settled 2026-12-06:** types live in the new package; optional EventDriven re-export later.
6. ~~D12~~ — **Settled 2026-12-06:** always type-check; Step 0 wires mypy strict.
7. Pay-date dividend receivables? → **EPIC** (ex-date credit default).

---

## Follow-up

| Tier | Doc |
|------|-----|
| P0-code | [fix-checklist.md](./fix-checklist.md) — Steps 0–10 |
| EPIC | Checklist Step 11 and § Out of scope |
| ops | Checklist § Ops cleanup; fold PLAN; D13; README |

**Sources of truth while coding:** `CLASS_DESIGN.md` for settled choices; `PLAN.md` Part 2 for package layout, priorities, interfaces, and invariants.
