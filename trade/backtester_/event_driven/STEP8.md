# Step 8 — From SignalEvent to fill (and review)

> **Come-back doc.** Locked design: one `RiskManager` bus actor; stock and options share the same open path; cogs own `on_new_order_request` / `on_new_position` hooks.
> Last updated: 2026-12-17 · Status: S8.5 A+B done + EngineConfig product/scoring wiring; next is S8.6 REVIEW.
>
> Canonical acceptance: [`fix-checklist.md` Step 8](../../../audits/2026-12-04/event-driven-build-2026-12-04/fix-checklist.md#step-8--options-orders-fills-and-review).
> Design home: [`PLAN.md`](PLAN.md) · this file overrides older “OrderPlanner actor + OptionProduct” wording for the **open path**.

**One line:** A generic long/short signal is timed, then `RiskManager` builds an `OrderRequest`, runs cog hooks, resolves the instrument (equity id or picker package), sizes from `close`→notional, emits `OrderEvent`; `Broker` fills; review comes later.

---

## Bus map (who reads what)

```text
BookSignalSource  →  SignalEvent
RiskManager       →  OrderEvent      ← replaces OrderPlanner as core actor
Broker            →  FillEvent       ← legacy executor
PortfolioManager  →  book + StrategySync
(later) RiskManager / reviewer on REVIEW stage → scheduled CLOSE/ADJUST
```

| Who | Looks like | Reads | Writes / emits |
|---|---|---|---|
| `BookSignalSource` | Existing actor | Book decisions, `tplusn`, calendar | `SignalEvent` |
| `RiskManager` | **New core actor** (lift `new_base` + old `analyze_signal` shell) | `SignalEvent`, portfolio view, cash, `BacktestMarketData`, analyzer/cogs, picker (options) | `OrderEvent` or skip/journal |
| `OrderPlanner` | **Helper only** (not on the bus) | Signal + cash rules | `OrderRequest` / stock context |
| Cogs via analyzer | User hooks | `OrderRequest` / position state | Mutate request or qty/limits |
| `Broker` | Existing actor (extend for options) | `OrderEvent`, market close | `FillEvent` or skip |
| `PortfolioManager` | Existing actor | `FillEvent` | Positions, cash, sync |
| `Portfolio` | Facts only | — | No signal handling |

**Config** (not the signal) chooses stock vs options sleeve. Signal stays product-agnostic: side + open/close + delay + ids.

**Trade size:** `EngineConfig.trade_size` **or** `percent_of_capital` → `SharedCash.resolve_notional(equity, signal.multiplier)` → cogs may still adjust `OrderRequest.budget` / qty.

---

## Synchronized open path (stock = options)

**Same route always.** Product only chooses which picker; stock still returns
`Order` / `OrderData` (equity id; close/qty may be empty).

```text
SignalEvent (OPEN)
  1. admit (slot free, effect ok, …)
  2. build OrderRequest          # planner helper: cash, side, caps
  3. on_new_order_request(cogs)  # SHARED
  4. OrderPicker.pick(request) → Order / OrderData
       stock   → equity TradeID (close/qty empty ok)
       options → lifted scoring builder or scripted mapping
  4b. on miss → _handle_failed_order (outside pick)
       → on_failed_order(cogs); optional stock retry
         (fallback_to_stock=True or cog flips request.product → STOCK)
       → else journal skip
  5. close = market_data.close(trade_id, date)   # equity or option print
  6. NewPositionState(close, request, …)
  7. on_new_position(cogs)       # SHARED — size from close → notional/qty
  8. OrderEvent
```

CLOSE: reuse held lot → `OrderEvent(SELL)` (no picker, no re-resolve). Same for both products.

---

## Part 1 — Decide “trade today” · **Done**

`BookSignalSource` + `SignalDelayBag` already emit due generic `SignalEvent`s.

---

## Build sections (implement in order)

### S8.1 — Pipeline seat: `RiskManager` actor · **Done**

**Idea:** `SignalEvent` listener is `RiskManager`, not `OrderPlanner`.

**Layout:** `actors/risk_manager/` subpackage (same idea as `EventDriven/riskmanager/` — actor, helpers, hooks, picker adapters all live inside; not a lone `risk_manager.py` next to broker).

```text
actors/risk_manager/
  __init__.py          # export RiskManager
  actor.py             # bus listener: analyze_signal / generate_order
  order_planner.py     # helper (demoted from actors/order_planner.py)
  analyzer.py          # new PositionAnalyzer (S8.2; EVD contract)
  picker/              # OrderPickerBase + OrderPicker + lifted scoring stack
  # S8.5: real OrderPicker + Order/OrderData + ScoringConfigs; later review/, cogs/

dataclasses/           # with the other event-driven records
  order_request.py     # OrderRequest (S8.2)
  new_position.py      # NewPositionState (S8.2)
```

**Do:**
- Add `actors/risk_manager/` with `analyze_signal` / `generate_order` entry (mirror `OptionSignalPortfolio.analyze_signal`).
- Move current stock open/close planning into that path (call planner logic as a **helper** inside the subpackage).
- Engine `_compose_actors`: wire `RiskManager` where `OrderPlanner` sat; `PipelineSpec.risk_manager` only (no `order_planner` alias).
- Stock A–G / parity stay green.

**Done when:** stock runs unchanged; no `OrderPlanner` in `listeners[SignalEvent]`.

---

### S8.2 — Shared request + cog hook bus · **Done**

**Idea:** Same hooks as legacy `PositionAnalyzer.on_new_order_request` / `on_new_position`.

**Do:**
- New `PositionAnalyzer` under `actors/risk_manager/` (EVD contract; not an import of the EVD class).
- New `OrderRequest` / `NewPositionState` under `event_driven/dataclasses/` (with the other records).
- Order-planner helper builds lean `OrderRequest` (budget from `SharedCash`, side, portfolio view).
- Open path always: `build request → analyzer.on_new_order_request → … → analyzer.on_new_position → OrderEvent`.
- Stock: default `OrderPicker()` stock branch → equity `TradeID` in `OrderData`; still runs both hooks (even if default cogs are no-ops / simple notional size).

**Done when:** stock open walks the hook pipeline; a test cog can mutate request or qty.

---

### S8.3 — Options branch: resolve package then shared close/size · **Done**

**Idea:** Options only adds picker before `market_data.close`.

**Do:**
- Config/sleeve `product=options` (`Product` enum on `RiskManager`).
- Wire one product-aware `OrderPicker` under `actors/risk_manager/picker/` (stock + options branches; S8.5 scoring builder + scripted harness).
- Always `picker.pick` → `Order`; peel `data.trade_id` or fail via `_handle_failed_order`.
- `close` from Step 7 `BacktestMarketData` (`use_price` path).
- `OptionTimeseriesSource` stamps premiums + Greeks × `CONTRACT_MULTIPLIER` (100) on `close` / `get_at_time`; spot unscaled. Cached package frames stay vendor per-share.
- Same `on_new_position` sizing as stock (close → notional/qty; option fees with S8.4).
- Scripted picker + scripted option frames for tests first.

**Done when:** scripted option open emits sized `OrderEvent` with real package id; failure paths journal and emit nothing.

---

### S8.4 — Broker fill + portfolio settle (options-capable) · **Done**

**Idea:** Legacy `executor.execute_order` → `Broker`; `update_fill` → `PortfolioManager`.

**Do:**
- Broker fills at `market_data.close(trade_id)` (stock or option); option opens use whole packages; commission explicit (`option_commission_per_leg`, default $0.65); option slippage 0 for now.
- RiskManager sizes options as `floor(budget / (close + commission_per_package))` (close already per-contract from the option source).
- PortfolioManager applies fill (basis, cash via `cash_flow(..., contract_size=1)` — multiplier already in premium — + separate commission rows), sync.
- One order drains before the next signal admission (existing drain semantics).

**Done when:** scripted option round-trip updates cash/qty; stock path unchanged.

---

### S8.5 — Real OrderPicker + true stock / options order · **Done (A+B)**

**Idea:** Scripted picker proved the resolve fork; before REVIEW, wire a real picker and prove a full stock order and a full options order end-to-end (select → size → fill → settle).

**Done (path A — adapter):**
- Lifted EVD `Order` / `OrderData` (+ `Metrics` / `Scores` / `ResultsEnum`) into `event_driven/dataclasses/order.py` (typed `TradeID`, frozen records). EVD keeps its own copies.
- One `OrderPicker.pick` → cleaned `Order` (routes on `request.product`); RiskManager peels `data.trade_id`, discards placeholder qty.
- Scripted `mapping` / `fail` for harnesses. Misses are `ResultsEnum` only (no `fail_reason`).
- Cog hook `on_failed_order(request, order)` on `BaseCog` / `PositionAnalyzer` — runs on picker miss **before** `NewPositionState`, then journal skip / optional stock retry on the same picker.
- True-order tests green: stock open→fill→close; options scoring preset → fill → settle; failed-order probe.

**Done (path B — package lift):**
- Builder / naked / vertical / chain_scoring / `iv_helper` live under `actors/risk_manager/picker/`. Scoring `OrderPicker` calls this package's `order_builder`, not `EventDriven.riskmanager.picker.order_picker.OrderPicker`.
- `ScoringConfigs` lives in `config/scoring.py` (next to `EngineConfig`); re-exported from `picker/` and `risk_manager` for convenience.
- `EngineConfig.product` / `.scoring` / `.fallback_to_stock` → default compose builds `OrderPicker` (scoring window = strategy calendar) → `RiskManager`.
- Chain + leg loads live under `data/option_source/` (`chain.populate_cache_with_chain`, `legs.load_position_data_new`); no EVD utils import on those paths.

---

### S8.6 — Review stage (held-lot hooks — separate from open cogs)

**Idea:** After marks, analyze held lots (legacy `analyze_position` / `analyze()`), not the open `on_new_*` hooks.

**Do:**
- REVIEW stage; schedule CLOSE/ADJUST next session; ROLL note for Step 9.
- Reuse analyzer `analyze` / review cogs as appropriate (still under `actors/risk_manager/`, separate from open hooks).

**Done when:** 8A-style mark → review sell schedules correctly.

---

### S8.7 — Gates 8A–8E + A–G

Run checklist acceptance; keep stock harness green.

---

## Day loop (full picture)

```text
each session
  CORPORATE
  REVALUE            → PortfolioManager marks
  SIGNALS            → BookSignalSource → SignalEvent(s)
  drain:
       SignalEvent   → RiskManager → OrderEvent
       OrderEvent    → Broker → FillEvent
       FillEvent     → PortfolioManager
  REVIEW (S8.6)      → schedule risk exits (next session)
  END_OF_DAY         → journal
```

---

## Deferred (not this step’s open path)

| Item | Where |
|---|---|
| Roll execute | Step 9 |
| Expiry forced exit | Step 9 |
| Exercise / assignment | Step 11 |
| Option slippage / liquidity retries / `QuoteFill` | Step 11 |

---

## Section protocol

Same as Step 7: finish one section, restate **next** + **remaining**, no commit unless asked. Update this status line when a section lands.
