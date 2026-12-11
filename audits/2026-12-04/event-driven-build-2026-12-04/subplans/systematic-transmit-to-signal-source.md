# Sub-plan — SystematicMultiAsset transmits to `BookSignalSource`

**Parent audit:** [../audit.md](../audit.md) · **Checklist:** [../fix-checklist.md](../fix-checklist.md)  
**Target consumer:** `trade/backtester_/event_driven/actors/signal_source.py`  
**Status:** done (book API + as_book + BookSignalSource wire; delay bag in `event_driven/delay.py`) · **Created:** 2026-12-08 · **Updated:** 2026-12-08

---

## Goal

`BookSignalSource` stops walking child strategies and stops owning delay.  
`SystematicMultiAsset` (the book) is the only place that gathers today’s signals and owns strategy signal-state sync hooks the engine needs. The signal source only turns book output into `SignalEvent`s.

Delay (`tplusn`) stays an **engine** concern (same idea as Simulator `OrderManager`), not StrategyBase and not the signal source’s private pending bag.

`enforce_*` / fill-bar recheck stays **dead** (already removed).

---

## Settled (do not reopen in this sub-plan)

| Topic | Choice |
|-------|--------|
| Signal authority | `SystematicMultiAsset` only (lists convert via `as_book` when that step lands; tests may hand-build a book earlier) |
| `tplusn` | Engine schedules fills (`OrderManager`-style). Not on `StrategyBase`. Not in `BookSignalSource`. |
| Recheck / `enforce_*` | Gone. Due delayed fills always run. |
| `PendingOrder` | Fill-only. Not a signal intent type. |

---

## What gets killed in `BookSignalSource`

| Kill | Why |
|------|-----|
| Loop over `strategies` calling `should_open` / `should_close` | Book transmits instead |
| `_pick` (open beats close) | Book (or transmit helper) owns that rule |
| `_PendingSignal`, `_pending`, `_pop_due`, park-by-`tplusn` | Delay moves to engine scheduler / order bag |
| Needing a flat strategy map **only** to ask for signals | Map may remain for `StrategySync` until sync moves onto the book |

---

## What `BookSignalSource` keeps (thin)

1. On `SIGNALS`, call something like `book.transmit_signals(date=today)` (name TBD).
2. Map each returned intent → `SignalEvent` (closes before opens if the book does not already order them).
3. Optional: still hold `StrategySync` until fill sync is owned by the book or portfolio manager collaborator (audit G1). Prefer moving sync ownership onto / beside the book in the same change if cheap.

---

## What `SystematicMultiAsset` gains

### Transmit API (new)

Landed API (reuse existing types; no `SignalIntent`):

```python
def generate_signals_on_date(
    self, current_date, children, *, filter_actionable=False
) -> MultiAssetSignals:
    """Same-day TradeDecision opens/closes. No tplusn."""
```

`BookSignalSource` calls that, applies open-beats-close, then schedules `tplusn` in its pending bag. `EventDrivenBacktest` normalizes input with `as_book` and `build`.

### Signal state

Children still hold position / stop state via `open_action` / `close_action`.  
The book (or a small collaborator it owns) is the door the engine uses after fills so `BookSignalSource` is not the strategy oracle.

---

## Engine side (event_driven)

After transmit returns intents:

| `tplusn` | Action |
|----------|--------|
| `0` | Emit `SignalEvent` today (current same-day path). |
| `> 0` | Schedule on the engine delay bag / scheduler at `child._index[min(i + tplusn, n - 1)]` (same calendar rule as Simulator). Release on due day as `SignalEvent`s before new transmits that day (two passes: due delayed, then new). |

Exact home of the delay bag: prefer one module next to the engine (mirror Simulator `OrderManager`), **not** `signal_source.py`.

Simulator can later call the same `transmit_signals` and keep using `OrderManager` (optional follow-up; not required to land the event-driven cut).

---

## Out of scope

- Moving `tplusn` onto `StrategyBase` / `decide_*` (abandoned).
- `recheck_signal_on_*` / restoring `enforce_*`.
- Checklist Step 3 `BookRouting` / wipeout (separate).
- Full `configs/prod_strategies` rewrite.

---

## Build order (this sub-plan only)

1. **Test first:** book `transmit_signals` unit tests (open-beats-close, empty day, multi-child).
2. **Book API + `SignalIntent` record.**
3. **Engine delay bag** extracted from current `BookSignalSource` pending logic (behaviour parity with today’s Step 2 cases B/C).
4. **Rewrite `BookSignalSource`** to call transmit + emit events only.
5. **Wire list runs** through a book (hand-built or thin wrapper) so the signal source never sees a bare strategy dict for asking.
6. **Green:** `pytest trade/tests/event_driven -q`; update this file’s status + a short note in [../fix-flow.md](../fix-flow.md).

---

## Done when

- [x] `BookSignalSource` has no `should_open` / `should_close` calls and no `_pending` delay list.
- [x] Same-day signals come from `SystematicMultiAsset.generate_signals_on_date`.
- [x] `tplusn` parking lives in `trade/backtester_/event_driven/delay.py` (`SignalDelayBag`), created by the engine.
- [x] Cases A–C and E still pass (23 passed in suite including Step 2) on the event-driven engine (verify after this change); Simulator still owns its own `OrderManager` path until optionally unified.

---

## Links

- Consumer: `trade/backtester_/event_driven/actors/signal_source.py`
- Book: `trade/backtester_/systematic/book.py`
- Child build: `trade/backtester_/systematic/core.py`
- Simulator delay reference: `trade/backtester_/simulator/order_manager.py`
- Abandoned alternate: `~/.cursor/plans/signal_transmit_ownership_88179728.plan.md` (StrategyBase-owned delay — superseded)
