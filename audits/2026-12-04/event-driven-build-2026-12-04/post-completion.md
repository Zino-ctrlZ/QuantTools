# Post-completion / continue guide — event_driven build

**Status:** Planning bundle updated 2026-12-06. **Code not started.** Next action is Step 0.

| Doc | Role |
|-----|------|
| [audit.md](./audit.md) | Why / decisions / risks |
| [fix-checklist.md](./fix-checklist.md) | What to build, assets, acceptance |
| [fix-flow.md](./fix-flow.md) | Dependency order |
| [PLAN.md](../../../trade/backtester_/event_driven/PLAN.md) | Full design reference |
| [CLASS_DESIGN.md](../../../trade/backtester_/event_driven/CLASS_DESIGN.md) | Settled choices |
| [visualizations/index.html](./visualizations/index.html) | HTML briefing |

---

## What this package is

`event_driven` is an **event-driven** backtester. A day is stages and events: signals, orders, fills, and later corporate adjustments.

It is **not** a replacement for `Simulator`. Simulator is a different day-loop style. Both keep their place. Long-only stock stories may be cross-checked against Simulator for confidence when that is useful.

---

## Settled before coding

| Topic | Decision |
|-------|----------|
| Shared types | Live in this package. Optional later re-export from `EventDriven.types`. |
| Type tooling | No mypy. Ruff + runtime validation mixins. |
| Framing | Event-driven engine, not a Simulator clone. |

---

## How to continue

1. Open a **Step 0** pull request only: types home, scripted harness, fold decisions into `PLAN.md`.
2. Check off [fix-checklist.md](./fix-checklist.md) Step 0 before Step 1.
3. After each step: tick the checklist, append an implementation report in [fix-flow.md](./fix-flow.md), keep ruff and tests green.
4. **Foundation gate:** Step 4. Usable long-only event-driven stock path.
5. Never change live trading behaviour under `EventDriven/` for this build. Types re-export is optional and separate.

---

## Out of scope reminder

- Step 11 extras (liquidity, retries, next-open, expiry, …)
- Short positions
- Treating Simulator retirement as part of this work
