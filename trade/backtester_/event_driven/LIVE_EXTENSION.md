# Live extension (future)

Minimal compatibility today: **role bases** + **`PipelineSpec`** with ready actors. This note is the backlog for a real live/paper switch — not implemented yet.

## What works now

- Pass `PipelineSpec` into `EventDrivenBacktest(..., pipeline=spec)`.
- Each core job has a role base (typed slots only — no deps bag):
  - `PortfolioManagerBase` → default `PortfolioManager`
  - `SignalSourceBase` → default `BookSignalSource`
  - `RiskManagerBase` → default `RiskManager` (stock planner helper inside the subpackage)
  - `BrokerBase` → default `FillBroker`
- Slot value = **initialized** role instance, or a **zero-arg callable** that returns one (resolved in `PipelineSpec.__post_init__`).
- Omitted slots (`None`) keep the engine’s stock default for that role.
- `PipelineSpec.actors` can replace the whole ordered crew.

```python
EventDrivenBacktest(
    strategies,
    config,
    pipeline=PipelineSpec(broker=MyLiveBroker(client=...)),
).run()
```

Custom workers that must share the engine’s portfolio/cash need to be built with those objects (or omitted so the engine builds the stock default). There is no `ActorDeps` / `from_deps` layer.

## What live still needs (not PipelineSpec alone)

| Seam | Why live differs |
|------|------------------|
| Clock / session driver | Walk `market.calendar` vs “today” / wall clock / session ticks |
| Market data | Preloaded bars vs live quotes / last / chain |
| Cash / buying power | Simulated `SharedCash` vs broker account |
| Portfolio hydrate | Empty start vs open positions from broker/DB |
| Journal / sinks | In-memory equity curves vs ops DB / alerts |
| Finalize | Force-close leftovers on last sim day — usually **off** live |
| Result | `SimulationResult` vs order acks / fill reports |

Suggested later packaging: keep **`PipelineSpec`** for workers; add a separate **`RuntimeSpec`** (name TBD) for clock, market, cash, hydrate, journal, finalize, result sink. Do not fork `_run_stage` / `_drain_due` unless the stage model itself must change.

## Likely first live actor swap

1. **`BrokerBase`** — submit orders / receive fills instead of close-fill simulation (pass a ready instance).
2. **`PortfolioManagerBase`** — if live books are updated from broker events rather than simulated fills.
3. Market + clock outside the actor tuple.

## Out of scope for this README

Implementing live brokers, IB/KR wiring, or a second engine class. When that work starts, update this file and `CLASS_DESIGN.md` with the chosen `RuntimeSpec` shape.
