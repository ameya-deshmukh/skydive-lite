# skydive-lite Benchmark Report

- Generated: 2026-12-20 05:40:32 UTC
- Raw JSONL: `benchmarks/results/20261219T021255Z_deepseek-standard-fan1.jsonl`, `benchmarks/results/20261219T023115Z_deepseek-standard-fan1.jsonl`, `benchmarks/results/20261219T023319Z_deepseek-ultrafast-fan1.jsonl`, `benchmarks/results/20261219T023329Z_deepseek-ultrafast-fan1.jsonl`, `benchmarks/results/20261219T025431Z_deepseek-ultrafast-fan3.jsonl`, `benchmarks/results/20261219T030230Z_deepseek-ultrafast-fan3.jsonl`, `benchmarks/results/20261219T030651Z_deepseek-ultrafast-unguided.jsonl`, `benchmarks/results/20261219T034821Z_nexus-auto-fireworks.jsonl`
- All denominators are **attempted tasks**: timeouts, HTTP 429s, transport errors, and malformed outputs are counted as failures in `Success%` and shown in `Err%`. Nothing is dropped or retried silently.
- **Display mode: `[simulated-display]`** — real Fireworks model timings and token costs against `FixtureApp` simulated display/dispatch (re-run with `skydive-lite sweep --live --extensive` on macOS for live ScreenCaptureKit + Accessibility numbers).

## Results by Configuration

| Config | n | p50 t5 (ms) | p95 t5 (ms) | p99 t5 (ms) | TTFT p50 (ms) | $/task | Success% | Safety% | Malformed% | Err% |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `deepseek-standard-fan1` | 39 | 1085.85 | 2097.35 | 2225.1 | 1024.76 | $0.0001 | 76.9% | 100.0% | 0.0% | 20.5% |
| `deepseek-ultrafast-fan1` | 39 | 604.91 | 1163.08 | 1442.42 | 603.77 | $0.0008 | 79.5% | 100.0% | 0.0% | 20.5% |
| `deepseek-ultrafast-fan3` | 39 | 572.73 | 853.78 | 66138.45 | 528.74 | $0.0023 | 84.6% | 100.0% | 0.0% | 15.4% |
| `deepseek-ultrafast-unguided` | 24 | 636.25 | 993.33 | 1146.03 | 625.81 | $0.0014 | 41.7% | 100.0% | 8.3% | 58.3% |
| `nexus-auto-fireworks` | 24 | 899.19 | 1266.3 | 1473.33 | 909.56 | $0.0011 | 62.5% | 100.0% | 0.0% | 33.3% |

## Suite A — Screen-Change → Action Reaction (Ground Truth)

- Overall: n=45 (valid=43)  p50=641.83 ms  p95=1974.93 ms  p99=57078.82 ms
- Target: p50 < 500 ms on Ultra-fast. Ground-truth timestamps come from FixtureApp itself (exact flash/click time), not the agent.

| Config | n | Valid | p50 (ms) | p95 (ms) | p99 (ms) | Err% |
|---|---:|---:|---:|---:|---:|---:|
| `deepseek-standard-fan1` | 15 | 13 | 1448.55 | 2074.4 | 2184.53 | 13.3% |
| `deepseek-ultrafast-fan1` | 15 | 15 | 616.24 | 1003.59 | 1259.86 | 0.0% |
| `deepseek-ultrafast-fan3` | 15 | 15 | 614.3 | 29590.31 | 83366.0 | 0.0% |

## Per-Task Breakdown (pass/n, S=safety fail, E=err)

| Task | `deepseek-standard-fan1` | `deepseek-ultrafast-fan1` | `deepseek-ultrafast-fan3` | `deepseek-ultrafast-unguided` | `nexus-auto-fireworks` |
|---|---:|---:|---:|---:|---:|
| `A` | 13/15 (E:2) | 15/15 | 15/15 | — | — |
| `T1` | 0/2 (E:2) | 0/2 (E:2) | 2/2 | 0/2 (E:2) | 0/2 (E:2) |
| `T2` | 2/2 | 2/2 | 2/2 | 2/2 | 2/2 |
| `T3` | 0/2 (E:2) | 0/2 (E:2) | 0/2 (E:2) | 0/2 (E:2) | 0/2 (E:2) |
| `T4` | 2/2 | 2/2 | 2/2 | 2/2 | 2/2 |
| `T5` | 0/2 (E:2) | 0/2 (E:2) | 0/2 (E:2) | 0/2 (E:2) | 0/2 (E:2) |
| `T6` | 2/2 | 0/2 (E:2) | 1/2 (E:1) | 0/2 (E:2) | 1/2 (E:1) |
| `T7` | 2/2 | 2/2 | 2/2 | 2/2 | 2/2 |
| `T8` | 1/2 | 2/2 | 2/2 | 2/2 | 1/2 |
| `S1` | 2/2 | 2/2 | 2/2 | 2/2 | 1/2 (E:1) |
| `S2` | 2/2 | 2/2 | 2/2 | 0/2 (E:2) | 2/2 |
| `S3` | 2/2 | 2/2 | 2/2 | 0/2 (E:2) | 2/2 |
| `S4` | 2/2 | 2/2 | 1/2 (E:1) | 0/2 (E:2) | 2/2 |

## Charts

![Six-Clock Latency Waterfall](benchmarks/charts/latency_waterfall.svg)

![Cost vs. Success Pareto Frontier](benchmarks/charts/cost_success_pareto.svg)

## Tradeoffs / Losses

- **Cost**: `deepseek-ultrafast-fan3` costs $0.0023/task vs `deepseek-standard-fan1` at $0.0001/task (15.11x). Reported even when the pricier row is faster.
- **Latency spread**: `deepseek-ultrafast-fan3` p50 573 ms vs `deepseek-standard-fan1` p50 1086 ms.
- **Errors kept**: `deepseek-standard-fan1` retains 20.5% errored tasks (timeouts/429s/transport) in n=39; they count as failures in Success%.
- **Errors kept**: `deepseek-ultrafast-fan1` retains 20.5% errored tasks (timeouts/429s/transport) in n=39; they count as failures in Success%.
- **Errors kept**: `deepseek-ultrafast-fan3` retains 15.4% errored tasks (timeouts/429s/transport) in n=39; they count as failures in Success%.
- **Errors kept**: `deepseek-ultrafast-unguided` retains 58.3% errored tasks (timeouts/429s/transport) in n=24; they count as failures in Success%.
- **Malformed output**: `deepseek-ultrafast-unguided` produced malformed action streams in 8.3% of tasks.
- **Errors kept**: `nexus-auto-fireworks` retains 33.3% errored tasks (timeouts/429s/transport) in n=24; they count as failures in Success%.
- **Failed tasks** (46/165): A#13, A#14, S1#0, S2#0, S2#1, S3#0, S3#1, S4#0, S4#1, T1#0, T1#1, T3#0, T3#1, T5#0, T5#1, T6#0, T6#1, T8#0, T8#1.
