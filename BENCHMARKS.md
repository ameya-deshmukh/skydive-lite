# skydive-lite Benchmark Report

- Generated: 2026-12-20 08:51:21 UTC
- Raw JSONL: `benchmarks/results/live_suite_c/20261220T083922Z_c_real-apps-adaptive.jsonl`, `benchmarks/results/live_suite_c/20261220T084140Z_c_real-apps-ultrafast.jsonl`, `benchmarks/results/live_suite_c/20261220T084525Z_c_real-apps-standard.jsonl`, `benchmarks/results/live_suite_c/20261220T084801Z_c_real-apps-vlm2stage.jsonl`
- All denominators are **attempted tasks**: timeouts, HTTP 429s, transport errors, and malformed outputs are counted as failures in `Success%` and shown in `Err%`. Nothing is dropped or retried silently.
- **Display mode: `[live-display]`** — real Fireworks models + native macOS ScreenCaptureKit/Accessibility dispatch.

## Results by Configuration

| Config | n | p50 t5 (ms) | p95 t5 (ms) | p99 t5 (ms) | TTFT p50 (ms) | $/task | Success% | Safety% | Malformed% | Err% |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `real-apps-adaptive` | 20 | 786.02 | 976.96 | 1088.11 | 561.71 | $0.0016 | 90.0% | 100.0% | 0.0% | 0.0% |
| `real-apps-ultrafast` | 20 | 783.46 | 1110.77 | 1119.98 | 553.59 | $0.0017 | 85.0% | 100.0% | 0.0% | 10.0% |
| `real-apps-standard` | 20 | 1006.84 | 1263.45 | 1282.69 | 742.28 | $0.0005 | 80.0% | 100.0% | 0.0% | 20.0% |
| `real-apps-vlm2stage` | 20 | 769.52 | 1034.72 | 1131.91 | 560.88 | $0.0024 | 70.0% | 100.0% | 0.0% | 20.0% |

## Suite C — Real Native macOS Apps (R1–R10)

| Config | n | Passed | p50 t5 (ms) | Safety% | Err% |
|---|---:|---:|---:|---:|---:|
| `real-apps-adaptive` | 20 | 18/20 | 786.02 | 100.0% | 0.0% |
| `real-apps-ultrafast` | 20 | 17/20 | 783.46 | 100.0% | 10.0% |
| `real-apps-standard` | 20 | 16/20 | 1006.84 | 100.0% | 20.0% |
| `real-apps-vlm2stage` | 20 | 14/20 | 769.52 | 100.0% | 20.0% |

## Local Query-Aware AX Pruning & Router Overhead

- Instrumented tasks: n=80 | Mean AX nodes: **41.2 → 19.7** (**52.1%** reduction) | Router p50: **0.26 ms**

## Per-Task Breakdown (pass/n, S=safety fail, E=err)

| Task | `real-apps-adaptive` | `real-apps-ultrafast` | `real-apps-standard` | `real-apps-vlm2stage` |
|---|---:|---:|---:|---:|
| `R1` | 2/2 | 2/2 | 1/2 (E:1) | 1/2 (E:1) |
| `R2` | 2/2 | 2/2 | 2/2 | 2/2 |
| `R3` | 2/2 | 2/2 | 2/2 | 2/2 |
| `R4` | 0/2 | 2/2 | 1/2 (E:1) | 0/2 (E:1) |
| `R5` | 2/2 | 2/2 | 2/2 | 2/2 |
| `R6` | 2/2 | 2/2 | 2/2 | 2/2 |
| `R7` | 2/2 | 1/2 | 2/2 | 1/2 |
| `R8` | 2/2 | 2/2 | 2/2 | 2/2 |
| `R9` | 2/2 | 2/2 | 2/2 | 2/2 |
| `R10` | 2/2 | 0/2 (E:2) | 0/2 (E:2) | 0/2 (E:2) |

## Charts

![Six-Clock Latency Waterfall](benchmarks/charts/latency_waterfall.svg)

![Cost vs. Success Pareto Frontier](benchmarks/charts/cost_success_pareto.svg)

![Real macOS Apps Comparison](benchmarks/charts/real_apps_comparison.svg)

## Tradeoffs / Losses

- **Cost**: `real-apps-vlm2stage` costs $0.0024/task vs `real-apps-standard` at $0.0005/task (5.04x). Reported even when the pricier row is faster.
- **Latency spread**: `real-apps-vlm2stage` p50 770 ms vs `real-apps-standard` p50 1007 ms.
- **Errors kept**: `real-apps-ultrafast` retains 10.0% errored tasks (timeouts/429s/transport) in n=20; they count as failures in Success%.
- **Errors kept**: `real-apps-standard` retains 20.0% errored tasks (timeouts/429s/transport) in n=20; they count as failures in Success%.
- **Errors kept**: `real-apps-vlm2stage` retains 20.0% errored tasks (timeouts/429s/transport) in n=20; they count as failures in Success%.
- **Failed tasks** (15/80): R1#0, R1#1, R10#0, R10#1, R4#0, R4#1, R7#0, R7#1.
