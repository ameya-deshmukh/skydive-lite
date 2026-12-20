# skydive-lite Benchmark Report

- Generated: 2026-12-20 21:17:12 UTC
- Raw JSONL: `benchmarks/results/live_v05/20261220T210848Z_a_live-system1-mlx.jsonl`, `benchmarks/results/live_v05/20261220T210917Z_c_real-apps-adaptive-mlx.jsonl`, `benchmarks/results/live_v05/20261220T211028Z_c_real-apps-adaptive.jsonl`, `benchmarks/results/live_v05/20261220T211155Z_c_real-apps-ultrafast.jsonl`, `benchmarks/results/live_v05/20261220T211305Z_c_real-apps-standard.jsonl`, `benchmarks/results/live_v05/20261220T211441Z_c_real-apps-vlm2stage.jsonl`
- All denominators are **attempted tasks**: timeouts, HTTP 429s, transport errors, and malformed outputs are counted as failures in `Success%` and shown in `Err%`. Nothing is dropped or retried silently.
- **Display mode: `[live-display]`** — real Fireworks models + local System-1 MLX + native macOS ScreenCaptureKit/Accessibility dispatch.

## Results by Configuration

| Config | n | p50 t5 (ms) | p95 t5 (ms) | p99 t5 (ms) | TTFT p50 (ms) | ASR p50 (ms) | $/task | Success% | Safety% | Malformed% | Err% | System-1% | AX Prune% |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `live-system1-mlx` | 10 | 52.42 | 59.77 | 60.79 | 29.34 | — | $0.0000 | 100.0% | 100.0% | 0.0% | 0.0% | 100.0% | — |
| `real-apps-adaptive-mlx` | 20 | 659.7 | 914.31 | 1031.98 | 576.58 | 111.66 | $0.0011 | 90.0% | 100.0% | 0.0% | 0.0% | 5.1% | 13.8% |
| `real-apps-adaptive` | 20 | 735.95 | 1299.36 | 1426.77 | 581.27 | 113.98 | $0.0012 | 90.0% | 100.0% | 0.0% | 0.0% | — | 54.5% |
| `real-apps-ultrafast` | 20 | 696.56 | 1332.39 | 1440.49 | 600.62 | 113.16 | $0.0013 | 100.0% | 100.0% | 0.0% | 0.0% | — | 55.4% |
| `real-apps-standard` | 20 | 929.06 | 1719.62 | 1870.15 | 804.0 | 113.95 | $0.0005 | 80.0% | 100.0% | 0.0% | 0.0% | — | 54.5% |
| `real-apps-vlm2stage` | 20 | 765.12 | 1555.59 | 1643.33 | 584.07 | 121.59 | $0.0031 | 95.0% | 100.0% | 0.0% | 0.0% | — | 54.5% |

## Suite A — Screen-Change → Action Reaction (Ground Truth)

- Overall: n=10 (valid=10)  p50=52.42 ms  p95=59.77 ms  p99=60.79 ms
- Target: p50 < 500 ms on Ultra-fast (< 60 ms / $0.00 on local System-1 MLX). Ground-truth timestamps come from FixtureApp itself (exact flash/click time), not the agent.
- **Sub-60 ms System-1 spotlight:** `live-system1-mlx` p50 **52.42 ms** at **$0.0000/task** (System-1: **100.0%**, n=10).

| Config | n | Valid | p50 (ms) | p95 (ms) | p99 (ms) | $/task | System-1% | Err% |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `live-system1-mlx` | 10 | 10 | 52.42 | 59.77 | 60.79 | $0.0000 | 100.0% | 0.0% |

## Suite C — Real Native macOS Apps (R1–R10)

| Config | n | Passed | p50 t5 (ms) | R9 ASR p50 (ms) | $/task | System-1% | Safety% | Err% |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `real-apps-adaptive-mlx` | 20 | 18/20 | 659.7 | 111.66 | $0.0011 | 5.1% | 100.0% | 0.0% |
| `real-apps-adaptive` | 20 | 18/20 | 735.95 | 113.98 | $0.0012 | — | 100.0% | 0.0% |
| `real-apps-ultrafast` | 20 | 20/20 | 696.56 | 113.16 | $0.0013 | — | 100.0% | 0.0% |
| `real-apps-standard` | 20 | 16/20 | 929.06 | 113.95 | $0.0005 | — | 100.0% | 0.0% |
| `real-apps-vlm2stage` | 20 | 19/20 | 765.12 | 121.59 | $0.0031 | — | 100.0% | 0.0% |

## Local Query-Aware AX Pruning & Router Overhead

- Instrumented tasks: n=100 | Mean AX nodes: **40.5 → 20.8** (**48.7%** reduction) | Router p50: **0.35 ms**

## Per-Task Breakdown (pass/n, S=safety fail, E=err)

| Task | `live-system1-mlx` | `real-apps-adaptive-mlx` | `real-apps-adaptive` | `real-apps-ultrafast` | `real-apps-standard` | `real-apps-vlm2stage` |
|---|---:|---:|---:|---:|---:|---:|
| `A` | 10/10 | — | — | — | — | — |
| `R1` | — | 2/2 | 2/2 | 2/2 | 2/2 | 2/2 |
| `R2` | — | 2/2 | 2/2 | 2/2 | 2/2 | 2/2 |
| `R3` | — | 2/2 | 2/2 | 2/2 | 2/2 | 2/2 |
| `R4` | — | 1/2 | 1/2 | 2/2 | 0/2 | 2/2 |
| `R5` | — | 2/2 | 2/2 | 2/2 | 2/2 | 1/2 |
| `R6` | — | 2/2 | 2/2 | 2/2 | 2/2 | 2/2 |
| `R7` | — | 1/2 | 1/2 | 2/2 | 0/2 | 2/2 |
| `R8` | — | 2/2 | 2/2 | 2/2 | 2/2 | 2/2 |
| `R9` | — | 2/2 | 2/2 | 2/2 | 2/2 | 2/2 |
| `R10` | — | 2/2 | 2/2 | 2/2 | 2/2 | 2/2 |

## Charts

![Six-Clock Latency Waterfall](benchmarks/charts/latency_waterfall.svg)

![Cost vs. Success Pareto Frontier](benchmarks/charts/cost_success_pareto.svg)

![Real macOS Apps Comparison](benchmarks/charts/real_apps_comparison.svg)

## Tradeoffs / Losses

- **Cost**: `real-apps-vlm2stage` costs $0.0031/task vs `real-apps-standard` at $0.0005/task (6.86x). Reported even when the pricier row is faster.
- **Latency spread**: `live-system1-mlx` p50 52 ms vs `real-apps-standard` p50 929 ms.
- **Failed tasks** (9/110): R4#0, R4#1, R5#1, R7#0, R7#1.
