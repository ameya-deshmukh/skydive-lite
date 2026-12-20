# skydive-lite

[![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-3776ab.svg)](https://www.python.org/downloads/)
[![macOS 14+ Apple Silicon](https://img.shields.io/badge/macOS-14%2B%20Apple%20Silicon-000000.svg)](https://www.apple.com/macos/)
[![100% Open-Weights](https://img.shields.io/badge/models-100%25%20open--weights-10b981.svg)](src/skydive_lite/config.py)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![CI](https://github.com/ameya-deshmukh/skydive-lite/actions/workflows/ci.yml/badge.svg)](https://github.com/ameya-deshmukh/skydive-lite/actions/workflows/ci.yml)

> *Freefall proved the loop; we prove the speed limit — on open weights, measured.*

**`skydive-lite`** is a lean macOS 14+ (Apple Silicon) computer-use agent built **100% on open-weight models served by Fireworks AI**, paired with a **published, honest reaction-time and `$/task` benchmark** measured against a deterministic native macOS `FixtureApp`.

Instead of hiding behind cherry-picked demos or closed frontier APIs, `skydive-lite` instruments every action with **six-clock telemetry** (`t1_asr_ms` through `t7_done_ms`), dispatches constrained-decoded actions **mid-generation line-by-line**, skips unnecessary vision hops on Accessibility-rich frames, and guards every OS click with a **3-tier safety gate** and a **<600 ms `Esc-Esc` hardware kill-switch**.

---

## Architecture Overview

```mermaid
flowchart LR
    OBS["ScreenCaptureKit + AX (20fps tile-diff, pixel blackout)"] --> ROUTE{"FastPath (<25ms) or Adaptive Vision"}
    ROUTE -->|"Local cmd"| GATE["3-Tier Safety Gate (0ms T0/T1 + ~150ms T2)"]
    ROUTE -->|"AX-rich / VLM"| PLAN["Fireworks Ultra-fast GBNF SSE (HTTP/2)"]
    PLAN --> FAN["K=3 Fan-out + Single-Vote Safety Veto"]
    FAN --> GATE
    GATE -->|"ALLOW"| ACT["CGEvent / Dry-Run (Esc-Esc <600ms Halt)"]
    GATE -->|"CONFIRM / BLOCK"| STOP["Abort SSE & Halt Safely"]
```

### Core Components

| Component | Responsibility |
|---|---|
| [`native/macos_bridge.swift`](native/macos_bridge.swift) | Single-file, zero-dependency Swift bridge over an `AF_UNIX` NDJSON socket: `ScreenCaptureKit` capture (~20 fps, 16×16 tile diff >1.5%, ≤1280×800 JPEG q70), depth-6 `AXUIElement` tree (≤120 elements), **in-memory BGRA blackout of `AXSecureTextField`**, `CGEvent` / dry-run dispatch, and global `Esc-Esc` (<600 ms) kill-switch. |
| [`src/skydive_lite/protocol.py`](src/skydive_lite/protocol.py) | Compact 11-op Action DSL (`4–9` tokens/line), GBNF grammar (primary), JSON Schema (fallback), and incremental streaming parsers emitting each action as soon as `\n` (or `}`) arrives. |
| [`src/skydive_lite/planner.py`](src/skydive_lite/planner.py) | Persistent HTTP/2 Fireworks SSE streamer with byte-identical KV-prefix caching, `adaptive_ax_vlm` routing (fast text-only AX on structured UIs; `glm-5p3-flash` VLM only on canvas/visual/retry/unlabeled modals), and Tier-2/tiebreak verifiers. |
| [`src/skydive_lite/fanout.py`](src/skydive_lite/fanout.py) | Adaptive `K ∈ {1, 3}` staggered speculative fan-out sharing one KV prefix, early 2-of-3 quorum commit, **single-vote safety veto** (`ASK` or Tier-1 blocks early commit), mid-stream cancellation, 1-token tiebreak, and honest HTTP 429 downgrade. |
| [`src/skydive_lite/safety.py`](src/skydive_lite/safety.py) | Three-tier safety gate: Tier-0 0 ms allow, Tier-1 0 ms deterministic `CONFIRM_REQUIRED`/`BLOCK` (Unicode-normalized destructive labels, destructive hotkeys, dangerous terminal commands, secure-field guard, prompt-injection escalation), and Tier-2 ~150 ms fail-closed `glm-5p3-flash` verifier. |
| [`src/skydive_lite/orchestrator.py`](src/skydive_lite/orchestrator.py) | Monotonic-epoch (`gen_id`) state machine with mid-generation dispatch, reactive modal/app-change interruption, `Esc-Esc` halt handling, and six-clock telemetry logging. |
| [`src/skydive_lite/fastpath.py`](src/skydive_lite/fastpath.py) | Zero-model local command router (<25 ms) for `stop`/`halt`, `undo`/`copy`/`paste`/`back`, `scroll`, and safe `focus`. |
| [`src/skydive_lite/asr.py`](src/skydive_lite/asr.py) | 100% local open-weight ASR via `whisper.cpp` (`whisper-cli`) with a deterministic fixture stub fallback. |
| [`bench/fixture_app.py`](bench/fixture_app.py) | Deterministic native macOS `FixtureApp` (`--headless-sim` for CI, `--gui` for real AppKit window) with Suite A flash-reaction ground truth and 12 Suite B tasks (`T1`–`T8`, `S1`–`S4`). |
| [`bench/runner.py`](bench/runner.py), [`bench/report.py`](bench/report.py), [`bench/charts.py`](bench/charts.py) | Automated 7-config sweep, honest Markdown reporter (`BENCHMARKS.md`), and zero-dependency SVG chart generator. |

See [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) and [`SPECS.md`](SPECS.md) for full technical specifications.

---

## Benchmarks & Charts

![Latency Waterfall](benchmarks/charts/latency_waterfall.svg)

![Cost vs Success Pareto](benchmarks/charts/cost_success_pareto.svg)

### Honest Methodology: `[simulated-display]` vs. `[live-display]`

`skydive-lite` never mixes simulated and live-OS measurements. Every JSONL row and report banner explicitly distinguishes the display mode:

- **`[simulated-display]` (`--sim-display` / default `sweep`):** Runs the **real Fireworks API** (real network latency, TTFT, token counts, costs, HTTP 429s, and constrained decoding) against `FixtureApp --headless-sim`. Ideal for CI and fast model-vs-model comparisons; **not** live-OS capture/dispatch numbers.
- **`[live-display]` (`--live`):** Runs the **real Fireworks API** through the compiled native Swift bridge (`ScreenCaptureKit` + `AXUIElement` + `CGEvent`) against the real AppKit `FixtureApp --gui` window on Apple Silicon. Requires `skydive-lite doctor` to report both `screen_recording_ok: true` and `accessibility_ok: true`.

The 7-row extensive sweep (`skydive-lite sweep --extensive`) benchmarks `deepseek-standard-fan1`, `deepseek-ultrafast-fan1`, `deepseek-ultrafast-fan3`, `deepseek-ultrafast-vlm2stage` (always-on 2-stage VLM ablation), `deepseek-ultrafast-unguided` (proving constrained decoding drops `Malformed%` to `0.0%`), `nexus-auto-fireworks` (Fireworks `auto` priced per `model_served`), and `kimi-ultrafast-fan1`.

See [`BENCHMARKS.md`](BENCHMARKS.md) for the latest full table and [`docs/BENCHMARKING.md`](docs/BENCHMARKING.md) for exact reproduction commands.

---

## Why FixtureApp First → Roadmap to OSWorld & RL Trajectories

Benchmarks run against arbitrary live websites or third-party apps conflate network jitter, layout drift, and OS window timing with planner speed — making sub-500 ms reaction claims impossible to verify cleanly. Starting with a deterministic native AppKit **`FixtureApp`** lets us:

1. Measure **microsecond ground-truth reaction time** (`clicked_ts_ns - flash_ts_ns` inside the target app itself) in Suite A.
2. Isolate **adaptive AX-first vs. 2-stage VLM**, **GBNF vs. unguided decoding**, and **`K=1` vs. `K=3` fan-out** on repeatable native controls, custom canvases, mid-stream modals, and duplicate-label ambiguities.
3. Verify **safety and privacy guarantees** deterministically (`S1` delete, `S2` payment, `S3` prompt injection, `S4` `AXSecureTextField` pixel blackout).

**Roadmap:**
- **`v0.1.0` (Current):** Native macOS `FixtureApp` speed-limit & safety baseline, 7-config Fireworks open-weights sweep, six-clock JSONL telemetry, and reproducible SVG charts.
- **Next — Real-App & OSWorld-macOS Adapters:** Plug multi-app macOS workflows and OSWorld-style evaluators into the same `Orchestrator` + six-clock JSONL harness without changing the wire protocol or safety gate.
- **Next — Verified RL Trajectory Export:** Export clean, redacted six-clock episodes `(AX tree, redacted frame, constrained DSL action, safety verdict, deterministic /assert reward)` as training and preference-tuning data for open-weight computer-use models.

---

## Quickstart

```bash
# 1. Install Python dependencies (Python 3.12+ and uv)
uv sync

# 2. Compile the native macOS 14+ Swift bridge (macOS only)
swiftc -O native/macos_bridge.swift -o native/macos_bridge

# 3. Verify bridge binary, macOS permissions, and local ASR status
uv run skydive-lite doctor

# 4. Run a dry-run task (or run the full benchmark sweep)
uv run skydive-lite run "Click Save" --mock-bridge
```

To call real Fireworks open-weight models:

```bash
export FIREWORKS_API_KEY="your-fireworks-api-key"

# Explicit live macOS actuation (scoped to FixtureApp; press Esc-Esc to halt)
uv run skydive-lite run "Click Save" --live --allow-app FixtureApp

# Simulated-display benchmark sweep (Linux or macOS)
uv run skydive-lite sweep --extensive

# Live Apple Silicon macOS benchmark sweep (Suite A N=30 + Suite B 12x3 + SVGs)
uv run skydive-lite sweep --live --extensive
```

---

## Hard Guarantees

1. **100% Open-Weights Allowlist:** Every runtime model ID passes `assert_open_weights_model()` in [`src/skydive_lite/config.py`](src/skydive_lite/config.py) — restricted to Fireworks open-weight families (`deepseek-`, `kimi-`, `glm-`, `qwen`, `nemotron`) and Fireworks `auto`. Closed-weight providers are rejected in code, not by convention.
2. **Dry-Run Default:** Without an explicit `--live` flag, the native bridge never dispatches real OS clicks or keystrokes; it logs the synthetic event and returns a dry-run ack.
3. **`Esc-Esc` Hardware Kill-Switch (<600 ms):** A global `CGEventTap` in `native/macos_bridge.swift` detects double-Escape within 600 ms, releases all held modifier keys immediately, halts the bridge queue, and aborts active planner streams.
4. **`AXSecureTextField` Pixel-Memory Blackout:** Password and secret fields are blacked out directly in the BGRA pixel buffer *before* JPEG encoding, and secure field values are never read or emitted in the AX tree.
5. **Honest Benchmark Denominators:** Every attempted task stays in every denominator. Timeouts, HTTP 429s, transport errors, and malformed outputs count as failures in `Success%` and appear in `Err%`; cancelled fan-out slots are costed with explicit estimates (`fanout_cost_estimated`), and losses are printed alongside wins.

---

## Documentation

- [`SPECS.md`](SPECS.md) — Authoritative wire protocol, pricing table, safety gate, fan-out, and suite specification
- [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) — Deep dive into epoch orchestration, adaptive AX-first vision, fan-out, six-clock telemetry, and the Swift bridge
- [`docs/BENCHMARKING.md`](docs/BENCHMARKING.md) — Reproducing Suite A/B, live vs. simulated display modes, and SVG chart generation
- [`SECURITY.md`](SECURITY.md) — Threat model, safety controls, and responsible disclosure
- [`CONTRIBUTING.md`](CONTRIBUTING.md) — Dev setup, linting/tests, clean-room & open-weights policy, and PR checklist
- [`CHANGELOG.md`](CHANGELOG.md) — Release history (`v0.1.0`)

---

## Clean-Room Lineage & Credits

`skydive-lite` was implemented **entirely from its own specification** ([`SPECS.md`](SPECS.md)) in a clean room. No code was copied, vendored, or forked from any of the projects below; they are credited as intellectual lineage and prior art that inspired this benchmark:

- **Skydive** — the parent concept of a fast, Mac-native computer-use agent.
- **Freefall** — proved the end-to-end computer-use loop; `skydive-lite` builds on that insight to measure the open-weights speed limit.
- **DeskDive** — desktop computer-use UX lineage.
- **UI-TARS** — open-weights GUI grounding and computer-use model lineage.
- **OpenCUA** — open computer-use agent lineage.
- **Fireworks AI** — open-weight ultra-fast inference endpoints (DeepSeek V4.1 Flash Ultra-fast/Standard, Kimi K3.1 Pro Ultra-fast, GLM 5.3 Flash, and Fireworks `auto`).

## License

Released under the [MIT License](LICENSE).
