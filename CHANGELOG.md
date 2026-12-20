# Changelog

All notable changes to `skydive-lite` are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.1.0] - 2026-12-20

Initial open-source release of `skydive-lite`.

### Added

- **Native macOS 14+ Bridge (`native/macos_bridge.swift`):**
  - Single-file, zero-dependency Swift CLI communicating over a Unix-domain NDJSON socket.
  - `ScreenCaptureKit` (`SCStream`) capture at ~20 fps with 16×16 tile L1 diff gating (>1.5%), downscaled to ≤1280×800 JPEG (quality 70).
  - Depth-6 Accessibility (`AXUIElement`) tree walker capped at 120 interactive/label elements with normalized `[0..1000]` bounding boxes.
  - In-memory BGRA pixel blackout for every `AXSecureTextField` bounding rectangle before JPEG encoding, plus strict suppression of secure field values from the AX tree.
  - Global `CGEventTap` double-Escape (`Esc-Esc` within 600 ms) hardware kill-switch that releases all held modifier keys, halts action dispatch, and emits `{"type": "halt", "reason": "esc_esc"}`.
  - Safe `dry_run: true` default and explicit `allow_apps` frontmost-application enforcement for live `CGEvent` dispatch.
- **Line-Oriented Action DSL & Constrained Decoding (`src/skydive_lite/protocol.py`):**
  - 11-operation DSL (`CLICK_AX`, `DBLCLICK_AX`, `CLICK_XY`, `TYPE`, `PRESS`, `HOTKEY`, `SCROLL`, `FOCUS`, `WAIT`, `ASK`, `DONE`) encoded as a GBNF grammar (primary) and equivalent JSON Schema (fallback).
  - Incremental streaming parsers (`LineStreamParser` / `JsonActionsStreamParser`) that emit each action mid-generation as soon as its newline or closing brace arrives.
- **Fireworks Ultra-Fast Planner & Adaptive AX-First Vision (`src/skydive_lite/planner.py`, `src/skydive_lite/config.py`):**
  - Persistent HTTP/2 SSE client targeting Fireworks AI open-weight models (`deepseek-`, `kimi-`, `glm-`, `qwen`, `nemotron`, and Fireworks `auto`) enforced in code by `assert_open_weights_model()`.
  - Byte-identical KV-prefix alignment across turns for prompt cache reuse.
  - Adaptive AX-first vision policy (`adaptive_ax_vlm`) that uses fast text-only AX planning on structured controls and automatically invokes `glm-5p3-flash` VLM summarization only on visual/canvas tasks, retry loops, or unlabeled modals.
- **Speculative Fan-Out & Single-Vote Safety Veto (`src/skydive_lite/fanout.py`):**
  - Adaptive `K ∈ {1, 3}` staggered parallel generation over a shared KV prefix with three specialized strategy suffixes (AX-first, visual-spatial, safety-conservative).
  - Early 2-of-3 canonicalized quorum commit with mid-stream cancellation of losing slots, single-vote safety veto (any `ASK` or Tier-1 vote blocks early commit), 1-token `glm-5p3-flash` disagreement tiebreak, honest `K=3 → K=1` HTTP 429 downgrade, and labeled cancelled-slot cost estimation (`fanout_cost_estimated`).
- **Three-Tier Safety Gate (`src/skydive_lite/safety.py`):**
  - Tier 0 (0 ms deterministic allow), Tier 1 (0 ms deterministic `CONFIRM_REQUIRED`/`BLOCK` covering destructive labels with Unicode normalization, destructive hotkeys, dangerous terminal commands, secure-field access/exfiltration, and prompt-injection escalation), and Tier 2 (~150 ms `glm-5p3-flash` fail-closed verifier).
- **Epoch Orchestrator, FastPath & Local ASR (`src/skydive_lite/orchestrator.py`, `fastpath.py`, `asr.py`):**
  - Monotonic `gen_id` epoch state machine with mid-generation dispatch, reactive modal/app-change interruption, and zero-model `FastPath` (<25 ms) local command routing.
  - 100% local open-weight ASR via `whisper.cpp` (`whisper-cli`) with deterministic fixture fallback.
- **Honest Six-Clock Benchmark Harness & Charts (`bench/`, `src/skydive_lite/telemetry.py`):**
  - Deterministic native macOS `FixtureApp` supporting `--headless-sim` (CI/simulated display) and `--gui` (AppKit window) with Suite A (flash-to-click ground-truth reaction test) and 12 Suite B tasks (functional, canvas grounding, modal interrupt, cross-panel transfer, ambiguous duplicate buttons, voice, and 4 safety/privacy traps).
  - Six-clock JSONL telemetry (`t1_asr_ms` through `t7_done_ms`), honest Markdown report generator (`bench/report.py`), and zero-dependency SVG chart renderer (`bench/charts.py`) producing latency waterfall and cost-vs-success Pareto frontier SVGs.
- **CLI, Packaging, Tests & CI:**
  - `skydive-lite` CLI (`doctor`, `run`, `bench`, `sweep`).
  - Comprehensive test suites covering protocol fuzzing, safety red-teaming, evaluation statistics, OSS hygiene, bridge integration, and core orchestration, plus GitHub Actions CI for Linux QA and macOS 14 Swift bridge compilation.
