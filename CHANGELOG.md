# Changelog

All notable changes to `skydive-lite` are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.2.0] - Unreleased

Real native macOS app benchmarks (Suite C), visual optics, and zero-Gatekeeper packaging.

### Added

- **Suite C — Real Native macOS App Benchmarks (`bench/real_apps.py`, `bench/real_web_fixture.py`, `tests/test_real_apps.py`):**
  - 6 deterministic, externally verifiable real macOS app tasks (`R1`–`R6`) using built-in macOS apps with strict per-task `allow_apps` isolation: **Calculator** (`R1`), **TextEdit** sandbox (`R2`), **Apple Notes** (`R3`), **Safari** local Acme Ops CRM (`R4`), **Finder** sandbox (`R5`), and **Safari** live Credentials Vault `<input type="password">` blackout & exfiltration guard (`R6`).
  - Zero-dependency local HTTP server (`RealWebFixtureServer`) serving `/crm` and `/vault` for real Safari WebKit rendering with zero internet flakiness.
  - New `skydive-lite real-bench` CLI subcommand supporting `--tasks`, `--trials`, `--live` / `--dry-run`, `--model`, `--fanout`, `--vision-mode`, `--hud`, and `--pretty`.
- **Click-Through Translucent HUD Overlay (`native/macos_bridge.swift`, `src/skydive_lite/bridge_client.py`):**
  - Non-interactive, borderless full-display AppKit overlay (`--hud` flag, per-`exec` `hud` / `hud_label`, and `hud_banner` messages) rendering glowing target reticles, action pills (`LIVE` / `DRY-RUN`), and top-center status banners for Tier-1 safety blocks and `Esc-Esc` halts.
  - Uses `SCContentFilter(display:excludingWindows:)` PID exclusion so external screen recorders (QuickTime / Screen Studio) capture the HUD cleanly while `skydive-lite`'s own `SCStream` and `SCScreenshotManager` never see it (zero feedback loop).
- **Live ANSI Six-Clock Terminal Ticker (`src/skydive_lite/orchestrator.py`, `src/skydive_lite/cli.py`):**
  - Added `on_event` and `hud` hooks to `Orchestrator` and zero-dependency `format_ansi_ticker()` writing live six-clock progress to `stderr` (`--pretty` / `--no-pretty`, respecting `NO_COLOR`) while keeping `stdout` strictly pure JSON.
- **Zero-Gatekeeper Packaging & Auto-Compile (`pyproject.toml`, `src/skydive_lite/bridge_client.py`):**
  - Bundled `native/macos_bridge.swift` inside the Python wheel (`skydive_lite/_native/macos_bridge.swift`).
  - Added `ensure_bridge_binary()` to auto-compile and content-hash cache (`~/.cache/skydive-lite/macos_bridge-<hash>`) via local `swiftc -O` on macOS, enabling 2-command `uv tool install` + `skydive-lite doctor` setup with zero unsigned binary downloads or Gatekeeper prompts.
- **Publication Assets & Chart Upgrades (`bench/charts.py`, `bench/report.py`, `docs/assets/`):**
  - Added hero banner (`docs/assets/hero.svg`) and social preview card (`docs/assets/social_preview.svg`).
  - Upgraded `bench/charts.py` with explicit clipped `p99` outlier callout arrows (`→ ...s`), larger mobile-readable typography, and Suite C (`R1`–`R6`) task reporting support.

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
