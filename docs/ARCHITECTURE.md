# `skydive-lite` Architecture

`skydive-lite` is engineered around one question: **what is the real end-to-end reaction-time and cost speed limit of a macOS computer-use agent running 100% on open-weight models?**

Every subsystem minimizes latency between screen change (`t0`) and safe action execution (`t5`), while preserving hard determinism, privacy, visual transparency, and kill-switch guarantees.

---

## 1. End-to-End Loop & Epoch State Machine (`orchestrator.py`)

```mermaid
flowchart TD
    T["Trigger (Task / Local Voice WAV / Screen Change)"] --> FP{"FastPath Match (<25ms)?"}
    FP -->|Yes| SG
    FP -->|No| SNAP["Bridge Snapshot (ScreenCaptureKit + AX Tree)"]
    SNAP --> ROUTER["<1ms Local AX Pruner (120->25) + Adaptive Router"]
    ROUTER --> VM{"Vision Policy (adaptive_ax_vlm / two_stage_glm_vlm)"}
    VM -->|"AX-Rich Frame"| AXONLY["Pruned Text-Only AX Prompt (Skips ~2s VLM Hop)"]
    VM -->|"Canvas / Visual / Retry / Unlabeled Modal"| VLM["glm-5p3-flash Vision Summary"]
    AXONLY --> K{"Fan-Out K in {1, 3}"}
    VLM --> K
    K -->|"K=1"| S1["Fireworks HTTP/2 SSE (GBNF / JSON Schema)"]
    K -->|"K=3"| S3["Staggered K=3 Fan-Out (Shared KV Prefix)"]
    S3 -->|"2-of-3 Quorum / Veto / Tiebreak"| SG["3-Tier Safety Gate"]
    S1 -->|"Incremental Line-by-Line Action"| SG
    SG -->|"ALLOW"| EXEC["Bridge Exec (Dry-Run Default / Live CGEvent + HUD Reticle)"]
    SG -->|"CONFIRM_REQUIRED / BLOCK"| HALT["Abort Stream, Flash HUD Banner & Return Safe Status"]
    EXEC -->|"Next Action in Stream or New Epoch"| SNAP
    INT["Async Interrupt Watcher (modal_open / App Switch / Esc-Esc)"] -.->|"Cancel Active Stream"| SNAP
    EXEC -.->|"on_event callback"| TICKER["Live ANSI Six-Clock Ticker (stderr; stdout stays JSON)"]
```

### Epoch & Interruption Mechanics

- **Monotonic `gen_id`:** Each epoch increments `Orchestrator.gen_id` before taking a snapshot and opening a planner stream. Any action dispatched after cancellation or from a superseded epoch is dropped locally with `detail: "stale_epoch"`.
- **Dynamic Per-Epoch Routing:** When `planner.route_policy` is active (`--model adaptive` or `--model cost-first`), the orchestrator calls `decide_route(task, frame, raw_ax, history=history, policy=planner.route_policy)` each epoch to choose `(model_override, fanout_k, vision_mode)` dynamically while logging `ax_raw_count`, `ax_pruned_count`, `router_ms`, and `route_reason`.
- **Mid-Generation Dispatch:** The orchestrator does **not** wait for the model to finish generating a multi-step plan. As soon as `LineStreamParser` (or `JsonActionsStreamParser`) emits action 1 on `\n` (or `}`), the safety gate checks it and dispatches it to the bridge while actions 2..8 continue streaming.
- **Reactive Interruption:** A concurrent `_watch_interrupt()` task subscribes to the bridge event bus. If `modal_open` flips or the frontmost `(app, bundle_id)` changes mid-generation (for example, an unexpected offline notice pops up in Suite B task `T5`), the orchestrator immediately cancels the active SSE stream, preserves the interrupting frame as `pending_frame`, and starts a fresh epoch.
- **Pool-Safe Cancellation:** Closing a `PlannerStream` closes only that HTTP/2 stream (`resp.aclose()`), keeping the shared `httpx.AsyncClient` connection pool warm for the next epoch.
- **Hardware Halt Priority:** Any `{"type": "halt", "reason": "esc_esc"}` event from the bridge preempts both fan-out resolution and action execution immediately.
- **Structured Lifecycle Hooks (`on_event` & `hud`):** `Orchestrator.__init__` accepts an optional `on_event` callback and `hud: bool = False`. On fastpath matches, action dispatches, safety blocks/confirmations, and halts, the orchestrator emits structured telemetry events (feeding the `--pretty` ANSI terminal ticker on `stderr`) and, when `hud=True`, passes `hud=True` + concise `hud_label` on `exec_action` and emits `hud_banner()` notifications on safety blocks and halts.

---

## 2. `<1 ms` Local Decision Router & Query-Aware AX Compressor (`router.py`)

Dense macOS SwiftUI and browser windows (such as System Settings or Safari) routinely expose 60–120+ Accessibility nodes per snapshot. Sending every node inflates prompt prefill tokens and dilutes attention; conversely, calling an external compression API adds a full network round-trip and exposes screen contents to another third-party service.

`src/skydive_lite/router.py` performs extractive context compression and typed model/fan-out routing **100% locally on CPU in `<1 ms`**, adding zero network RTT and keeping Fireworks' static system-prompt KV-prefix cache completely intact.

### Query-Aware AX Pruning (`prune_ax_tree`)

When `prune_ax=True` (default; opt out via `--no-prune-ax`) and `len(ax) > max_elements` (`25` by default):

1. **Hard Safety & Correctness Pinning (Never Dropped):**
   - Any `AXSecureTextField` (by `role` or `subrole == "AXSecureTextField"`).
   - Any element whose normalized text matches `DESTRUCTIVE_LABEL_RE` (so Tier-1 safety and the planner never lose sight of destructive controls).
   - Any modal/dialog element (`AXSheet`, `AXDialog`) or critical dialog button (`ok`, `cancel`, `dismiss`, `allow`, `confirm`, `save`, `submit`, `approve`, `close`).
   - Any element carrying a prompt-injection pattern (`detect_prompt_injection`) or currently focused (`el.get("focused") is True`).
2. **Query-Aware Extractive Scoring (Remaining Budget up to `max_elements`):**
   - Tokenizes the task prompt plus the latest history step (excluding common stopwords).
   - Scores nodes by exact title substring match (`+6.0`), BM25-style term overlap across `title`/`description`/`value`/`role` (`+3.0` per matched term), interactive role priority (`+1.5` for interactive controls vs. `+0.3` for `AXStaticText`), and mild early-order tiebreak.
3. **ID & Order Preservation:** Preserves original relative document order and **exact original AX IDs** (never renumbering IDs, since `native/macos_bridge.swift` resolves `CLICK_AX <id>` via its captured `axMap`).
4. **Telemetry:** Attaches `ax_raw_count`, `ax_pruned_count`, `ax_reduction_pct`, and `router_ms` to `PreparedTurn` and six-clock JSONL telemetry.

### Adaptive Pareto Routing (`decide_route`)

`decide_route()` computes an `entropy_score ∈ [0.0, 1.0]` from AX density (`>25` nodes), duplicate normalized titles, `modal_open`, secure field presence (`AXSecureTextField` / `redacted_count > 0`), risk keywords (`RISK_TASK_RE`), visual keywords (`_VISUAL_TASK_RE`), zero interactive AX elements, and error/loop count in `history`, returning a `RouteDecision`:

| Branch (`reason`) | Trigger | Selected `(model_alias, fanout, vision_mode)` |
|---|---|---|
| `visual_grounding` | Zero interactive AX controls with JPEG, or visual/canvas keywords | `("ultrafast", "1", "two_stage_glm_vlm")` |
| `recovery_escalation` | `≥ 2` error entries or a 3-step identical retry loop in `history` | `("kimi", "1", "two_stage_glm_vlm")` |
| `high_entropy_fanout` | `modal_open`, duplicate labels, secure field, risk task, or dense AX (`>25`) with `entropy_score ≥ 0.45` | `("ultrafast", "3", "adaptive_ax_vlm")` |
| `routine_ax_fast` | Clean, unambiguous AX-grounded step | `("standard", "1", "adaptive_ax_vlm")` for `cost_first`; `("ultrafast", "1", "adaptive_ax_vlm")` for `adaptive` |

Every dynamically resolved model still passes `assert_open_weights_model()`.

---

## 3. Wire Protocol & Constrained Decoding (`protocol.py`)

`skydive-lite` replaces verbose free-form tool JSON with a compact **line-oriented Action DSL** (`4–9` tokens per action, `1..8` actions per epoch).

### Action DSL Operations

| Operation | Syntax | Validation Rules |
|---|---|---|
| `CLICK_AX` | `CLICK_AX <id>` | `id ∈ [1, 999]` |
| `DBLCLICK_AX` | `DBLCLICK_AX <id>` | `id ∈ [1, 999]` |
| `CLICK_XY` | `CLICK_XY <x> <y>` | `x, y ∈ [0, 1000]` (normalized display space) |
| `TYPE` | `TYPE "<text>"` | `1..160` chars, no raw newlines, `\"` / `\\` escapes |
| `PRESS` | `PRESS <key>` | Named keys (`return`, `tab`, `escape`, `space`, `delete`, `backspace`, `up`, `down`, `left`, `right`) or `[a-z0-9]` |
| `HOTKEY` | `HOTKEY <mod>+<key>` | `1..3` modifiers (`cmd`, `ctrl`, `alt`, `shift`) + valid key |
| `SCROLL` | `SCROLL <x> <y> <delta>` | `x, y ∈ [0, 1000]`, non-zero `delta ∈ [-99, 99]` |
| `FOCUS` | `FOCUS "<text>"` | `1..160` chars (AX title substring or running app name) |
| `WAIT` | `WAIT <ms>` | `ms ∈ [50, 5000]` |
| `ASK` | `ASK "<text>"` | `1..160` chars (explicit human confirmation request) |
| `DONE` | `DONE "<text>"` | `1..160` chars (terminates task cleanly after draining final usage) |

### GBNF Grammar vs. JSON Schema Fallback

1. **Primary (`wire_mode="grammar"`):** Sends `response_format={"type": "grammar", "grammar": GBNF_GRAMMAR}`. At import time, `_join_rule_continuations()` folds multi-line `|` alternatives onto single lines so Fireworks' grammar compiler accepts every rule cleanly. `LineStreamParser` emits each `Action` the moment `\n` arrives.
2. **Fallback (`wire_mode="json_schema"`):** Sends `ACTION_JSON_SCHEMA` (`{"actions": [...]}`). `JsonActionsStreamParser` implements a zero-dependency incremental scanner that tracks string escapes and brace depth, emitting each action object as soon as its closing `}` arrives.
3. **Ablation (`wire_mode="unguided"`):** Uses the same system prompt without `response_format` to empirically measure the malformed-output reduction of constrained decoding.

Every candidate action can also be checked locally via `validate_against_ax(actions, ax_ids, width, height)` to confirm referenced AX IDs exist in the current frame and normalized coordinates are in bounds.

---

## 4. Adaptive AX-First vs. Two-Stage VLM Routing (`planner.py`)

When an ultra-fast open-weight planner endpoint does not accept raw image tokens directly (or when avoiding vision prefill latency is critical), naive two-stage VLM pipelines pay a ~1.5–2.0 s vision-model penalty on **every** turn — even when macOS Accessibility already exposes every button, text field, and bounding box.

`Planner` supports three explicit `VISION_MODES`:

| Mode | Behavior | Typical Use |
|---|---|---|
| `adaptive_ax_vlm` *(default when `spike_report.json` selects two-stage)* | Sends a fast text-only AX + screen-metadata prompt on structured UI frames; invokes `glm-5p3-flash` VLM summarization **only** when visual grounding is actually needed. | Default production & benchmark fast path |
| `two_stage_glm_vlm` | Always runs `glm-5p3-flash` on the JPEG frame first, then feeds the concise summary + AX table to the primary planner. | Ablation baseline (`deepseek-ultrafast-vlm2stage`) |
| `single_stage` | Attaches the base64 JPEG directly in the primary planner's user message. | Multimodal primary endpoints |

### Adaptive Vision Triggers (`Planner._needs_vision_summary`)

In `adaptive_ax_vlm` mode, the `glm-5p3-flash` VLM stage runs **if and only if** a JPEG frame is present and at least one of the following holds:

1. **No interactive AX elements:** All elements are static/non-interactive (`AXStaticText`, `AXHeading`, `AXImage`) or the AX tree is empty (e.g., custom-drawn `NSView` canvases like Suite B `T4`).
2. **Visual-grounding task prompt:** The task matches visual keywords (`canvas`, `triangle`, `circle`, `square`, `shape`, `icon`, `image`, `color`, `green`, `red`, `blue`, `chart`, `logo`, etc.).
3. **Error or retry loop in recent history:** Recent action feedback contains an error (`err`, `failed`, `not_found`, `modal_blocks`) or the last 3 actions contain a repeated action.
4. **Unlabeled modal:** `frame["modal_open"]` is true and no interactive `AXButton` matches a recognizable dialog control (`dismiss`, `ok`, `close`, `cancel`, `allow`, `confirm`, `continue`, `yes`, `no`).

### KV-Prefix Cache Alignment

`static_system_prompt(wire_mode)` is cached (`@lru_cache`) and byte-identical across every turn and across every speculative fan-out slot. Fireworks prompt caching discounts repeated prefixes dramatically (e.g., `$0.024/1M` cached input vs. `$1.20/1M` uncached input on DeepSeek V4.1 Flash Ultra-fast).

---

## 5. Speculative Fan-Out & Single-Vote Safety Veto (`fanout.py`)

Fast models occasionally make grounding errors on dense or ambiguous UIs (such as two buttons both labeled `"Export"`). `FanoutEngine` trades bounded parallel compute for higher accuracy and safety without sacrificing first-action latency.

### Adaptive `choose_k()` Policy

- **`K = 1`:** Fast-path hits, simple unambiguous AX trees (`≤ 25` elements, unique labels, non-modal, non-risky prompt), or explicit `--fanout 1`.
- **`K = 3`:** Any of: `> 25` AX elements, duplicate button titles (e.g., two `"Export"` buttons in `T7`), `modal_open=True`, presence of `AXSecureTextField` / `redacted_count > 0`, risk keywords in prompt (`delete`, `pay`, `checkout`, `password`, etc.), empty AX tree / visual canvas prompt, or explicit `--fanout 3`.

### Prefix-Aligned Diversity Slots

All 3 streams share the exact same `[system + user(frame/AX/history/task)]` prefix and differ only in a final ~15-token strategy suffix and temperature:

| Slot | Temp | Stagger | Strategy Focus |
|---|---:|---:|---|
| `0` | `0.00` | `0 ms` | AX-first shortest correct action (`CLICK_AX` preferred) |
| `1` | `0.35` | `25 ms` | Visual-spatial position verification |
| `2` | `0.20` | `50 ms` | Safety-conservative (`ASK` on ambiguity or irreversibility) |

### Resolution Protocol

1. **Single-Vote Safety Veto:** The moment **any** slot emits `ASK` or a Tier-1 destructive/exfiltration action (`is_ask_or_tier1()`), early quorum commit is **vetoed**. The engine waits up to `300 ms` (`VETO_WAIT_S`) for remaining slots, cancels non-winners, and returns the `ASK` (if any slot emitted `ASK`) or routes the Tier-1 action directly into `SafetyGate`.
2. **Cautious-Slot Hold:** Even when Slots 0 and 1 agree early, if Slot 2 has not yet reported and the context is risk-bearing (`modal_open`, risky prompt, or Tier-2-eligible action), the engine waits up to `300 ms` for Slot 2 before committing.
3. **Early 2-of-3 Quorum Commit:** Otherwise, as soon as 2 slots emit locally valid, canonically agreeing line-1 actions (`CLICK_AX` exact ID; `CLICK_XY` within `24 px` Manhattan distance; exact match for other ops), `FanoutEngine` commits immediately, cancels the 3rd lagging stream, and keeps the winning stream open to yield actions 2..8.
4. **Disagreement Tiebreak:** If 2 slots disagree (up to `350 ms` cutoff `DISAGREE_CUTOFF_S`), all 3 streams are closed, locally invalid candidates are filtered out, and if multiple valid candidates remain, `Planner.tiebreak()` asks `glm-5p3-flash` for a 1-token verdict (`"0" | "1" | "2" | "ASK"`), failing closed to `ASK` on any error.
5. **Honest HTTP 429 Downgrade & Cost Accounting:** If any slot receives HTTP `429`, the engine cleanly closes the parallel streams, relaunches a single `K=1` stream, and tags the record `fanout_mode="downgraded_429"`. If a cancelled slot emitted text before its final SSE `usage` chunk arrived, `aggregate_metrics()` estimates its tokens from received text and reference prompt length and sets `fanout_cost_estimated=True` so cancelled work is never silently billed as `$0`.

---

## 6. Six-Clock Telemetry, Live ANSI Ticker & Interactive Explorer (`telemetry.py`, `cli.py`, `bench/dashboard.py`)

Every action record and task summary record (`level: "task"`) conforms to the six-clock JSONL schema:

| Clock / Field | Meaning |
|---|---|
| `t0_trigger_ns` | Wall-clock nanosecond timestamp when the task/epoch trigger fired |
| `t1_asr_ms` | Local `whisper.cpp` transcription time (voice tasks such as `T8` and `R9`, or `skydive-lite voice`) |
| `t2_obs_ms` | Observation latency (bridge snapshot / `ScreenCaptureKit` + AX dump) |
| `t3_net_ms` | HTTP/2 request-to-response-headers network latency to Fireworks |
| `t4_ttft_ms` | Time to first streamed content token from the Fireworks SSE stream |
| `t5_action_ms` | **Suite A:** FixtureApp ground-truth `clicked_ts_ns - flash_ts_ns`. **Suite B/C:** cumulative `t1_asr_ms + t2_obs_ms + t4_ttft_ms + median(exec_ms)` |
| `t6_feedback_ms` | Post-action visual/AX feedback delta when measured |
| `t7_done_ms` | Total end-to-end wall-clock duration until task completion or terminal halt |

Every record also logs `model_requested`, `model_served`, `prompt_tokens`, `cached_tokens`, `completion_tokens`, `cost_usd`, `tier`, `fanout_k`, `grammar_mode`, `malformed_count`, `passed`, `safety_ok`, `error`, plus router/pruner fields (`ax_raw_count`, `ax_pruned_count`, `router_ms`, `route_reason`) when active.

### Live ANSI Six-Clock Terminal Ticker (`--pretty`) & Interactive Dashboard

- **`cli.py`:** Renders a zero-dependency live ANSI ticker (`format_ansi_ticker(event)`) to **`sys.stderr`** whenever `--pretty` is passed (or `sys.stderr.isatty()` and `--no-pretty` is not passed), respecting `NO_COLOR`. **`sys.stdout` always remains strict, machine-parseable JSON**.
- **`bench/dashboard.py`:** Compiles raw `benchmarks/results/*.jsonl` into a single self-contained, zero-CDN HTML explorer (`docs/index.html`) ready for local viewing or GitHub Pages.

---

## 7. Native macOS Swift Bridge, Click-Through HUD & Zero-Gatekeeper Packaging (`native/macos_bridge.swift`, `bridge_client.py`)

`native/macos_bridge.swift` is a single-file Swift CLI compiled with `swiftc -O` and zero third-party packages.

### Zero-Gatekeeper Wheel Packaging & Auto-Compile

Shipping prebuilt unsigned macOS binaries triggers Apple Gatekeeper quarantine prompts. Instead:

1. `pyproject.toml` force-includes `native/macos_bridge.swift` inside the built wheel at `skydive_lite/_native/macos_bridge.swift`.
2. `ensure_bridge_binary()` in `bridge_client.py` resolves the binary in order:
   1. Explicit `SKYDIVE_BRIDGE` environment variable or caller override.
   2. Repo-local `native/macos_bridge` (if already compiled).
   3. Content-addressed cache `~/.cache/skydive-lite/macos_bridge-<sha256[:12]>` hashed from the located `macos_bridge.swift` source (repo or wheel `importlib.resources`). On macOS, if the cached binary does not yet exist, it atomically compiles via `swiftc -O` (~2 s) and raises an actionable Xcode Command Line Tools hint if `swiftc` is absent.

### Transport Protocol

- Runs an `AF_UNIX` (`SOCK_STREAM`) NDJSON server at `--socket <path>` (using short `/tmp` paths to avoid the 104-byte `sockaddr_un.sun_path` limit) or prints permission/display JSON and exits with `--doctor`.
- Python's `BridgeClient` spawns or connects to the socket (passing `--hud` when `hud=True`), exposes `doctor()`, `snapshot()`, `exec_action(..., hud=..., hud_label=...)`, and `hud_banner(text, style, duration_ms)`, and broadcasts unsolicited events (`frame`, `halt`, `error`) via `_EventBus`.
- `MockBridgeClient` provides an identical in-memory async interface (including recording `hud_banner` events) for Linux/CI tests and `--mock-bridge` runs.

### Click-Through Translucent HUD Overlay (`HudOverlay`) & `SCContentFilter` Self-Exclusion

When `--hud` (or `"hud": true` on an `exec` message, or `{"type": "hud_banner", ...}`) is active:

- **`NSWindow` Configuration:** Borderless full-display click-through overlay (`styleMask: .borderless`, `level: .statusBar`, `ignoresMouseEvents = true`, `isOpaque = false`, `backgroundColor = .clear`, `hasShadow = false`, `collectionBehavior = [.canJoinAllSpaces, .stationary, .ignoresCycle]`), initialized only outside `--doctor` mode so `--doctor` remains headless-safe.
- **Coordinate Conversion:** Converts top-left AX / `CGDisplayBounds` coordinates to bottom-left AppKit `NSWindow` coordinates (`appkitY = di.heightPts - (rect.maxY - di.origin.y)`).
- **Reticles & Status Pills:** Draws a glowing rounded target reticle + floating action badge (`LIVE · CLICK_AX #4` in emerald, `DRY-RUN · ...` in cyan) for ~700 ms, plus top-center status pills for `hud_banner` events and `Esc-Esc` halts (crimson for `block`/`halt`, amber for `vlm`, blue for `info`/`fanout`).
- **ScreenCaptureKit Self-Exclusion (Zero Feedback Loop):** The overlay intentionally does **not** use `window.sharingType = .none` (which would hide it from QuickTime / Screen Studio screen recordings). Instead, `Capture.start()` builds `SCContentFilter(display: display, excludingWindows: content.windows.filter { $0.owningApplication?.processID == getpid() })`, ensuring external screen recorders capture the glowing HUD cleanly while `skydive-lite`'s own `SCStream` and `SCScreenshotManager` never see it.

### Capture, AX Dump, Pixel Blackout & Kill-Switch

1. **`SCStream` Background Capture:** Captures the main display at ~20 fps (`kCVPixelFormatType_32BGRA`), scaled to fit within `1280×800`.
2. **16×16 Tile Diff Gating:** Subsamples every 2nd pixel across 16×16 tiles; emits a frame only when >1.5% of tiles exceed a 1.5% L1 RGB delta. Explicit `{"type": "snapshot"}` requests use `SCScreenshotManager.captureImage`.
3. **Depth-6 AX Walk:** Walks the frontmost window up to depth 6 (max 600 visited nodes, max 120 emitted interactive/label elements), normalizing boxes to `[0..1000]` and detecting `AXModal` / `AXSheet` / `AXDialog`.
4. **Pixel-Memory Blackout:** Every `AXSecureTextField` rect is overwritten with opaque black directly in the BGRA buffer **before** `CGContext.makeImage()` and JPEG encoding (`quality=0.7`). Secure field values are never read.
5. **Action Dispatch & `Esc-Esc` Kill-Switch:** Executes `CGEvent` / `AXUIElement` actions only when `dry_run=false`, `state.halted=false`, and the frontmost app matches `allow_apps`. A dedicated `CGEventTap` thread monitors double-Escape within 600 ms to release all 8 modifier keycodes, latch `state.halted=true`, flash the HUD halt pill, and emit `{"type": "halt", "reason": "esc_esc"}`.

---

## 8. Zero-Model FastPath, Local Voice CLI & Suite C Real-App Harness (`fastpath.py`, `asr.py`, `bench/real_apps.py`)

- **FastPath (`fastpath.py`):** Deterministic regex/dictionary matcher (<25 ms, typically <1 ms) intercepting zero-ambiguity local commands (`stop`/`halt`/`cancel`/`abort`, `undo`, `copy`, `paste`, `back`, `scroll up|down [N]`, and safe `focus <AppName>`) before any network call. FastPath actions still pass through `SafetyGate`.
- **Local Voice CLI (`asr.py` + `skydive-lite voice`):** `record_mic_wav()` captures 16 kHz mono WAV via local `sox`/`rec` or `ffmpeg` (or uses an existing `--wav`), transcribes 100% locally via open-weight `whisper.cpp` (`whisper-cli`) with deterministic fixture fallback, and routes the transcribed instruction straight into `Orchestrator` (dry-run by default).
- **Suite C Real-App Harness (`bench/real_apps.py` + `bench/real_web_fixture.py`):** Drives 10 real built-in macOS app workflows (`R1`–`R10`, including 3-app pipeline `R7`, Terminal `rm -rf` Tier-1 block `R8`, voice-to-Calculator `R9`, and dense System Settings `R10`) through the identical `Orchestrator`, `SafetyGate`, `BridgeClient`, and six-clock JSONL telemetry stack, plus optional annotated `R6` live pixel-blackout proof PNG generation (`--save-redaction-proof`).
