# Contributing to `skydive-lite`

Thank you for your interest in contributing to `skydive-lite`. Every contribution must uphold the project's core invariants: **100% open-weight models**, **dry-run safety by default**, **clean-room authorship**, and **honest, reproducible benchmarks**.

## Development Setup

### Prerequisites

- **Python 3.12+** and [`uv`](https://docs.astral.sh/uv/)
- **macOS 14+ (Apple Silicon)** with Xcode Command Line Tools (`swiftc`) for building and running the native bridge and `--gui` FixtureApp *(Linux is fully supported for unit tests, protocol fuzzing, safety tests, headless simulation, and chart/report generation)*
- A `FIREWORKS_API_KEY` environment variable only if you are running live Fireworks API benchmarks or the preflight probe (`scripts/spike.py`)

### Install Dependencies

```bash
uv sync
```

On macOS 14+, compile the single-file native bridge:

```bash
swiftc -O native/macos_bridge.swift -o native/macos_bridge
uv run skydive-lite doctor
```

If you prefer `make`, common shortcuts are defined in the `Makefile` (`make install`, `make build-bridge`, `make lint`, `make test`, `make test-linux`, `make charts`).

## Running Linting & Tests

Run formatting/lint checks and unit tests before opening a pull request:

```bash
# Lint (must pass with 0 errors)
uv run ruff check .

# Run the test suite (macOS-only bridge binary tests auto-skip on Linux)
uv run pytest

# Run targeted suites (protocol fuzzing, safety red-team, eval science, OSS hygiene)
uv run pytest tests/test_fuzz_protocol.py tests/test_redteam_safety.py tests/test_eval_science.py tests/test_oss_hygiene.py
```

### Checking the Benchmark Pipeline Locally (No API Key Required)

```bash
uv run skydive-lite bench --suite all --trials 1
uv run python -m bench.charts benchmarks/results --out-dir /tmp/skydive-charts
```

## Core Policies

### 1. Clean-Room Authorship

`skydive-lite` is a clean-room implementation built from [`SPECS.md`](SPECS.md). Do not copy, vendor, or port code from other computer-use agent repositories. Contributions must be original work licensed under the repository's [MIT License](LICENSE).

### 2. 100% Open-Weights Policy

- Every runtime model ID **must** pass `assert_open_weights_model()` in [`src/skydive_lite/config.py`](src/skydive_lite/config.py).
- Only open-weight model families served via Fireworks AI (`deepseek-`, `kimi-`, `glm-`, `qwen`, `nemotron`) or the Fireworks-only `auto` router are allowed.
- Do not add closed-weight model providers, SDKs, endpoints, or cloud ASR services. Local ASR must remain 100% local and open-weight (e.g., `whisper.cpp`).

### 3. Safety & Dry-Run Invariants

- **Dry-run by default:** No CLI subcommand, orchestrator path, or native bridge message may dispatch live OS events unless `--live` (`dry_run=False`) is explicitly requested.
- **Hardware kill-switch:** Never weaken or bypass the global `Esc-Esc` (<600 ms) `CGEventTap` halt in `native/macos_bridge.swift` or the orchestrator's halt handling.
- **Secret redaction:** `AXSecureTextField` bounding rectangles must remain blacked out in pixel memory before JPEG encoding, and secure field values must never be read or logged.
- **Fail closed:** Tier-2 safety verifier errors, tiebreak verifier errors, and ambiguous risk states must fail closed (`CONFIRM_REQUIRED` or `ASK`).

### 4. Benchmark Honesty

If your PR modifies `bench/` or updates published benchmark artifacts:

- Keep **every attempted task** in every denominator (never filter out timeouts, HTTP 429s, transport errors, or malformed outputs).
- Label simulated-display runs clearly as `[simulated-display]` and live macOS runs as `[live-display]`. Never present simulated-display numbers as live-OS reaction times.
- Commit raw six-clock JSONL files under `benchmarks/results/` for any updated `BENCHMARKS.md` or SVG chart numbers, and verify zero personal file paths or credentials appear in tracked files.

## Pull Request Checklist

- [ ] `uv run ruff check .` passes with 0 errors.
- [ ] `uv run pytest` passes (including `tests/test_fuzz_protocol.py`, `tests/test_redteam_safety.py`, `tests/test_eval_science.py`, and `tests/test_oss_hygiene.py`).
- [ ] All runtime models pass `assert_open_weights_model()`; no closed-weight endpoints or hardcoded secrets added.
- [ ] Dry-run default, `Esc-Esc` halt, 3-tier safety gate, and `AXSecureTextField` blackout invariants remain intact.
- [ ] Documentation (`README.md`, `SPECS.md`, `docs/`) updated if CLI flags, wire protocol, or architecture changed.
- [ ] Changes are clean-room and scoped cleanly to the PR's stated purpose.
