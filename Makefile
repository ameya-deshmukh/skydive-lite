.PHONY: help install build-bridge lint test test-linux doctor bench-dry bench-live real-bench real-bench-dry real-bench-live voice-dry charts dashboard wheel clean

MODEL ?= ultrafast
FANOUT ?= auto
BENCH_SUITE ?= b
LINUX_TEST_FILTER := not (test_bridge_binary_exists_and_executable or test_bridge_doctor_cli_outputs_valid_json or test_socket_ or test_cli_doctor_exits_zero_with_json or (test_scenario_passes_end_to_end and T8) or test_asr_stub_transcript_is_deterministic)

.DEFAULT_GOAL := help

help: ## Show available targets
	@awk 'BEGIN {FS = ":.*## "} /^[a-zA-Z0-9_-]+:.*## / {printf "  %-16s %s\n", $$1, $$2}' $(MAKEFILE_LIST)

install: ## Sync Python dependencies via uv
	uv sync

build-bridge: ## Compile the native macOS Swift bridge (macOS 14+ only)
	swiftc -O native/macos_bridge.swift -o native/macos_bridge

lint: ## Run ruff static lint checks
	uv run ruff check .

test: ## Run the full pytest suite (skips macOS-only bridge binary tests on Linux)
	uv run pytest -q

test-linux: ## Run all Linux-compatible pytest suites (matches CI linux-qa)
	uv run pytest -q -rs -k "$(LINUX_TEST_FILTER)"

doctor: ## Inspect native bridge binary, macOS permissions, and ASR backend
	uv run skydive-lite doctor

bench-dry: ## Run scripted dry-run benchmark pipeline check (zero API cost, no live input)
	uv run skydive-lite bench --suite all --dry-run

bench-live: ## Run live Fireworks benchmark (requires FIREWORKS_API_KEY and macOS permissions)
	@test -n "$$FIREWORKS_API_KEY" || (echo "Error: FIREWORKS_API_KEY is not set" >&2; exit 2)
	uv run skydive-lite bench --suite $(BENCH_SUITE) --live --model $(MODEL) --fanout $(FANOUT)

real-bench: ## Run Suite C real-macOS-app dry-run check across R1-R10 (zero OS input)
	uv run skydive-lite real-bench --dry-run --pretty

real-bench-dry: ## Run Suite C real-macOS-app dry-run pipeline check (zero OS input)
	uv run skydive-lite real-bench --dry-run

real-bench-live: ## Run Suite C live real-macOS-app benchmark (R1-R10) with HUD overlay (macOS 14+)
	@test -n "$$FIREWORKS_API_KEY" || (echo "Error: FIREWORKS_API_KEY is not set" >&2; exit 2)
	uv run skydive-lite real-bench --live --hud --pretty --model $(MODEL) --fanout $(FANOUT) --save-redaction-proof docs/assets/vault_redaction_proof.png

voice-dry: ## Run local voice-to-action CLI dry-run smoke test via mock bridge
	uv run skydive-lite voice --wav bench/fixtures/t8_dark_mode.wav --dry-run --mock-bridge --pretty

charts: ## Regenerate benchmark SVG charts from raw JSONL results
	uv run python -m bench.charts benchmarks/results --out-dir benchmarks/charts

dashboard: ## Regenerate interactive single-file benchmark dashboard at docs/index.html
	uv run python -m bench.dashboard benchmarks/results --out docs/index.html

wheel: ## Build distributable wheel (bundles native/macos_bridge.swift)
	uv build --wheel

clean: ## Remove build artifacts, caches, logs, sockets, and compiled bridge binary
	rm -rf .pytest_cache .ruff_cache .mypy_cache dist build htmlcov .coverage logs native/macos_bridge
	rm -rf *.egg-info src/*.egg-info
	find . -maxdepth 4 -type d -name '__pycache__' -not -path './.venv/*' -exec rm -rf {} +
	find . -maxdepth 4 -type f \( -name '*.pyc' -o -name '*.sock' \) -not -path './.venv/*' -delete
