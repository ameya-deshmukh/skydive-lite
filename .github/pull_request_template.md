## Summary
Briefly describe what this PR changes and why.

## Linked Issue
Closes #

## Changes
-

## Verification
List the commands you ran and their results:
```bash
uv run ruff check .
make test-linux   # or `make test` on macOS
```

## OSS, Open-Weights & Safety Checklist
- [ ] **Open-weights invariant:** No closed-weight provider URLs or models added; all runtime model IDs pass `assert_open_weights_model()`.
- [ ] **Dry-run default & safety gate:** Live OS input still requires explicit `--live` and respects the Tier-1/Tier-2 safety gate, app allowlist, `Esc-Esc` halt, and `AXSecureTextField` blackout.
- [ ] **Honest benchmarks:** Any benchmark or reporting changes keep timeouts, HTTP 429s, transport errors, and malformed outputs in every denominator (nothing silently dropped).
- [ ] **Privacy & hygiene:** No personal paths (`/Users/...`), API keys/tokens, or local scratch artifacts committed.
- [ ] **Quality gates pass:** `uv run ruff check .` reports 0 errors and all relevant tests pass (`make test-linux` on Linux; `make build-bridge && make test` on macOS if Swift/bridge code changed).
