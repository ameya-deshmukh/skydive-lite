---
name: Bug report
about: Report a bug in skydive-lite, the native macOS bridge, or the benchmark suite
title: "[bug] "
labels: bug
assignees: ""
---

## Summary
A concise description of what went wrong.

## Environment
- **macOS version:** (e.g. macOS 14.7 / 15.2, or Linux for headless/CI tests)
- **Hardware:** (e.g. Apple M3 Pro, 18 GB)
- **Python / `uv` version:** (output of `python3 --version` and `uv --version`)
- **Commit / version:** (output of `git rev-parse --short HEAD` or package version)

<details>
<summary><code>uv run skydive-lite doctor</code> output (redact any local paths if needed)</summary>

```json
Paste JSON output here
```

</details>

## Steps to Reproduce
1. Exact command run (note whether `--dry-run`, `--sim-display`, or `--live` was used):
   ```bash
   uv run skydive-lite ...
   ```
2. Model / fan-out / wire-mode flags used.
3. Observed steps leading to the failure.

## Expected Behavior
What you expected to happen.

## Actual Behavior
What actually happened, including full traceback or error JSON.

## Telemetry / Logs (Optional)
Attach or paste relevant redacted six-clock JSONL lines if applicable. Please do **not** include `FIREWORKS_API_KEY` or personal screen contents.
