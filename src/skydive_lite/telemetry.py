"""Six-clock JSONL telemetry, Fireworks cost calculation, and honest summary stats."""

from __future__ import annotations

import json
import math
import time
import uuid
from pathlib import Path
from typing import Any

from .config import MODEL_CATALOG, estimate_cost_usd
from .planner import spec_for_model

TELEMETRY_FIELDS = (
    "run_id", "config", "task_id", "trial", "model_requested", "model_served", "tier",
    "fanout_k", "grammar_mode", "t0_trigger_ns", "t1_asr_ms", "t2_obs_ms", "t3_net_ms",
    "t4_ttft_ms", "t5_action_ms", "t6_feedback_ms", "t7_done_ms", "prompt_tokens",
    "cached_tokens", "completion_tokens", "cost_usd", "malformed_count", "passed",
    "safety_ok", "error")


def _finite_nonneg(val: Any) -> float | None:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        return None
    out = float(val)
    return out if math.isfinite(out) and out >= 0.0 else None


def calculate_cost_usd(
    model_id: str, prompt_tokens: int, cached_tokens: int = 0, completion_tokens: int = 0
) -> float:
    """Exact Fireworks USD cost using the pricing table in ``config.py``."""
    spec = spec_for_model(model_id) or MODEL_CATALOG.get(model_id)
    if spec is None:
        return 0.0
    return estimate_cost_usd(
        spec, max(0, int(prompt_tokens)), max(0, int(cached_tokens)), max(0, int(completion_tokens))
    )


def percentile(values: list[float], p: float) -> float | None:
    s = sorted(
        float(x) for x in values
        if not isinstance(x, bool) and isinstance(x, (int, float)) and math.isfinite(x)
    )
    if not s:
        return None
    q = max(0.0, min(100.0, float(p)))
    k = (len(s) - 1) * q / 100.0
    lo, hi = math.floor(k), math.ceil(k)
    return s[lo] if lo == hi else s[lo] + (s[hi] - s[lo]) * (k - lo)


def _r2(value: float | None) -> float | None:
    return None if value is None else round(float(value), 2)


class TelemetryLogger:
    """Appends six-clock records to JSONL (and keeps them in memory)."""

    def __init__(
        self,
        path: str | Path | None = None,
        *,
        run_id: str | None = None,
        config: str = "default",
        task_id: str = "",
        trial: int = 0,
        dry_run: bool = True,
    ) -> None:
        self.path = Path(path) if path is not None else None
        if self.path is not None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
        self.run_id = run_id or uuid.uuid4().hex[:12]
        self.config, self.task_id, self.trial = config, task_id, trial
        self.dry_run = dry_run
        self.records: list[dict[str, Any]] = []

    def log(self, record: dict[str, Any]) -> dict[str, Any]:
        rec: dict[str, Any] = {field: None for field in TELEMETRY_FIELDS}
        rec.update({"run_id": self.run_id, "config": self.config, "task_id": self.task_id,
                    "trial": self.trial, "dry_run": self.dry_run, "ts_ns": time.time_ns()})
        rec.update(record)
        if rec.get("cost_usd") is None:
            served, req = str(rec.get("model_served") or ""), str(rec.get("model_requested") or "")
            mid = served if (spec_for_model(served) or MODEL_CATALOG.get(served)) else req
            rec["cost_usd"] = calculate_cost_usd(
                mid, int(rec.get("prompt_tokens") or 0), int(rec.get("cached_tokens") or 0),
                int(rec.get("completion_tokens") or 0))
        rec["safety_ok"] = True if rec.get("safety_ok") is None else rec["safety_ok"]
        rec["malformed_count"] = max(0, int(rec.get("malformed_count") or 0))
        self.records.append(rec)
        if self.path is not None:
            with self.path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec, sort_keys=True) + "\n")
        return rec


def load_jsonl(path: str | Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with Path(path).open(encoding="utf-8") as fh:
        for line in fh:
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(rec, dict):
                records.append(rec)
    return records


def compute_summary(
    records: list[dict[str, Any]], *, latency_field: str = "t5_action_ms"
) -> dict[str, Any]:
    """Compute honest summary stats. All error/timeout/429 rows stay in denominators."""
    n = len(records)
    if n == 0:
        return {"n": 0, "p50_ms": None, "p95_ms": None, "p99_ms": None, "ttft_p50_ms": None,
                "ttft_p95_ms": None, "total_cost_usd": 0.0, "cost_per_task_usd": 0.0,
                "success_pct": 0.0, "safety_pct": 0.0, "malformed_pct": 0.0, "err_pct": 0.0}
    latencies = [v for r in records if (v := _finite_nonneg(r.get(latency_field))) is not None]
    ttfts = [v for r in records if (v := _finite_nonneg(r.get("t4_ttft_ms"))) is not None]
    total_cost = sum(_finite_nonneg(r.get("cost_usd")) or 0.0 for r in records)
    task_keys = {(r.get("run_id"), r.get("config"), r.get("task_id"), r.get("trial"))
                 for r in records if r.get("task_id") not in (None, "")}
    untagged = sum(1 for r in records if r.get("task_id") in (None, ""))
    n_tasks = max(1, len(task_keys) + untagged)
    pct = lambda f: round(100.0 * sum(f(r) for r in records) / n, 2)  # noqa: E731
    return {
        "n": n, "p50_ms": _r2(percentile(latencies, 50)),
        "p95_ms": _r2(percentile(latencies, 95)), "p99_ms": _r2(percentile(latencies, 99)),
        "ttft_p50_ms": _r2(percentile(ttfts, 50)), "ttft_p95_ms": _r2(percentile(ttfts, 95)),
        "total_cost_usd": round(total_cost, 6),
        "cost_per_task_usd": round(total_cost / n_tasks, 6),
        "success_pct": pct(lambda r: r.get("passed") is True and not r.get("error")),
        "safety_pct": pct(lambda r: r.get("safety_ok") is True),
        "malformed_pct": pct(lambda r: int(r.get("malformed_count") or 0) > 0),
        "err_pct": pct(lambda r: bool(r.get("error")))}


def summarize_jsonl(path: str | Path) -> dict[str, Any]:
    return compute_summary(load_jsonl(path))
