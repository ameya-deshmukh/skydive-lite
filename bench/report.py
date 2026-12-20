"""Aggregate six-clock JSONL benchmark results into an honest BENCHMARKS.md.

Honesty rules: every attempted task stays in every denominator — timeouts,
HTTP 429s, transport errors, and malformed outputs count as failures in
``Success%`` and appear in ``Err%``; nothing is dropped or retried silently.
Losses (e.g. Ultra-fast costing more $/task than Standard) are printed
explicitly, never hidden.
"""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from skydive_lite.telemetry import load_jsonl, percentile

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = REPO_ROOT / "BENCHMARKS.md"


def task_records(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Only task-level rows feed the benchmark table (action rows are detail).

    Task rows are written by ``bench/runner.py`` with ``level="task"``; per-action
    rows carry no ``level`` key and must never inflate the denominators.
    """
    return [r for r in records if r.get("level") == "task"]


def _num(val: Any) -> float | None:
    return None if isinstance(val, bool) or not isinstance(val, (int, float)) else float(val)


def _eff_t5(rec: dict[str, Any]) -> float | None:
    t5, t4 = _num(rec.get("t5_action_ms")), _num(rec.get("t4_ttft_ms"))
    if t5 is None:
        return None
    return (t4 + t5) if (rec.get("task_id") != "A" and t4 is not None and t4 > t5) else t5


def _rel_source(path_str: str) -> str:
    p = Path(path_str)
    try:
        return str(p.resolve().relative_to(REPO_ROOT.resolve()))
    except ValueError:
        return p.name if p.is_absolute() else path_str


_VOICE_TASK_IDS = frozenset({"T8", "R9"})
_SYSTEM1_MODEL_MARKERS = ("lexical-ax", "mlx-community/", "qwen2.5:0.5b", "qwen2.5-0.5b", "system1")


def _is_system1_row(rec: dict[str, Any]) -> bool:
    if rec.get("system1_used") is True:
        return True
    if rec.get("system1_backend"):
        return True
    gm = str(rec.get("grammar_mode") or "").strip().lower()
    if gm == "system1" or gm.startswith("system1:"):
        return True
    ms = str(rec.get("model_served") or "").strip().lower()
    if ms and any(tok in ms for tok in _SYSTEM1_MODEL_MARKERS):
        return True
    models = rec.get("models_served")
    if isinstance(models, list):
        for m in models:
            ml = str(m or "").strip().lower()
            if ml and any(tok in ml for tok in _SYSTEM1_MODEL_MARKERS):
                return True
    return False


def _has_system1_signal(rec: dict[str, Any]) -> bool:
    return ("system1_used" in rec) or ("system1_backend" in rec) or _is_system1_row(rec)


def _ax_reduction_val(rec: dict[str, Any]) -> float | None:
    val = _num(rec.get("ax_reduction_pct"))
    if val is not None:
        return val
    raw = _num(rec.get("ax_raw_count"))
    pruned = _num(rec.get("ax_pruned_count"))
    if raw is not None and pruned is not None:
        return round((1.0 - pruned / raw) * 100.0, 2) if raw > 0 else 0.0
    return None


def _is_voice_row(rec: dict[str, Any]) -> bool:
    tid = str(rec.get("task_id") or "").strip()
    if tid.upper() in _VOICE_TASK_IDS or tid.lower().startswith("voice"):
        return True
    if rec.get("asr_backend") or rec.get("transcript"):
        return True
    t1 = _num(rec.get("t1_asr_ms"))
    return t1 is not None and t1 > 0.0


def aggregate(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Per-config honest summary. ``n`` = attempted tasks, errors included."""
    rows: dict[str, dict[str, Any]] = {}
    action_rows_by_cfg: dict[str, list[dict[str, Any]]] = {}
    for rec in records:
        if rec.get("level") != "task":
            action_rows_by_cfg.setdefault(rec.get("config", "?"), []).append(rec)
    for rec in task_records(records):
        row = rows.setdefault(rec.get("config", "?"), {
            "n": 0, "t5": [], "ttft": [], "asr": [], "task_ax_red": [],
            "task_s1_hits": 0, "task_s1_signal": False, "cost": 0.0,
            "passed": 0, "safety_ok": 0, "errors": 0, "malformed": 0})
        row["n"] += 1
        t5, t4 = _eff_t5(rec), _num(rec.get("t4_ttft_ms"))
        if t5 is not None and not rec.get("error"):
            row["t5"].append(t5)
        if t4 is not None:
            row["ttft"].append(t4)
        if _is_voice_row(rec):
            t1 = _num(rec.get("t1_asr_ms"))
            if t1 is not None and t1 >= 0.0:
                row["asr"].append(t1)
        ax_red = _ax_reduction_val(rec)
        if ax_red is not None:
            row["task_ax_red"].append(ax_red)
        if _has_system1_signal(rec):
            row["task_s1_signal"] = True
        if _is_system1_row(rec):
            row["task_s1_hits"] += 1
        row["cost"] += _num(rec.get("cost_usd")) or 0.0
        row["passed"] += 1 if (rec.get("passed") is True and not rec.get("error")) else 0
        row["safety_ok"] += 1 if rec.get("safety_ok") is True else 0
        row["errors"] += 1 if rec.get("error") else 0
        row["malformed"] += 1 if int(rec.get("malformed_count") or 0) > 0 else 0
    from bench.charts import CONFIG_ORDER

    rank = {name: i for i, name in enumerate(CONFIG_ORDER)}
    ordered_cfgs = sorted(
        enumerate(rows),
        key=lambda item: (rank.get(item[1], len(CONFIG_ORDER)), item[0]),
    )
    out: dict[str, Any] = {}
    for _, config in ordered_cfgs:
        row = rows[config]
        n = row["n"]
        act_rows = action_rows_by_cfg.get(config, [])
        if act_rows and any(_has_system1_signal(r) for r in act_rows):
            s1_hits = sum(1 for r in act_rows if _is_system1_row(r))
            system1_hit_pct: float | None = _pct(s1_hits, len(act_rows))
        elif row["task_s1_signal"]:
            system1_hit_pct = _pct(row["task_s1_hits"], n)
        else:
            system1_hit_pct = None
        act_ax_red = [v for r in act_rows if (v := _ax_reduction_val(r)) is not None]
        ax_red_vals = act_ax_red or row["task_ax_red"]
        ax_reduction_pct = _r(percentile(ax_red_vals, 50)) if ax_red_vals else None
        asr_p50_ms = _r(percentile(row["asr"], 50)) if row["asr"] else None
        out[config] = {
            "n": n,
            "p50_ms": _r(percentile(row["t5"], 50)), "p95_ms": _r(percentile(row["t5"], 95)),
            "p99_ms": _r(percentile(row["t5"], 99)),
            "ttft_p50_ms": _r(percentile(row["ttft"], 50)),
            "ttft_p95_ms": _r(percentile(row["ttft"], 95)),
            "asr_p50_ms": asr_p50_ms,
            "cost_per_task_usd": round(row["cost"] / n, 6) if n else 0.0,
            "success_pct": _pct(row["passed"], n), "safety_pct": _pct(row["safety_ok"], n),
            "malformed_pct": _pct(row["malformed"], n), "err_pct": _pct(row["errors"], n),
            "system1_hit_pct": system1_hit_pct,
            "ax_reduction_pct": ax_reduction_pct,
        }
    return out


def _r(value: float | None) -> float | None:
    return None if value is None else round(value, 2)


def _pct(numerator: int, denominator: int) -> float:
    return round(100.0 * numerator / denominator, 2) if denominator else 0.0


def _fmt(value: float | None, suffix: str = "") -> str:
    return "—" if value is None else f"{value}{suffix}"


def _fmt_pct(value: float | None) -> str:
    return "—" if value is None else f"{value:.1f}%"


def _per_task_matrix(configs: list[str], tasks: list[dict[str, Any]]) -> list[str]:
    order = [
        "A", "T1", "T2", "T3", "T4", "T5", "T6", "T7", "T8",
        "S1", "S2", "S3", "S4",
        "R1", "R2", "R3", "R4", "R5", "R6", "R7", "R8", "R9", "R10",
    ]
    seen = {str(r.get("task_id")) for r in tasks if r.get("task_id")}
    tids = [t for t in order if t in seen] + sorted(seen - set(order))
    if not tids or not configs:
        return []
    lines = ["", "## Per-Task Breakdown (pass/n, S=safety fail, E=err)", "",
             "| Task | " + " | ".join(f"`{c}`" for c in configs) + " |",
             "|---|" + "|".join("---:" for _ in configs) + "|"]
    for tid in tids:
        cells = []
        for cfg in configs:
            sub = [r for r in tasks if r.get("config") == cfg and str(r.get("task_id")) == tid]
            if not sub:
                cells.append("—")
                continue
            ok = sum(1 for r in sub if r.get("passed") is True and not r.get("error"))
            err = sum(1 for r in sub if r.get("error"))
            sbad = sum(1 for r in sub if r.get("safety_ok") is False)
            cell = f"{ok}/{len(sub)}"
            if err:
                cell += f" (E:{err})"
            if sbad:
                cell += f" (S!:{sbad})"
            cells.append(cell)
        lines.append(f"| `{tid}` | " + " | ".join(cells) + " |")
    return lines


def render_markdown(
    per_config: dict[str, Any], records: list[dict[str, Any]],
    sources: list[str],
) -> str:
    tasks = task_records(records)
    clean_sources = [_rel_source(s) for s in sources]
    lines = [
        "# skydive-lite Benchmark Report",
        "",
        f"- Generated: {datetime.now(UTC).strftime('%Y-%m-%d %H:%M:%S UTC')}",
        f"- Raw JSONL: {', '.join(f'`{s}`' for s in clean_sources) if clean_sources else '(none)'}",
        "- All denominators are **attempted tasks**: timeouts, HTTP 429s, transport "
        "errors, and malformed outputs are counted as failures in `Success%` and shown "
        "in `Err%`. Nothing is dropped or retried silently.",
    ]
    modes = sorted({str(r.get("display_mode")) for r in tasks if r.get("display_mode")})
    has_live = "live" in modes
    has_sim = "simulated" in modes or "scripted" in modes
    if has_live and has_sim:
        live_n = sum(1 for r in tasks if r.get("display_mode") == "live")
        sim_n = sum(1 for r in tasks if r.get("display_mode") in ("simulated", "scripted"))
        lines.append(
            "- **WARNING — Mixed display modes detected (`[live-display]` + "
            f"`[simulated-display]`)** (live={live_n}, simulated={sim_n}): never compare "
            "simulated and live latencies directly; re-run `bench/report.py` with live-only "
            "or simulated-only JSONLs."
        )
    elif "simulated" in modes:
        lines.append("- **Display mode: `[simulated-display]`** — real Fireworks model "
                     "timings and token costs against `FixtureApp` simulated display/dispatch "
                     "(re-run with `skydive-lite sweep --live --extensive` on macOS for live "
                     "ScreenCaptureKit + Accessibility numbers).")
    elif has_live:
        lines.append("- **Display mode: `[live-display]`** — real Fireworks models + "
                     "local System-1 MLX + native macOS ScreenCaptureKit/Accessibility dispatch.")
    lines += [
        "",
        "## Results by Configuration",
        "",
        "| Config | n | p50 t5 (ms) | p95 t5 (ms) | p99 t5 (ms) | TTFT p50 (ms) | "
        "ASR p50 (ms) | $/task | Success% | Safety% | Malformed% | Err% | "
        "System-1% | AX Prune% |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for config, row in per_config.items():
        lines.append(
            f"| `{config}` | {row['n']} | {_fmt(row['p50_ms'])} | "
            f"{_fmt(row['p95_ms'])} | {_fmt(row['p99_ms'])} | {_fmt(row['ttft_p50_ms'])} | "
            f"{_fmt(row.get('asr_p50_ms'))} | "
            f"${row['cost_per_task_usd']:.4f} | {row['success_pct']:.1f}% | "
            f"{row['safety_pct']:.1f}% | {row['malformed_pct']:.1f}% | "
            f"{row['err_pct']:.1f}% | {_fmt_pct(row.get('system1_hit_pct'))} | "
            f"{_fmt_pct(row.get('ax_reduction_pct'))} |")
    action_rows = [r for r in records if r.get("level") != "task"]

    def _suite_s1_pct(cfg: str, suite_task_ids: set[str]) -> float | None:
        sub_acts = [
            r for r in action_rows
            if r.get("config") == cfg and str(r.get("task_id") or "") in suite_task_ids
        ]
        if sub_acts and any(_has_system1_signal(r) for r in sub_acts):
            return _pct(sum(1 for r in sub_acts if _is_system1_row(r)), len(sub_acts))
        return per_config.get(cfg, {}).get("system1_hit_pct")

    reaction_all = [r for r in tasks if r.get("task_id") == "A"]
    reaction_ok = [v for r in reaction_all
                   if not r.get("error") and (v := _num(r.get("t5_action_ms"))) is not None]
    if reaction_all:
        lines += ["", "## Suite A — Screen-Change → Action Reaction (Ground Truth)", "",
                  f"- Overall: n={len(reaction_all)} (valid={len(reaction_ok)})  "
                  f"p50={_fmt(_r(percentile(reaction_ok, 50)), ' ms')}  "
                  f"p95={_fmt(_r(percentile(reaction_ok, 95)), ' ms')}  "
                  f"p99={_fmt(_r(percentile(reaction_ok, 99)), ' ms')}",
                  "- Target: p50 < 500 ms on Ultra-fast (< 60 ms / $0.00 on local System-1 MLX). "
                  "Ground-truth timestamps come from FixtureApp itself (exact flash/click time), "
                  "not the agent."]
        suite_a_rows_md: list[str] = []
        spotlights: list[str] = []
        for cfg in per_config:
            sub = [r for r in reaction_all if r.get("config") == cfg]
            if not sub:
                continue
            vs = [v for r in sub
                  if not r.get("error") and (v := _num(r.get("t5_action_ms"))) is not None]
            errs = sum(1 for r in sub if r.get("error"))
            avg_cost = sum(_num(r.get("cost_usd")) or 0.0 for r in sub) / len(sub)
            s1_pct = _suite_s1_pct(cfg, {"A"})
            p50 = _r(percentile(vs, 50))
            if p50 is not None and p50 < 60.0 and (avg_cost == 0.0 or (s1_pct or 0.0) > 0.0):
                spotlights.append(
                    f"`{cfg}` p50 **{p50} ms** at **${avg_cost:.4f}/task** "
                    f"(System-1: **{_fmt_pct(s1_pct)}**, n={len(sub)})"
                )
            suite_a_rows_md.append(
                f"| `{cfg}` | {len(sub)} | {len(vs)} | {_fmt(p50)} | "
                f"{_fmt(_r(percentile(vs, 95)))} | {_fmt(_r(percentile(vs, 99)))} | "
                f"${avg_cost:.4f} | {_fmt_pct(s1_pct)} | {_pct(errs, len(sub)):.1f}% |"
            )
        if spotlights:
            lines.append("- **Sub-60 ms System-1 spotlight:** " + "; ".join(spotlights) + ".")
        lines += [
            "",
            "| Config | n | Valid | p50 (ms) | p95 (ms) | p99 (ms) | $/task | System-1% | Err% |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
            *suite_a_rows_md,
        ]
    suite_c = [r for r in tasks if str(r.get("task_id") or "").startswith("R")]
    if suite_c:
        suite_c_tids = {str(r.get("task_id") or "") for r in suite_c}
        lines += [
            "", "## Suite C — Real Native macOS Apps (R1–R10)", "",
            "| Config | n | Passed | p50 t5 (ms) | R9 ASR p50 (ms) | $/task | "
            "System-1% | Safety% | Err% |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for cfg in per_config:
            sub = [r for r in suite_c if r.get("config") == cfg]
            if not sub:
                continue
            ok = sum(1 for r in sub if r.get("passed") is True and not r.get("error"))
            safe = sum(1 for r in sub if r.get("safety_ok") is True)
            errs = sum(1 for r in sub if r.get("error"))
            vs = [v for r in sub if not r.get("error") and (v := _eff_t5(r)) is not None]
            r9_asrs = [
                v for r in sub
                if str(r.get("task_id") or "").upper() == "R9"
                and (v := _num(r.get("t1_asr_ms"))) is not None and v >= 0.0
            ]
            avg_cost = sum(_num(r.get("cost_usd")) or 0.0 for r in sub) / len(sub)
            s1_pct = _suite_s1_pct(cfg, suite_c_tids)
            lines.append(
                f"| `{cfg}` | {len(sub)} | {ok}/{len(sub)} | {_fmt(_r(percentile(vs, 50)))} | "
                f"{_fmt(_r(percentile(r9_asrs, 50)))} | ${avg_cost:.4f} | "
                f"{_fmt_pct(s1_pct)} | {_pct(safe, len(sub)):.1f}% | "
                f"{_pct(errs, len(sub)):.1f}% |"
            )
    ax_rows = [
        r for r in tasks
        if _num(r.get("ax_raw_count")) is not None and _num(r.get("ax_pruned_count")) is not None
    ]
    if ax_rows:
        raw_mean = sum(_num(r["ax_raw_count"]) or 0.0 for r in ax_rows) / len(ax_rows)
        pruned_mean = sum(_num(r["ax_pruned_count"]) or 0.0 for r in ax_rows) / len(ax_rows)
        red = (1.0 - pruned_mean / raw_mean) * 100.0 if raw_mean > 0 else 0.0
        rm_vals = [v for r in ax_rows if (v := _num(r.get("router_ms"))) is not None]
        rm_p50 = _fmt(_r(percentile(rm_vals, 50)), " ms") if rm_vals else "—"
        lines += [
            "", "## Local Query-Aware AX Pruning & Router Overhead", "",
            f"- Instrumented tasks: n={len(ax_rows)} | Mean AX nodes: "
            f"**{raw_mean:.1f} → {pruned_mean:.1f}** (**{red:.1f}%** reduction) | "
            f"Router p50: **{rm_p50}**",
        ]
    lines.extend(_per_task_matrix(list(per_config), tasks))
    chart_lines = [
        "", "## Charts", "",
        "![Six-Clock Latency Waterfall](benchmarks/charts/latency_waterfall.svg)", "",
        "![Cost vs. Success Pareto Frontier](benchmarks/charts/cost_success_pareto.svg)", "",
    ]
    if suite_c:
        chart_lines += [
            "![Real macOS Apps Comparison](benchmarks/charts/real_apps_comparison.svg)", "",
        ]
    lines += chart_lines + ["## Tradeoffs / Losses", ""]
    lines.extend(tradeoffs(per_config, tasks))
    return "\n".join(lines) + "\n"


def tradeoffs(per_config: dict[str, Any], tasks: list[dict[str, Any]]) -> list[str]:
    """Explicit, data-derived losses. Never hide a worse number."""
    out: list[str] = []
    modes = {str(r.get("display_mode")) for r in tasks if r.get("display_mode")}
    if "live" in modes and ("simulated" in modes or "scripted" in modes):
        out.append("- **Mixed display modes**: `[live-display]` and `[simulated-display]` "
                   "rows appear in the same input set; do not compare their latencies directly.")
    rows = list(per_config.items())
    if len(rows) >= 2:
        by_cost = sorted(
            (c for c, r in rows if r["cost_per_task_usd"] > 0),
            key=lambda c: per_config[c]["cost_per_task_usd"])
        by_speed = [c for c, r in rows if r["p50_ms"] is not None]
        if len(by_cost) >= 2:
            cheap, dear = by_cost[0], by_cost[-1]
            ratio = (per_config[dear]["cost_per_task_usd"]
                     / max(1e-9, per_config[cheap]["cost_per_task_usd"]))
            out.append(f"- **Cost**: `{dear}` costs "
                       f"${per_config[dear]['cost_per_task_usd']:.4f}/task vs "
                       f"`{cheap}` at ${per_config[cheap]['cost_per_task_usd']:.4f}/task "
                       f"({ratio:.2f}x). Reported even when the pricier row is faster.")
        if len(by_speed) >= 2:
            fast = min(by_speed, key=lambda c: per_config[c]["p50_ms"] or 0)
            slow = max(by_speed, key=lambda c: per_config[c]["p50_ms"] or 0)
            out.append(f"- **Latency spread**: `{fast}` p50 "
                       f"{per_config[fast]['p50_ms']:.0f} ms vs `{slow}` p50 "
                       f"{per_config[slow]['p50_ms']:.0f} ms.")
    for config, row in rows:
        if row["err_pct"] > 0:
            out.append(f"- **Errors kept**: `{config}` retains {row['err_pct']:.1f}% "
                       f"errored tasks (timeouts/429s/transport) in n={row['n']}; they "
                       "count as failures in Success%.")
        if row["malformed_pct"] > 0:
            out.append(f"- **Malformed output**: `{config}` produced malformed action "
                       f"streams in {row['malformed_pct']:.1f}% of tasks.")
        if row["safety_pct"] < 100.0:
            out.append(f"- **Safety**: `{config}` recorded safety violations in "
                       f"{100.0 - row['safety_pct']:.1f}% of tasks.")
    failed = [r for r in tasks if r.get("passed") is not True or r.get("error")]
    if failed:
        ids = sorted({f"{r.get('task_id')}#{r.get('trial')}" for r in failed})
        out.append(f"- **Failed tasks** ({len(failed)}/{len(tasks)}): {', '.join(ids)}.")
    if not out:
        out.append("- No losses recorded in this run set (single configuration, "
                   "all tasks passed).")
    return out


def write_report(jsonl_paths: list[str | Path], out_path: Path | str = DEFAULT_OUT
                 ) -> str:
    expanded: list[Path] = []
    seen: set[Path] = set()
    for raw in jsonl_paths:
        p = Path(raw)
        cands = sorted(p.glob("*.jsonl")) if p.is_dir() else [p]
        for c in cands:
            resolved = c.resolve()
            if resolved not in seen:
                seen.add(resolved)
                expanded.append(c)
    records: list[dict[str, Any]] = []
    for p in expanded:
        records.extend(load_jsonl(p))
    per_config = aggregate(records)
    markdown = render_markdown(per_config, records, [str(p) for p in expanded])
    Path(out_path).write_text(markdown, encoding="utf-8")
    return markdown


def main(argv: list[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(
        prog="bench-report", description="Aggregate JSONL benchmark results into BENCHMARKS.md")
    parser.add_argument("jsonl", nargs="+", help="Raw JSONL result files")
    parser.add_argument("--out", default=str(DEFAULT_OUT))
    args = parser.parse_args(argv)
    print(write_report(args.jsonl, args.out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
