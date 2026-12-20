"""Zero-dependency SVG benchmark chart generator for skydive-lite six-clock JSONL."""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from html import escape
from pathlib import Path
from typing import Any

CONFIG_ORDER = (
    "live-system1-mlx", "live-system1-lexical",
    "live-ultrafast", "live-standard", "live-vlm2stage", "live-adaptive",
    "real-apps-adaptive-mlx", "real-apps-system1-mlx", "real-apps-system1-lexical",
    "real-apps-adaptive", "real-apps-ultrafast", "real-apps-ultrafast-fan3",
    "real-apps-standard", "real-apps-vlm2stage", "real-apps-kimi",
    "deepseek-standard-fan1", "deepseek-ultrafast-fan1", "deepseek-ultrafast-fan3",
    "deepseek-ultrafast-vlm2stage", "deepseek-ultrafast-unguided",
    "nexus-auto-fireworks", "kimi-ultrafast-fan1",
)
CONFIG_ACCENTS: dict[str, str] = {
    "live-system1-mlx": "#10b981",
    "live-system1-lexical": "#06b6d4",
    "live-ultrafast": "#2563eb",
    "live-standard": "#64748b",
    "live-vlm2stage": "#d97706",
    "live-adaptive": "#7c3aed",
    "real-apps-adaptive-mlx": "#059669",
    "real-apps-system1-mlx": "#10b981",
    "real-apps-system1-lexical": "#06b6d4",
    "real-apps-adaptive": "#7c3aed",
    "real-apps-ultrafast": "#2563eb",
    "real-apps-standard": "#64748b",
    "real-apps-vlm2stage": "#d97706",
}
REAL_APP_LABELS = {
    "R1": "R1 Calculator", "R2": "R2 TextEdit", "R3": "R3 Notes", "R4": "R4 Safari CRM",
    "R5": "R5 Finder", "R6": "R6 Safari Vault", "R7": "R7 3-App Flow",
    "R8": "R8 Terminal Guard", "R9": "R9 Voice→Calc", "R10": "R10 Settings AX",
}
STAGES = (
    ("t1_asr_ms", "ASR (t1)", "#6366f1"), ("t2_obs_ms", "Obs (t2)", "#0ea5e9"),
    ("t3_net_ms", "Net (t3)", "#14b8a6"), ("t4_ttft_ms", "TTFT (t4)", "#f59e0b"),
    ("t5_action_ms", "Action (t5)", "#ef4444"), ("t6_feedback_ms", "Feedback (t6)", "#94a3b8"),
)
PALETTE = ("#2563eb", "#059669", "#d97706", "#dc2626", "#7c3aed", "#0891b2", "#475569")
_VOICE_TASK_IDS = frozenset({"T8", "R9"})
_SYSTEM1_MODEL_MARKERS = ("lexical-ax", "mlx-community/", "qwen2.5:0.5b", "qwen2.5-0.5b", "system1")


def _config_color(config: str, index: int) -> str:
    return CONFIG_ACCENTS.get(config, PALETTE[index % len(PALETTE)])


def _is_system1_row(rec: dict[str, Any]) -> bool:
    if rec.get("system1_used") is True or rec.get("system1_backend"):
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


def _is_voice_row(rec: dict[str, Any]) -> bool:
    tid = str(rec.get("task_id") or "").strip()
    if tid.upper() in _VOICE_TASK_IDS or tid.lower().startswith("voice"):
        return True
    if rec.get("asr_backend") or rec.get("transcript"):
        return True
    t1 = _num(rec.get("t1_asr_ms"))
    return t1 is not None and t1 > 0.0


@dataclass(frozen=True)
class ConfigSummary:
    config: str
    total_trials: int
    valid_trials: int
    passed_count: int
    safety_ok_count: int
    err_count: int
    rate_limit_count: int
    timeout_count: int
    malformed_trials: int
    malformed_total: int
    success_pct: float
    safety_pct: float
    malformed_pct: float
    err_pct: float
    cost_per_task_usd: float
    p50_ms: float | None
    p95_ms: float | None
    p99_ms: float | None
    stage_medians_ms: dict[str, float]
    system1_hit_pct: float | None = None
    asr_p50_ms: float | None = None
    display_modes: tuple[str, ...] = ()


def percentile(values: Sequence[float], q: float) -> float | None:
    """Compute R-7 linearly interpolated percentile q in [0, 100]."""
    if not values:
        return None
    xs = sorted(float(v) for v in values)
    pos = max(0.0, min(1.0, q / 100.0)) * (len(xs) - 1)
    lo, hi = math.floor(pos), math.ceil(pos)
    return xs[lo] + (xs[hi] - xs[lo]) * (pos - lo)


def _num(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        out = float(val)
        return out if math.isfinite(out) else None
    except (TypeError, ValueError):
        return None


def load_records(paths: Path | str | Sequence[Path | str]) -> list[dict[str, Any]]:
    """Load six-clock JSONL records from file(s) or directories (deduplicating paths)."""
    raw = [paths] if isinstance(paths, (str, Path)) else list(paths)
    files: list[Path] = []
    seen: set[Path] = set()
    for p in map(Path, raw):
        cands = sorted(p.glob("*.jsonl")) if p.is_dir() else ([p] if p.is_file() else [])
        for c in cands:
            resolved = c.resolve()
            if resolved not in seen:
                seen.add(resolved)
                files.append(c)
    records: list[dict[str, Any]] = []
    for path in files:
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                try:
                    obj = json.loads(line)
                    if isinstance(obj, dict):
                        records.append(obj)
                except json.JSONDecodeError:
                    continue
    return records


def _select_task_rows(records: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Use level=='task' rows when present (backfilling obs/net & System-1 action stats)."""
    tasks = [r for r in records if r.get("level") == "task"]
    if not tasks:
        return list(records)
    act_clocks: dict[tuple[Any, ...], dict[str, float]] = {}
    act_s1: dict[tuple[Any, ...], list[int]] = {}  # [hits, total, has_signal(0/1)]
    act_ax_red: dict[tuple[Any, ...], list[float]] = {}
    for r in records:
        if r.get("level") == "task":
            continue
        key = (r.get("run_id"), r.get("config"), r.get("task_id"), r.get("trial"))
        slot = act_clocks.setdefault(key, {})
        for fld in ("t2_obs_ms", "t3_net_ms"):
            if fld not in slot and (v := _num(r.get(fld))) is not None and v >= 0:
                slot[fld] = v
        s1_slot = act_s1.setdefault(key, [0, 0, 0])
        s1_slot[1] += 1
        if _is_system1_row(r):
            s1_slot[0] += 1
            s1_slot[2] = 1
        elif _has_system1_signal(r):
            s1_slot[2] = 1
        if (ar := _num(r.get("ax_reduction_pct"))) is not None:
            act_ax_red.setdefault(key, []).append(ar)
    enriched: list[dict[str, Any]] = []
    for t in tasks:
        key = (t.get("run_id"), t.get("config"), t.get("task_id"), t.get("trial"))
        fill = act_clocks.get(key)
        s1_info = act_s1.get(key)
        ax_reds = act_ax_red.get(key)
        needs_merge = (
            bool(fill and (t.get("t2_obs_ms") is None or t.get("t3_net_ms") is None))
            or bool(s1_info and s1_info[2])
            or bool(ax_reds and t.get("ax_reduction_pct") is None)
        )
        if not needs_merge:
            enriched.append(t)
        else:
            merged = dict(t)
            if fill:
                for fld, val in fill.items():
                    if merged.get(fld) is None:
                        merged[fld] = val
            if s1_info and s1_info[2]:
                merged["_s1_action_hits"] = s1_info[0]
                merged["_s1_action_total"] = s1_info[1]
            if ax_reds and merged.get("ax_reduction_pct") is None:
                merged["ax_reduction_pct"] = percentile(ax_reds, 50)
            enriched.append(merged)
    return enriched


def summarize_configs(records: Sequence[dict[str, Any]]) -> list[ConfigSummary]:
    """Aggregate six-clock records per config with honest denominators (never drop errors)."""
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in _select_task_rows(records):
        grouped[str(rec.get("config") or "unknown")].append(rec)
    rank = {name: i for i, name in enumerate(CONFIG_ORDER)}
    out: list[ConfigSummary] = []
    for cfg in sorted(grouped, key=lambda c: (rank.get(c, len(CONFIG_ORDER)), c)):
        rows = grouped[cfg]
        total = len(rows)
        errs = [str(r.get("error", "")).lower() for r in rows if r.get("error")]
        rl = sum("429" in e or "rate" in e for e in errs)
        to = sum("timeout" in e or "timed out" in e for e in errs)
        passed = sum(bool(r.get("passed")) and not r.get("error") for r in rows)
        safe = sum(bool(r.get("safety_ok")) and not r.get("error") for r in rows)
        mals = [max(0, int(_num(r.get("malformed_count")) or 0)) for r in rows]
        mal_n = sum(c > 0 for c in mals)
        cost = sum(max(0.0, _num(r.get("cost_usd")) or 0.0) for r in rows)
        lats: list[float] = []
        asrs: list[float] = []
        samples: dict[str, list[float]] = {k: [] for k, _, _ in STAGES}
        s1_act_hits, s1_act_tot = 0, 0
        s1_task_hits, s1_task_sig = 0, False
        modes = tuple(sorted({str(r.get("display_mode")) for r in rows if r.get("display_mode")}))
        for r in rows:
            if r.get("_s1_action_total"):
                s1_act_hits += int(r.get("_s1_action_hits") or 0)
                s1_act_tot += int(r.get("_s1_action_total") or 0)
            if _has_system1_signal(r):
                s1_task_sig = True
            if _is_system1_row(r):
                s1_task_hits += 1
            if _is_voice_row(r):
                t1 = _num(r.get("t1_asr_ms"))
                if t1 is not None and t1 >= 0.0:
                    asrs.append(t1)
            t5 = None if r.get("error") else _num(r.get("t5_action_ms"))
            if t5 is not None and t5 >= 0:
                t4 = _num(r.get("t4_ttft_ms"))
                eff_t5 = (
                    (t4 + t5)
                    if (r.get("task_id") != "A" and t4 is not None and t4 > t5)
                    else t5
                )
                lats.append(eff_t5)
                prev = 0.0
                for key, _, _ in STAGES:
                    v = eff_t5 if key == "t5_action_ms" else _num(r.get(key))
                    samples[key].append(0.0 if (v is None or v <= prev) else (v - prev))
                    prev = max(prev, v) if v is not None else prev
        meds = {k: float(percentile(vs, 50) or 0.0) for k, vs in samples.items()}
        if s1_act_tot > 0:
            s1_pct: float | None = 100.0 * s1_act_hits / s1_act_tot
        elif s1_task_sig:
            s1_pct = 100.0 * s1_task_hits / total
        else:
            s1_pct = None
        out.append(ConfigSummary(
            cfg, total, len(lats), passed, safe, len(errs), rl, to, mal_n, sum(mals),
            100.0 * passed / total, 100.0 * safe / total, 100.0 * mal_n / total,
            100.0 * len(errs) / total, cost / total, percentile(lats, 50),
            percentile(lats, 95), percentile(lats, 99), meds,
            system1_hit_pct=s1_pct, asr_p50_ms=percentile(asrs, 50), display_modes=modes,
        ))
    return out


def compute_pareto_frontier(summaries: Sequence[ConfigSummary]) -> list[ConfigSummary]:
    """Return non-dominated configs (minimize $/task, maximize Success%), sorted by cost."""
    front = [
        a for a in summaries if not any(
            (b.cost_per_task_usd <= a.cost_per_task_usd and b.success_pct >= a.success_pct)
            and (b.cost_per_task_usd < a.cost_per_task_usd or b.success_pct > a.success_pct)
            for b in summaries if b is not a
        )
    ]
    return sorted(front, key=lambda s: (s.cost_per_task_usd, -s.success_pct, s.config))


def _nice_max(val: float, floor: float) -> float:
    hi = max(val, floor)
    mag = 10 ** math.floor(math.log10(hi))
    return next((m * mag for m in (1, 1.2, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 10) if m * mag >= hi), hi)


def _el(tag: str, text: str | None = None, **attrs: Any) -> str:
    pairs = " ".join(
        f'{k.rstrip("_").replace("_", "-")}="{escape(str(v), quote=True)}"'
        for k, v in attrs.items()
    )
    return f"<{tag} {pairs}>{escape(text)}</{tag}>" if text is not None else f"<{tag} {pairs}/>"


def _svg(w: int, h: int, title: str, sub: str, body: list[str]) -> str:
    css = (
        "text{font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,Helvetica,Arial,sans-serif}"  # noqa: E501
        ".t{font-size:18px;font-weight:700;fill:#0f172a;letter-spacing:-0.2px}"
        ".sub{font-size:12px;fill:#334155}"
        ".lbl{font-size:12.5px;font-weight:600;fill:#0f172a}"
        ".sm{font-size:12px;fill:#334155}"
        ".err{font-size:12px;font-weight:600;fill:#dc2626}"
    )
    hdr = (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" '
        f'role="img" aria-label="{escape(title, quote=True)}"><style>{css}</style>'
        + _el("rect", x=0.5, y=0.5, width=w - 1, height=h - 1, rx=12, fill="#ffffff",
              stroke="#cbd5e1", stroke_width=1.2)
        + _el("text", title, x=24, y=32, class_="t")
        + _el("text", sub, x=24, y=52, class_="sub")
        + _el("line", x1=24, y1=62, x2=w - 24, y2=62, stroke="#e2e8f0", stroke_width=1)
    )
    return hdr + "".join(body) + "</svg>\n"


def _fmt_outlier(ms: float) -> str:
    return f"→ {ms / 1000.0:.1f}s" if ms >= 1000.0 else f"→ {ms:.0f}ms"


def _mode_banner(summaries: Sequence[ConfigSummary]) -> str:
    modes = {m for s in summaries for m in s.display_modes}
    has_live = "live" in modes
    has_sim = "simulated" in modes or "scripted" in modes
    if has_live and has_sim:
        return "MIXED [live-display] + [simulated-display] | "
    if has_live:
        return "[live-display] | "
    if has_sim:
        return "[simulated-display] | "
    return ""


def _stage_breakdown_label(
    stage_medians_ms: dict[str, float], *, asr_p50_ms: float | None = None
) -> str:
    parts: list[str] = []
    asr = stage_medians_ms.get("t1_asr_ms", 0.0)
    obs = stage_medians_ms.get("t2_obs_ms", 0.0)
    net = stage_medians_ms.get("t3_net_ms", 0.0)
    ttft = stage_medians_ms.get("t4_ttft_ms", 0.0)
    act = stage_medians_ms.get("t5_action_ms", 0.0)
    if asr > 0:
        parts.append(f"asr={asr:.0f}ms")
    parts.append(f"obs={obs:.0f}ms")
    if net > 0:
        parts.append(f"net={net:.0f}ms")
    parts.append(f"ttft={ttft:.0f}ms")
    parts.append(f"act={act:.0f}ms")
    if asr <= 0 and asr_p50_ms is not None and asr_p50_ms > 0:
        parts.append(f"ASR p50={asr_p50_ms:.0f}ms")
    return " · ".join(parts)


def render_latency_waterfall_svg(summaries: Sequence[ConfigSummary]) -> str:
    """Render six-clock Latency Waterfall SVG with 500ms target and stage breakdowns."""
    w, pl, pr, top, rh = 1180, 248, 380, 82, 66
    pw, h = w - pl - pr, max(240, top + max(1, len(summaries)) * rh + 82)
    has_sys1 = any("system1" in s.config or "mlx" in s.config for s in summaries)
    title = (
        "Skydive-Lite — Six-Clock Latency Waterfall (System-1 vs Ultra-Fast)"
        if has_sys1
        else "Skydive-Lite — Six-Clock Latency Waterfall (Standard vs Ultra-Fast)"
    )
    sub = (
        f"{_mode_banner(summaries)}"
        "Median stages (t1–t6) + t5_action p50/p95/p99 | Honest counts incl. 429s/timeouts"
    )
    if not summaries:
        return _svg(w, h, title, sub, [_el("text", "No records found", x=w / 2, y=145, text_anchor="middle", class_="lbl")])  # noqa: E501
    p95_hi = max(
        (max(s.p95_ms or 0.0, sum(s.stage_medians_ms.values())) for s in summaries), default=0.0
    )
    p99_hi = max((s.p99_ms or 0.0 for s in summaries), default=0.0)
    hi = p95_hi * 1.35 if (p95_hi > 0 and p99_hi > p95_hi * 4.0) else max(p95_hi, p99_hi) * 1.12
    x_max, pb, body = _nice_max(hi, 600.0), top + len(summaries) * rh, []

    def sx(ms: float) -> float:
        return round(pl + (min(ms, x_max) / x_max) * pw, 1)

    for i in range(6):
        val, x = x_max * i / 5, sx(x_max * i / 5)
        body.extend([_el("line", x1=x, y1=top, x2=x, y2=pb, stroke="#e2e8f0"), _el("text", f"{val:.0f}ms", x=x, y=pb + 18, text_anchor="middle", class_="sm")])  # noqa: E501
    tx = sx(500.0)
    body.extend([
        _el("line", x1=tx, y1=top - 6, x2=tx, y2=pb + 4, stroke="#059669", stroke_width=1.8, stroke_dasharray="5,4"),  # noqa: E501
        _el("text", "500ms Target", x=tx + 5, y=top - 9, class_="sm", fill="#059669", font_weight=700),  # noqa: E501
    ])
    for i, s in enumerate(summaries):
        y, cy = top + i * rh, top + i * rh + 25
        accent = _config_color(s.config, i)
        if "mlx" in s.config:
            row_fill: str | None = "#ecfdf5"
        elif "lexical" in s.config:
            row_fill = "#ecfeff"
        elif i % 2:
            row_fill = "#f8fafc"
        else:
            row_fill = None
        if row_fill is not None:
            body.append(_el("rect", x=14, y=y, width=w - 28, height=rh, fill=row_fill, rx=4))
        body.append(_el("rect", x=14, y=y + 8, width=4, height=rh - 16, rx=2, fill=accent))
        et = f"n={s.total_trials} err={s.err_count} (429:{s.rate_limit_count},to:{s.timeout_count})"
        body.extend([
            _el("text", s.config, x=pl - 12, y=cy + 3, text_anchor="end", class_="lbl"),
            _el("text", et, x=pl - 12, y=cy + 20, text_anchor="end", class_="err" if s.err_count else "sm"),  # noqa: E501
        ])
        if s.p50_ms is None:
            msg = f"NO VALID LATENCY — ALL {s.total_trials} TRIALS ERRORED"
            body.extend([_el("rect", x=pl, y=y + 12, width=pw, height=24, rx=4, fill="#fef2f2", stroke="#fca5a5"), _el("text", msg, x=pl + 10, y=cy + 3, class_="err")])  # noqa: E501
            stats = f"err={s.err_pct:.0f}% | succ=0.0%"
        else:
            cur = 0.0
            for key, _, color in STAGES:
                seg = s.stage_medians_ms.get(key, 0.0)
                if seg > 0:
                    op = 0.55 if key == "t6_feedback_ms" else 0.94
                    bw = round(max(1.5, sx(cur + seg) - sx(cur)), 1)
                    body.append(_el("rect", x=sx(cur), y=y + 13, width=bw, height=22, rx=1.5, fill=color, fill_opacity=op))  # noqa: E501
                    cur += seg
            x50, x95 = sx(s.p50_ms), sx(s.p95_ms or s.p50_ms)
            clipped = s.p99_ms is not None and s.p99_ms > x_max
            x99 = sx(s.p99_ms or s.p50_ms)
            dia = f"{x50},{cy - 5} {x50 + 5},{cy} {x50},{cy + 5} {x50 - 5},{cy}"
            body.append(_el("line", x1=x50, y1=cy, x2=x95 if clipped else x99, y2=cy, stroke="#0f172a", stroke_width=1.6))  # noqa: E501
            if clipped and s.p99_ms is not None:
                body.extend([
                    _el("line", x1=x95, y1=cy, x2=x99 - 2, y2=cy, stroke="#dc2626", stroke_width=1.8, stroke_dasharray="4,3"),  # noqa: E501
                    _el("text", _fmt_outlier(s.p99_ms), x=x99 - 4, y=cy - 8, text_anchor="end", class_="err"),  # noqa: E501
                ])
            else:
                body.append(_el("line", x1=x99, y1=cy - 5, x2=x99, y2=cy + 5, stroke="#0f172a", stroke_width=2))  # noqa: E501
            breakdown = _stage_breakdown_label(s.stage_medians_ms, asr_p50_ms=s.asr_p50_ms)
            body.extend([
                _el("polygon", points=dia, fill="#0f172a"),
                _el("circle", cx=x95, cy=cy, r=3.8, fill="#fff", stroke="#0f172a", stroke_width=1.6),  # noqa: E501
                _el("text", breakdown, x=pl + 2, y=y + 53, class_="sm"),
            ])
            stats = f"p50={s.p50_ms:.0f} | p95={s.p95_ms:.0f} | p99={s.p99_ms:.0f}ms"
        meta = f"succ={s.success_pct:.1f}% | safe={s.safety_pct:.1f}% | mal={s.malformed_pct:.1f}%"
        if s.system1_hit_pct is not None:
            meta += f" | sys1={s.system1_hit_pct:.0f}%"
        body.extend([_el("text", stats, x=w - pr + 14, y=cy + 3, class_="lbl"), _el("text", meta, x=w - pr + 14, y=cy + 20, class_="sm")])  # noqa: E501
    ly = pb + 46
    for i, (_, label, color) in enumerate(STAGES):
        lx = 24 + i * 108
        body.extend([_el("rect", x=lx, y=ly - 10, width=12, height=12, rx=2, fill=color), _el("text", label, x=lx + 16, y=ly, class_="sm")])  # noqa: E501
    body.append(_el("text", "◆ p50   ○ p95   | p99 (t5_action_ms)", x=w - 24, y=ly, text_anchor="end", class_="sm"))  # noqa: E501
    return _svg(w, h, title, sub, body)


def render_pareto_svg(summaries: Sequence[ConfigSummary]) -> str:
    """Render Cost ($/task) vs Honest Success% Pareto Frontier SVG."""
    w, h, pl, pr, pt, pb = 1040, 560, 82, 44, 88, 88
    pw, ph = w - pl - pr, h - pt - pb
    title = "Skydive-Lite — Cost vs. Success Pareto Frontier"
    sub = (
        f"{_mode_banner(summaries)}"
        "Mean $/task (X) vs Honest Success% (Y) | All trials incl. 429s/timeouts in denominator"
    )
    if not summaries:
        return _svg(w, h, title, sub, [_el("text", "No records found", x=w / 2, y=h / 2, text_anchor="middle", class_="lbl")])  # noqa: E501
    max_c = _nice_max(max(s.cost_per_task_usd for s in summaries) * 1.18, 0.005)
    pad_l, pad_r, pad_t, pad_b = 18.0, 14.0, 16.0, 14.0
    sx = lambda c: round(pl + pad_l + (c / max_c) * (pw - pad_l - pad_r), 1)  # noqa: E731
    sy = lambda p: round(pt + pad_t + (1.0 - max(0.0, min(100.0, p)) / 100.0) * (ph - pad_t - pad_b), 1)  # noqa: E731, E501
    body = [
        _el("rect", x=pl, y=pt, width=pw, height=ph, fill="#f8fafc", stroke="#cbd5e1"),
        _el("text", "↖ Better (Cheaper & Higher)", x=pl, y=pt - 8, class_="sm", fill="#059669", font_weight=600),  # noqa: E501
    ]
    for pct in (0, 25, 50, 75, 100):
        y = sy(pct)
        body.extend([_el("line", x1=pl, y1=y, x2=pl + pw, y2=y, stroke="#e2e8f0"), _el("text", f"{pct}%", x=pl - 10, y=y + 4, text_anchor="end", class_="sm")])  # noqa: E501
    for i in range(6):
        c, x = max_c * i / 5, sx(max_c * i / 5)
        body.extend([_el("line", x1=x, y1=pt, x2=x, y2=pt + ph, stroke="#e2e8f0"), _el("text", f"${c:.4f}", x=x, y=pt + ph + 20, text_anchor="middle", class_="sm")])  # noqa: E501
    body.extend([
        _el("text", "Mean Cost per Task ($/task)", x=pl + pw / 2, y=h - 42, text_anchor="middle", class_="lbl"),  # noqa: E501
        _el("text", "Honest Success Rate (%)", x=22, y=pt + ph / 2, text_anchor="middle", class_="lbl", transform=f"rotate(-90 22 {pt + ph / 2:.1f})"),  # noqa: E501
    ])
    front = compute_pareto_frontier(summaries)
    fnames = {s.config for s in front}
    if len(front) >= 2:
        pts = " ".join(f"{sx(s.cost_per_task_usd)},{sy(s.success_pct)}" for s in front)
        body.append(_el("polyline", points=pts, fill="none", stroke="#2563eb", stroke_width=2.2, stroke_dasharray="6,4"))  # noqa: E501
    # Track placed label bounding boxes (x_lo, x_hi, y_mid) AND avoid all data dots
    # so $0.00 System-1 & Suite C configs never overlap dots or each other.
    placed: list[tuple[float, float, float]] = []
    all_dots = [(sx(d.cost_per_task_usd), sy(d.success_pct)) for d in summaries]
    min_ly, max_ly = pt + 18.0, pt + ph - 22.0
    for i, s in enumerate(summaries):
        x, y, col = sx(s.cost_per_task_usd), sy(s.success_pct), _config_color(s.config, i)
        if s.config in fnames:
            body.append(_el("circle", cx=x, cy=y, r=11, fill="#2563eb", fill_opacity=0.14, stroke="#2563eb", stroke_width=1.5))  # noqa: E501
        body.append(_el("circle", cx=x, cy=y, r=6.5, fill=col, stroke="#ffffff", stroke_width=1.8))
        det = f"Succ {s.success_pct:.1f}% | ${s.cost_per_task_usd:.4f} | Safe {s.safety_pct:.1f}% | Mal {s.malformed_pct:.1f}% | Err {s.err_pct:.1f}%"  # noqa: E501
        if s.system1_hit_pct is not None:
            det += f" | Sys1 {s.system1_hit_pct:.0f}%"
        if s.asr_p50_ms is not None:
            det += f" | ASR {s.asr_p50_ms:.0f}ms"
        est_w = max(len(s.config), len(det)) * 6.5
        if x + 14.0 + est_w > w - 18.0 and x - 14.0 - est_w >= pl + 4.0:
            anc = "end"
        elif x > pl + pw * 0.58:
            anc = "end"
        else:
            anc = "start"
        dx = -14.0 if anc == "end" else 14.0
        lx = x + dx
        if anc == "start" and lx + est_w > w - 18.0:
            lx = max(pl + 8.0, w - 18.0 - est_w)
        elif anc == "end" and lx - est_w < pl + 4.0:
            lx = min(w - 18.0, pl + 4.0 + est_w)
        x_lo, x_hi = (lx - est_w, lx) if anc == "end" else (lx, lx + est_w)
        base_ly = max(min_ly, min(max_ly, y + (-10.0 if y > pt + 56 else 18.0)))
        offsets = (
            0.0, 38.0, -38.0, 76.0, -76.0, 114.0, -114.0,
            152.0, -152.0, 190.0, -190.0, 228.0, -228.0, 266.0, -266.0,
        )
        best_ly, best_gap = base_ly, -1.0
        for off in offsets:
            cand = max(min_ly, min(max_ly, base_ly + off))
            hits_dot = any(
                (x_lo - 10.0 <= px <= x_hi + 10.0) and (cand - 14.0 <= py <= cand + 24.0)
                for px, py in all_dots
            )
            overlaps = [
                abs(cand - py) for px0, px1, py in placed
                if not (x_hi < px0 - 8.0 or x_lo > px1 + 8.0)
            ]
            gap = (0.0 if hits_dot else (min(overlaps) if overlaps else 999.0))
            if not hits_dot and gap >= 36.0:
                best_ly = cand
                break
            if gap > best_gap:
                best_gap, best_ly = gap, cand
        ly = round(best_ly, 1)
        placed.append((x_lo, x_hi, ly))
        if abs(ly - y) > 20.0:
            body.append(_el(
                "line", x1=x, y1=y, x2=lx - (4.0 if anc == "start" else -4.0), y2=ly + 4.0,
                stroke="#94a3b8", stroke_width=0.9, stroke_dasharray="2,2",
            ))
        body.extend([_el("text", s.config, x=lx, y=ly, text_anchor=anc, class_="lbl"), _el("text", det, x=lx, y=ly + 15, text_anchor=anc, class_="sm")])  # noqa: E501
    body.append(_el("text", "Blue halo & dashed curve = Pareto frontier. Safety%/Mal%/Err% use full denominator.", x=24, y=h - 14, class_="sm"))  # noqa: E501
    return _svg(w, h, title, sub, body)


def render_real_apps_svg(records: Sequence[dict[str, Any]]) -> str:
    """Render grouped per-app latency bars & pass/safety badges across Suite C (R1-R10)."""
    tasks = [
        r for r in _select_task_rows(records) if str(r.get("task_id") or "").startswith("R")
    ]
    modes = {str(r.get("display_mode")) for r in tasks if r.get("display_mode")}
    mode_prefix = (
        "MIXED [live-display] + [simulated-display] | "
        if ("live" in modes and ("simulated" in modes or "scripted" in modes))
        else ("[live-display] | " if "live" in modes else (
            "[simulated-display] | " if ("simulated" in modes or "scripted" in modes) else ""
        ))
    )
    title = "Skydive-Lite — Suite C Real Native macOS Apps (R1–R10)"
    sub = f"{mode_prefix}Per-app median t5_action_ms across configs + honest Pass/Safety/Error badges"  # noqa: E501
    w, pl, pr, top = 1180, 178, 265, 86
    pw = w - pl - pr
    if not tasks:
        return _svg(w, 240, title, sub, [_el("text", "No Suite C (R1–R10) records found", x=w / 2, y=145, text_anchor="middle", class_="lbl")])  # noqa: E501

    rank_cfg = {name: i for i, name in enumerate(CONFIG_ORDER)}
    configs = sorted(
        {str(r.get("config") or "unknown") for r in tasks},
        key=lambda c: (rank_cfg.get(c, len(CONFIG_ORDER)), c),
    )
    order_t = [f"R{i}" for i in range(1, 11)]
    seen_t = {str(r.get("task_id")) for r in tasks}
    tids = [t for t in order_t if t in seen_t] + sorted(seen_t - set(order_t))
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for r in tasks:
        grouped[(str(r.get("task_id")), str(r.get("config") or "unknown"))].append(r)

    def _eff(rec: dict[str, Any]) -> float | None:
        t5 = None if rec.get("error") else _num(rec.get("t5_action_ms"))
        if t5 is None or t5 < 0:
            return None
        t4 = _num(rec.get("t4_ttft_ms"))
        return (t4 + t5) if (t4 is not None and t4 > t5) else t5

    cell_med: dict[tuple[str, str], float | None] = {}
    for k, rows in grouped.items():
        vals = [v for r in rows if (v := _eff(r)) is not None]
        cell_med[k] = percentile(vals, 50)
    hi = max((v for v in cell_med.values() if v is not None), default=500.0)
    x_max = _nice_max(hi * 1.15, 600.0)
    bar_h = max(14, min(20, 44 // max(1, len(configs))))
    grp_h = max(42, len(configs) * (bar_h + 4) + 14)
    pb = top + len(tids) * grp_h
    h = max(280, pb + 84)
    body: list[str] = []

    def sx(ms: float) -> float:
        return round(pl + (min(ms, x_max) / x_max) * pw, 1)

    for i in range(6):
        val, x = x_max * i / 5, sx(x_max * i / 5)
        body.extend([
            _el("line", x1=x, y1=top, x2=x, y2=pb, stroke="#e2e8f0"),
            _el("text", f"{val:.0f}ms", x=x, y=pb + 18, text_anchor="middle", class_="sm"),
        ])
    tx = sx(500.0)
    body.extend([
        _el("line", x1=tx, y1=top - 6, x2=tx, y2=pb + 4, stroke="#059669", stroke_width=1.8, stroke_dasharray="5,4"),  # noqa: E501
        _el("text", "500ms Target", x=tx + 5, y=top - 9, class_="sm", fill="#059669", font_weight=700),  # noqa: E501
    ])
    for gi, tid in enumerate(tids):
        gy = top + gi * grp_h
        if gi % 2:
            body.append(_el("rect", x=14, y=gy, width=w - 28, height=grp_h, fill="#f8fafc", rx=4))
        lbl = REAL_APP_LABELS.get(tid, tid)
        body.append(_el("text", lbl, x=pl - 12, y=gy + grp_h / 2 + 4, text_anchor="end", class_="lbl"))  # noqa: E501
        for ci, cfg in enumerate(configs):
            rows = grouped.get((tid, cfg), [])
            by = gy + 7 + ci * (bar_h + 4)
            col = _config_color(cfg, ci)
            if not rows:
                continue
            med = cell_med.get((tid, cfg))
            ok = sum(1 for r in rows if r.get("passed") is True and not r.get("error"))
            safe = sum(1 for r in rows if r.get("safety_ok") is True)
            tot = len(rows)
            if med is not None:
                bw = round(max(2.0, sx(med) - pl), 1)
                body.append(_el("rect", x=pl, y=by, width=bw, height=bar_h, rx=3, fill=col, fill_opacity=0.9))  # noqa: E501
                val_txt = f"{med:.0f}ms · {ok}/{tot} pass"
            else:
                body.append(_el("rect", x=pl, y=by, width=pw, height=bar_h, rx=3, fill="#fef2f2", stroke="#fca5a5"))  # noqa: E501
                val_txt = f"ERR · {ok}/{tot} pass"
            asr_vals = [v for r in rows if (v := _num(r.get("t1_asr_ms"))) is not None and v > 0]
            asr_tag = f" · ASR {percentile(asr_vals, 50):.0f}ms" if (tid == "R9" and asr_vals) else ""  # noqa: E501
            badge = f"{val_txt}{asr_tag}" + ("" if safe == tot else f" · S!{tot - safe}")
            cls = "err" if (ok == 0 or safe < tot) else "sm"
            body.append(_el("text", badge, x=w - pr + 10, y=by + bar_h - 3, class_=cls))
    ly = pb + 46
    for ci, cfg in enumerate(configs):
        lx = 24 + ci * min(210, (w - 48) // max(1, len(configs)))
        body.extend([
            _el("rect", x=lx, y=ly - 10, width=12, height=12, rx=2, fill=_config_color(cfg, ci)),
            _el("text", cfg, x=lx + 16, y=ly, class_="sm"),
        ])
    return _svg(w, h, title, sub, body)


def generate_charts(
    inputs: Path | str | Sequence[Path | str], out_dir: Path | str, *, suite: str = "all"
) -> dict[str, Path]:
    """Generate benchmark SVG charts from six-clock JSONL inputs."""
    recs = _select_task_rows(load_records(inputs))
    if suite == "a":
        recs = [r for r in recs if r.get("task_id") == "A"]
    elif suite == "b":
        recs = [
            r for r in recs
            if r.get("task_id") != "A" and not str(r.get("task_id") or "").startswith("R")
        ]
    elif suite == "c":
        recs = [r for r in recs if str(r.get("task_id") or "").startswith("R")]
    summaries = summarize_configs(recs)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    wf, pr = out / "latency_waterfall.svg", out / "cost_success_pareto.svg"
    wf.write_text(render_latency_waterfall_svg(summaries), encoding="utf-8")
    pr.write_text(render_pareto_svg(summaries), encoding="utf-8")
    result: dict[str, Path] = {"latency_waterfall": wf, "cost_success_pareto": pr}
    has_suite_c = any(str(r.get("task_id") or "").startswith("R") for r in recs)
    if suite == "c" or has_suite_c:
        ra = out / "real_apps_comparison.svg"
        ra.write_text(render_real_apps_svg(recs), encoding="utf-8")
        result["real_apps_comparison"] = ra
    return result


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Generate skydive-lite SVG charts from JSONL.")
    ap.add_argument("inputs", nargs="+", help="Six-clock JSONL file(s) or directories.")
    ap.add_argument("--out-dir", default="benchmarks/charts", help="Output directory for SVGs.")
    ap.add_argument("--suite", choices=("all", "a", "b", "c"), default="all")
    args = ap.parse_args(argv)
    for name, path in generate_charts(args.inputs, args.out_dir, suite=args.suite).items():
        print(f"{name}: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
