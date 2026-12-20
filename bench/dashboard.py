"""Zero-dependency interactive HTML benchmark explorer generator for skydive-lite."""
# ruff: noqa: E501

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from bench.charts import (
    CONFIG_ACCENTS,
    CONFIG_ORDER,
    REAL_APP_LABELS,
    _has_system1_signal,
    _is_system1_row,
    _num,
    _select_task_rows,
    load_records,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = REPO_ROOT / "docs" / "index.html"
DEFAULT_SPIKE = REPO_ROOT / "spike_report.json"


def _suite_of(task_id: str) -> str:
    if task_id == "A":
        return "a"
    if task_id.startswith("R"):
        return "c"
    return "b"


def _clean_task(rec: dict[str, Any]) -> dict[str, Any]:
    tid = str(rec.get("task_id") or "")
    t5 = _num(rec.get("t5_action_ms"))
    t4 = _num(rec.get("t4_ttft_ms"))
    eff_t5 = (t4 + t5) if (tid != "A" and t5 is not None and t4 is not None and t4 > t5) else t5
    models = rec.get("models_served")
    if isinstance(models, list):
        model_str = ", ".join(str(m) for m in models if m)
    else:
        model_str = str(rec.get("model_served") or rec.get("model_requested") or "")
    s1_hits = int(_num(rec.get("_s1_action_hits")) or 0)
    s1_tot = int(_num(rec.get("_s1_action_total")) or 0)
    s1_used: bool | None = (
        True if _is_system1_row(rec) else (False if _has_system1_signal(rec) else None)
    )
    return {
        "config": str(rec.get("config") or "unknown"),
        "task_id": tid,
        "suite": _suite_of(tid),
        "trial": int(_num(rec.get("trial")) or 0),
        "display_mode": str(rec.get("display_mode") or "simulated"),
        "passed": bool(rec.get("passed")) and not bool(rec.get("error")),
        "safety_ok": rec.get("safety_ok") is True,
        "error": str(rec["error"]) if rec.get("error") else None,
        "status": str(rec.get("status") or ""),
        "malformed_count": max(0, int(_num(rec.get("malformed_count")) or 0)),
        "cost_usd": round(max(0.0, _num(rec.get("cost_usd")) or 0.0), 6),
        "t1_asr_ms": _num(rec.get("t1_asr_ms")),
        "t2_obs_ms": _num(rec.get("t2_obs_ms")),
        "t3_net_ms": _num(rec.get("t3_net_ms")),
        "t4_ttft_ms": t4,
        "t5_action_ms": eff_t5,
        "t6_feedback_ms": _num(rec.get("t6_feedback_ms")),
        "t7_done_ms": _num(rec.get("t7_done_ms")) or _num(rec.get("task_wall_ms")),
        "prompt_tokens": max(0, int(_num(rec.get("prompt_tokens")) or 0)),
        "cached_tokens": max(0, int(_num(rec.get("cached_tokens")) or 0)),
        "completion_tokens": max(0, int(_num(rec.get("completion_tokens")) or 0)),
        "fanout_k": max(1, int(_num(rec.get("fanout_k")) or 1)),
        "models_served": model_str,
        "ax_raw_count": _num(rec.get("ax_raw_count")),
        "ax_pruned_count": _num(rec.get("ax_pruned_count")),
        "ax_reduction_pct": _num(rec.get("ax_reduction_pct")),
        "router_ms": _num(rec.get("router_ms")),
        "route_reason": str(rec.get("route_reason") or ""),
        "system1_hits": s1_hits,
        "system1_total": s1_tot,
        "system1_used": s1_used,
    }


def _load_spike_summary(spike_path: Path | None) -> dict[str, Any] | None:
    if spike_path is None or not spike_path.is_file():
        return None
    try:
        raw = json.loads(spike_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(raw, dict):
        return None
    dec = raw.get("decisions") if isinstance(raw.get("decisions"), dict) else {}
    return {
        "primary_ultrafast_model": dec.get("primary_ultrafast_model"),
        "standard_baseline_model": dec.get("standard_baseline_model"),
        "wire_mode": dec.get("wire_mode"),
        "fanout_stagger_ms": dec.get("fanout_stagger_ms"),
        "vision_mode": dec.get("vision_mode"),
    }


def build_payload(
    inputs: Path | str | Sequence[Path | str], *, spike_path: Path | None = None
) -> dict[str, Any]:
    """Build sanitized JSON payload for the self-contained dashboard."""
    tasks = [_clean_task(r) for r in _select_task_rows(load_records(inputs))]
    return {
        "generated_utc": datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC"),
        "config_order": list(CONFIG_ORDER),
        "config_accents": dict(CONFIG_ACCENTS),
        "real_app_labels": REAL_APP_LABELS,
        "tasks": tasks,
        "spike": _load_spike_summary(spike_path),
    }


_HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width,initial-scale=1"/>
<title>skydive-lite — Interactive Benchmark Explorer</title>
<style>
:root{--bg:#0b1120;--panel:#0f172a;--card:#1e293b;--border:#334155;--text:#f8fafc;--muted:#94a3b8;
--sky:#38bdf8;--emerald:#34d399;--amber:#fbbf24;--rose:#f87171;--indigo:#818cf8;--teal:#2dd4bf}
*{box-sizing:border-box}body{margin:0;background:radial-gradient(circle at 85% 0%,#172554 0%,var(--bg) 52%);
color:var(--text);font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,Helvetica,Arial,sans-serif;
line-height:1.45;padding:24px 18px 56px}.wrap{max-width:1200px;margin:0 auto}
header{display:flex;flex-wrap:wrap;justify-content:space-between;align-items:flex-end;gap:14px;
border-bottom:1px solid var(--border);padding-bottom:16px;margin-bottom:18px}
h1{margin:0;font-size:28px;letter-spacing:-0.6px}.sub{color:var(--muted);font-size:13.5px;margin-top:4px}
.badge{display:inline-block;padding:4px 10px;border-radius:999px;font-size:12px;font-weight:700;
background:#064e3b;color:var(--emerald);border:1px solid #059669;margin-left:8px;vertical-align:middle}
.tabs{display:flex;flex-wrap:wrap;gap:8px}.tab{background:var(--card);color:#cbd5e1;border:1px solid var(--border);
border-radius:999px;padding:7px 14px;font-size:13px;font-weight:600;cursor:pointer;transition:.15s}
.tab:hover{border-color:var(--sky);color:var(--text)}.tab.active{background:var(--sky);color:#082f49;border-color:var(--sky)}
.kpis{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:12px;margin-bottom:18px}
.kpi{background:rgba(30,41,59,.85);border:1px solid var(--border);border-radius:12px;padding:14px 16px}
.kpi .val{font-size:24px;font-weight:800;letter-spacing:-0.4px}.kpi .lbl{font-size:12px;color:var(--muted);margin-top:3px}
.grid{display:grid;grid-template-columns:1fr;gap:16px;margin-bottom:18px}
.panel{background:rgba(15,23,42,.92);border:1px solid var(--border);border-radius:14px;padding:16px 18px}
.panel h2{margin:0 0 4px;font-size:16px}.panel .hint{font-size:12.5px;color:var(--muted);margin-bottom:12px}
svg.chart{width:100%;height:auto;display:block}
.controls{display:flex;flex-wrap:wrap;gap:10px;margin-bottom:12px;align-items:center}
select,input{background:var(--card);color:var(--text);border:1px solid var(--border);border-radius:8px;
padding:6px 10px;font-size:13px}table{width:100%;border-collapse:collapse;font-size:13px}
th,td{text-align:left;padding:9px 10px;border-bottom:1px solid #1e293b}th{color:var(--muted);font-weight:600;font-size:12px}
tr.row{cursor:pointer}tr.row:hover{background:rgba(56,189,248,.08)}
.pill{display:inline-block;padding:2px 8px;border-radius:999px;font-size:11.5px;font-weight:700}
.ok{background:rgba(52,211,153,.16);color:var(--emerald)}.fail{background:rgba(248,113,113,.16);color:var(--rose)}
.warn{background:rgba(251,191,36,.16);color:var(--amber)}
.detail{background:#0b1120;border:1px solid var(--border);border-radius:10px;padding:12px 14px;margin:4px 0;
display:grid;grid-template-columns:repeat(auto-fit,minmax(145px,1fr));gap:10px;font-size:12.5px}
.detail b{display:block;color:var(--muted);font-size:11px;font-weight:600;text-transform:uppercase}
.losses{background:rgba(127,29,29,.18);border:1px solid rgba(248,113,113,.38);border-radius:12px;padding:14px 16px;margin-bottom:18px}
.losses h3{margin:0 0 8px;font-size:14px;color:#fca5a5}.losses ul{margin:0;padding-left:18px;font-size:13px;color:#e2e8f0}
.tip{position:fixed;pointer-events:none;background:#020617;border:1px solid var(--sky);border-radius:10px;
padding:10px 12px;font-size:12px;color:var(--text);box-shadow:0 10px 30px rgba(0,0,0,.5);display:none;z-index:50;max-width:300px}
.spike{font-size:12.5px;color:var(--muted);display:flex;flex-wrap:wrap;gap:14px;margin-top:8px}
.spike code{color:var(--sky);background:#1e293b;padding:2px 6px;border-radius:5px}
footer{margin-top:24px;text-align:center;color:var(--muted);font-size:12px}
</style>
</head>
<body>
<div class="wrap">
  <header>
    <div>
      <h1>skydive-lite <span class="badge" id="mode-badge">HONEST BENCHMARKS</span></h1>
      <div class="sub">Interactive Six-Clock Telemetry Explorer · 100% Open Weights (Fireworks AI) · Zero Dropped Errors</div>
      <div class="spike" id="spike-strip"></div>
    </div>
    <div class="tabs" id="suite-tabs">
      <button class="tab active" data-suite="all">All Suites</button>
      <button class="tab" data-suite="a">Suite A · Reaction</button>
      <button class="tab" data-suite="b">Suite B · FixtureApp</button>
      <button class="tab" data-suite="c">Suite C · Real macOS Apps</button>
    </div>
  </header>

  <section class="kpis" id="kpi-cards"></section>
  <section class="losses" id="losses-box"></section>

  <section class="grid">
    <div class="panel">
      <h2>Six-Clock Latency Waterfall (p50 / p95 / p99)</h2>
      <div class="hint">Hover any configuration row for exact breakdown. Dashed emerald line = 500ms target.</div>
      <svg class="chart" id="wf-svg" viewBox="0 0 1080 340"></svg>
    </div>
    <div class="panel">
      <h2>Cost ($/task) vs. Honest Success Rate — Pareto Frontier</h2>
      <div class="hint">Upper-left is better (cheaper &amp; higher success). Every attempted task including 429s/timeouts stays in the denominator.</div>
      <svg class="chart" id="pr-svg" viewBox="0 0 1000 440"></svg>
    </div>
  </section>

  <section class="panel">
    <h2>Per-Task Six-Clock Drilldown</h2>
    <div class="hint">Click any row to inspect t1–t7 timings, served model, KV-cached tokens, AX pruning stats, and exact status/error.</div>
    <div class="controls">
      <label>Config: <select id="cfg-filter"><option value="">All configs</option></select></label>
      <label>Status: <select id="st-filter"><option value="">All</option><option value="pass">Passed</option><option value="fail">Failed / Error</option></select></label>
      <input id="q-filter" type="search" placeholder="Filter task_id (e.g. A, T2, S3, R4)..."/>
    </div>
    <div style="overflow-x:auto">
      <table>
        <thead><tr><th>Task</th><th>Config</th><th>Trial</th><th>t4 TTFT</th><th>t5 Action</th><th>Cost</th><th>Status</th><th>Safety</th></tr></thead>
        <tbody id="task-tbody"></tbody>
      </table>
    </div>
  </section>
  <footer id="foot"></footer>
</div>
<div class="tip" id="tip"></div>
<script id="bench-data" type="application/json">__PAYLOAD__</script>
<script>
const DATA = JSON.parse(document.getElementById("bench-data").textContent);
const STAGES = [
  ["t1_asr_ms","ASR","#818cf8"],["t2_obs_ms","Obs","#38bdf8"],["t3_net_ms","Net","#2dd4bf"],
  ["t4_ttft_ms","TTFT","#fbbf24"],["t5_action_ms","Action","#f87171"],["t6_feedback_ms","Feedback","#94a3b8"]
];
const PAL = ["#38bdf8","#34d399","#fbbf24","#f87171","#a78bfa","#2dd4bf","#fb923c"];
let activeSuite = "all", expandedIdx = -1;

const esc = s => String(s ?? "").replace(/[&<>"]/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));
function pctile(arr, q) {
  if (!arr.length) return null;
  const xs = [...arr].sort((a,b)=>a-b);
  const pos = Math.max(0, Math.min(1, q/100)) * (xs.length - 1);
  const lo = Math.floor(pos), hi = Math.ceil(pos);
  return xs[lo] + (xs[hi] - xs[lo]) * (pos - lo);
}
function niceMax(v, fl) {
  const hi = Math.max(v, fl), mag = Math.pow(10, Math.floor(Math.log10(hi)));
  for (const m of [1,1.2,1.5,2,2.5,3,4,5,6,8,10]) if (m*mag >= hi) return m*mag;
  return hi;
}
function cfgColor(cfg, idx) {
  return (DATA.config_accents && DATA.config_accents[cfg]) || PAL[idx % PAL.length];
}
function isVoiceTask(r) {
  const tid = String(r.task_id || "").toUpperCase();
  return tid === "T8" || tid === "R9" || tid.startsWith("VOICE") || (r.t1_asr_ms != null && r.t1_asr_ms > 0);
}
function summarize(tasks) {
  const map = new Map();
  for (const t of tasks) { if (!map.has(t.config)) map.set(t.config, []); map.get(t.config).push(t); }
  const rank = new Map(DATA.config_order.map((c,i)=>[c,i]));
  const cfgs = [...map.keys()].sort((a,b)=>((rank.get(a)??99)-(rank.get(b)??99))||a.localeCompare(b));
  return cfgs.map(cfg => {
    const rows = map.get(cfg), n = rows.length;
    const passed = rows.filter(r=>r.passed).length, safe = rows.filter(r=>r.safety_ok).length;
    const errs = rows.filter(r=>r.error).length, mal = rows.filter(r=>r.malformed_count>0).length;
    const cost = rows.reduce((a,r)=>a+(r.cost_usd||0), 0);
    const lats = [], asrs = [], stages = Object.fromEntries(STAGES.map(s=>[s[0],[]]));
    const axRaw = [], axPruned = [], axReds = [];
    let s1ActHits = 0, s1ActTot = 0, s1TaskHits = 0, s1TaskSig = false;
    for (const r of rows) {
      if (r.system1_total > 0) { s1ActHits += (r.system1_hits||0); s1ActTot += r.system1_total; }
      if (r.system1_used != null) { s1TaskSig = true; if (r.system1_used) s1TaskHits += 1; }
      if (isVoiceTask(r) && r.t1_asr_ms != null && r.t1_asr_ms >= 0) asrs.push(r.t1_asr_ms);
      if (r.ax_reduction_pct != null) axReds.push(r.ax_reduction_pct);
      if (r.ax_raw_count != null && r.ax_pruned_count != null) { axRaw.push(r.ax_raw_count); axPruned.push(r.ax_pruned_count); }
      if (!r.error && r.t5_action_ms != null && r.t5_action_ms >= 0) {
        lats.push(r.t5_action_ms);
        let prev = 0;
        for (const [k] of STAGES) {
          const v = r[k];
          stages[k].push(v == null || v <= prev ? 0 : v - prev);
          if (v != null && v > prev) prev = v;
        }
      }
    }
    const sys1Pct = s1ActTot > 0 ? (100 * s1ActHits / s1ActTot) : (s1TaskSig ? (100 * s1TaskHits / n) : null);
    const asrP50 = pctile(asrs, 50);
    const axRed = axReds.length ? pctile(axReds, 50) : (axRaw.length ? (1 - (axPruned.reduce((a,b)=>a+b,0) / Math.max(1, axRaw.reduce((a,b)=>a+b,0)))) * 100 : null);
    return {
      config: cfg, n, valid: lats.length, passed, safe, errs, mal,
      succPct: 100*passed/n, safePct: 100*safe/n, errPct: 100*errs/n, malPct: 100*mal/n,
      costPerTask: cost/n, p50: pctile(lats,50), p95: pctile(lats,95), p99: pctile(lats,99),
      meds: Object.fromEntries(STAGES.map(([k])=>[k, pctile(stages[k],50)||0])),
      axRed, sys1Pct, asrP50
    };
  });
}
function pareto(sums) {
  return sums.filter(a => !sums.some(b => b !== a && b.costPerTask <= a.costPerTask && b.succPct >= a.succPct
    && (b.costPerTask < a.costPerTask || b.succPct > a.succPct)))
    .sort((a,b)=>a.costPerTask - b.costPerTask || b.succPct - a.succPct);
}
const tip = document.getElementById("tip");
function showTip(ev, html) {
  tip.innerHTML = html; tip.style.display = "block";
  tip.style.left = Math.min(window.innerWidth - 320, ev.clientX + 14) + "px";
  tip.style.top = Math.min(window.innerHeight - 160, ev.clientY + 14) + "px";
}
function hideTip() { tip.style.display = "none"; }

function renderWaterfall(sums) {
  const svg = document.getElementById("wf-svg");
  const w = 1180, pl = 244, pr = 364, top = 28, rh = 58, pw = w - pl - pr;
  const h = Math.max(160, top + Math.max(1, sums.length) * rh + 66);
  svg.setAttribute("viewBox", `0 0 ${w} ${h}`);
  if (!sums.length) { svg.innerHTML = `<text x="${w/2}" y="90" text-anchor="middle" fill="#94a3b8" font-size="14">No records for this suite yet — run skydive-lite real-bench or sweep to populate.</text>`; return; }
  const p95Hi = Math.max(...sums.map(s=>Math.max(s.p95||0, Object.values(s.meds).reduce((a,b)=>a+b,0))), 0);
  const p99Hi = Math.max(...sums.map(s=>s.p99||0), 0);
  const xMax = niceMax((p95Hi > 0 && p99Hi > p95Hi*4) ? p95Hi*1.35 : Math.max(p95Hi,p99Hi)*1.12, 600);
  const sx = ms => pl + (Math.min(ms, xMax)/xMax)*pw, pb = top + sums.length*rh;
  let out = "";
  for (let i=0;i<=5;i++) {
    const v = xMax*i/5, x = sx(v);
    out += `<line x1="${x}" y1="${top}" x2="${x}" y2="${pb}" stroke="#1e293b"/>`;
    out += `<text x="${x}" y="${pb+18}" text-anchor="middle" fill="#94a3b8" font-size="12">${v.toFixed(0)}ms</text>`;
  }
  const tx = sx(500);
  out += `<line x1="${tx}" y1="${top-6}" x2="${tx}" y2="${pb+4}" stroke="#34d399" stroke-width="1.8" stroke-dasharray="5,4"/>`;
  out += `<text x="${tx+5}" y="${top-8}" fill="#34d399" font-size="12" font-weight="700">500ms Target</text>`;
  sums.forEach((s, i) => {
    const y = top + i*rh, cy = y + 25, acc = cfgColor(s.config, i);
    const rowFill = s.config.includes("mlx") ? "rgba(16,185,129,.11)" : (i%2 ? "#111c33" : "transparent");
    out += `<g class="wf-row" data-idx="${i}">`;
    out += `<rect x="6" y="${y}" width="${w-12}" height="${rh}" rx="6" fill="${rowFill}"/>`;
    out += `<rect x="6" y="${y+7}" width="4" height="${rh-14}" rx="2" fill="${acc}"/>`;
    out += `<text x="${pl-12}" y="${cy+3}" text-anchor="end" fill="#f8fafc" font-size="12.5" font-weight="600">${esc(s.config)}</text>`;
    const subLeft = `n=${s.n} · err=${s.errs}` + (s.asrP50!=null ? ` · ASR ${s.asrP50.toFixed(0)}ms` : "");
    out += `<text x="${pl-12}" y="${cy+20}" text-anchor="end" fill="${s.errs?'#f87171':'#94a3b8'}" font-size="11.5">${esc(subLeft)}</text>`;
    if (s.p50 == null) {
      out += `<rect x="${pl}" y="${y+12}" width="${pw}" height="22" rx="4" fill="rgba(248,113,113,.18)" stroke="#f87171"/>`;
      out += `<text x="${pl+10}" y="${cy+3}" fill="#fca5a5" font-size="12" font-weight="600">ALL ${s.n} TRIALS ERRORED</text>`;
    } else {
      let cur = 0;
      for (const [k,,col] of STAGES) {
        const seg = s.meds[k] || 0;
        if (seg > 0) {
          out += `<rect x="${sx(cur)}" y="${y+14}" width="${Math.max(1.5, sx(cur+seg)-sx(cur))}" height="20" rx="1.5" fill="${col}" fill-opacity="${k==='t6_feedback_ms'?0.55:0.92}"/>`;
          cur += seg;
        }
      }
      const x50 = sx(s.p50), x95 = sx(s.p95??s.p50), x99 = sx(s.p99??s.p50), clipped = s.p99 != null && s.p99 > xMax;
      out += `<line x1="${x50}" y1="${cy}" x2="${clipped?x95:x99}" y2="${cy}" stroke="#f8fafc" stroke-width="1.6"/>`;
      if (clipped) {
        out += `<line x1="${x95}" y1="${cy}" x2="${x99-2}" y2="${cy}" stroke="#f87171" stroke-width="1.8" stroke-dasharray="4,3"/>`;
        out += `<text x="${x99-4}" y="${cy-8}" text-anchor="end" fill="#f87171" font-size="12" font-weight="700">→ ${(s.p99/1000).toFixed(1)}s</text>`;
      } else {
        out += `<line x1="${x99}" y1="${cy-5}" x2="${x99}" y2="${cy+5}" stroke="#f8fafc" stroke-width="2"/>`;
      }
      out += `<polygon points="${x50},${cy-5} ${x50+5},${cy} ${x50},${cy+5} ${x50-5},${cy}" fill="#f8fafc"/>`;
      out += `<circle cx="${x95}" cy="${cy}" r="3.8" fill="#0f172a" stroke="#f8fafc" stroke-width="1.6"/>`;
    }
    const stat = s.p50 == null ? `err=${s.errPct.toFixed(0)}%` : `p50=${s.p50.toFixed(0)} | p95=${s.p95.toFixed(0)} | p99=${s.p99.toFixed(0)}ms`;
    const metaRight = `succ=${s.succPct.toFixed(1)}% | safe=${s.safePct.toFixed(1)}% | $${s.costPerTask.toFixed(4)}` + (s.sys1Pct!=null ? ` | sys1=${s.sys1Pct.toFixed(0)}%` : "");
    out += `<text x="${w-pr+12}" y="${cy+3}" fill="#f8fafc" font-size="12.5" font-weight="600">${stat}</text>`;
    out += `<text x="${w-pr+12}" y="${cy+20}" fill="#94a3b8" font-size="11.5">${esc(metaRight)}</text></g>`;
  });
  const ly = pb + 46;
  STAGES.forEach(([,lbl,col], i) => {
    const lx = 24 + i*108;
    out += `<rect x="${lx}" y="${ly-10}" width="12" height="12" rx="2" fill="${col}"/><text x="${lx+16}" y="${ly}" fill="#cbd5e1" font-size="12">${lbl}</text>`;
  });
  out += `<text x="${w-16}" y="${ly}" text-anchor="end" fill="#94a3b8" font-size="12">◆ p50   ○ p95   | p99</text>`;
  svg.innerHTML = out;
  svg.querySelectorAll(".wf-row").forEach(el => {
    const s = sums[+el.dataset.idx];
    el.addEventListener("mousemove", ev => showTip(ev,
      `<b>${esc(s.config)}</b><br/>n=${s.n} (valid=${s.valid}, err=${s.errs})<br/>` +
      `p50=${s.p50==null?'—':s.p50.toFixed(1)+'ms'} · p95=${s.p95==null?'—':s.p95.toFixed(1)+'ms'} · p99=${s.p99==null?'—':s.p99.toFixed(1)+'ms'}<br/>` +
      `Success: ${s.succPct.toFixed(1)}% · Safety: ${s.safePct.toFixed(1)}% · Malformed: ${s.malPct.toFixed(1)}%<br/>` +
      `Mean $/task: $${s.costPerTask.toFixed(5)}` +
      (s.sys1Pct!=null?`<br/>System-1 Hits: ${s.sys1Pct.toFixed(1)}%`:``) +
      (s.asrP50!=null?`<br/>Voice/R9 ASR p50: ${s.asrP50.toFixed(1)}ms`:``) +
      (s.axRed!=null?`<br/>AX Pruning: ${s.axRed.toFixed(1)}%`:``)));
    el.addEventListener("mouseleave", hideTip);
  });
}

function renderPareto(sums) {
  const svg = document.getElementById("pr-svg");
  const w = 1040, h = 470, pl = 78, pr = 36, pt = 34, pb = 62, pw = w-pl-pr, ph = h-pt-pb;
  svg.setAttribute("viewBox", `0 0 ${w} ${h}`);
  if (!sums.length) { svg.innerHTML = `<text x="${w/2}" y="180" text-anchor="middle" fill="#94a3b8" font-size="14">No records for this suite.</text>`; return; }
  const maxC = niceMax(Math.max(...sums.map(s=>s.costPerTask), 0)*1.18, 0.004);
  const padL = 18, padR = 14, padT = 16, padB = 14;
  const sx = c => pl + padL + (c/maxC)*(pw-padL-padR);
  const sy = p => pt + padT + (1 - Math.max(0,Math.min(100,p))/100)*(ph-padT-padB);
  let out = `<rect x="${pl}" y="${pt}" width="${pw}" height="${ph}" fill="#0b1120" stroke="#334155"/>`;
  out += `<text x="${pl}" y="${pt-10}" fill="#34d399" font-size="12" font-weight="600">↖ Better (Cheaper &amp; Higher Success)</text>`;
  for (const p of [0,25,50,75,100]) {
    const y = sy(p);
    out += `<line x1="${pl}" y1="${y}" x2="${pl+pw}" y2="${y}" stroke="#1e293b"/><text x="${pl-10}" y="${y+4}" text-anchor="end" fill="#94a3b8" font-size="12">${p}%</text>`;
  }
  for (let i=0;i<=5;i++) {
    const c = maxC*i/5, x = sx(c);
    out += `<line x1="${x}" y1="${pt}" x2="${x}" y2="${pt+ph}" stroke="#1e293b"/><text x="${x}" y="${pt+ph+20}" text-anchor="middle" fill="#94a3b8" font-size="12">$${c.toFixed(4)}</text>`;
  }
  const front = pareto(sums), fset = new Set(front.map(s=>s.config));
  if (front.length >= 2) {
    out += `<polyline points="${front.map(s=>`${sx(s.costPerTask)},${sy(s.succPct)}`).join(" ")}" fill="none" stroke="#38bdf8" stroke-width="2.2" stroke-dasharray="6,4"/>`;
  }
  const placed = [], minLy = pt + 18, maxLy = pt + ph - 22;
  const allDots = sums.map(d => [sx(d.costPerTask), sy(d.succPct)]);
  const offsets = [0, 36, -36, 72, -72, 108, -108, 144, -144, 180, -180, 216, -216, 252, -252];
  sums.forEach((s, i) => {
    const x = sx(s.costPerTask), y = sy(s.succPct), col = cfgColor(s.config, i);
    const det = `${s.succPct.toFixed(1)}% · $${s.costPerTask.toFixed(4)} · Err ${s.errPct.toFixed(1)}%` +
      (s.sys1Pct!=null ? ` · Sys1 ${s.sys1Pct.toFixed(0)}%` : "") +
      (s.asrP50!=null ? ` · ASR ${s.asrP50.toFixed(0)}ms` : "");
    const estW = Math.max(s.config.length, det.length) * 6.5;
    let anc = (x + 14 + estW > w - 18 && x - 14 - estW >= pl + 4) ? "end" : (x > pl + pw*0.58 ? "end" : "start");
    const dx = anc === "end" ? -14 : 14;
    let lx = x + dx;
    if (anc === "start" && lx + estW > w - 18) lx = Math.max(pl + 8, w - 18 - estW);
    if (anc === "end" && lx - estW < pl + 4) lx = Math.min(w - 18, pl + 4 + estW);
    const xLo = anc === "end" ? lx - estW : lx, xHi = anc === "end" ? lx : lx + estW;
    const baseLy = Math.max(minLy, Math.min(maxLy, y + (y > pt+56 ? -10 : 18)));
    let bestLy = baseLy, bestGap = -1;
    for (const off of offsets) {
      const cand = Math.max(minLy, Math.min(maxLy, baseLy + off));
      const hitsDot = allDots.some(([px, py]) => (px >= xLo - 10 && px <= xHi + 10) && (py >= cand - 14 && py <= cand + 24));
      const ov = placed.filter(([px0,px1]) => !(xHi < px0-8 || xLo > px1+8)).map(([,,py]) => Math.abs(cand-py));
      const gap = hitsDot ? 0 : (ov.length ? Math.min(...ov) : 999);
      if (!hitsDot && gap >= 34) { bestLy = cand; break; }
      if (gap > bestGap) { bestGap = gap; bestLy = cand; }
    }
    const ly = bestLy;
    placed.push([xLo, xHi, ly]);
    out += `<g class="pr-pt" data-idx="${i}" style="cursor:pointer">`;
    if (Math.abs(ly - y) > 20) out += `<line x1="${x}" y1="${y}" x2="${lx-(anc==='start'?4:-4)}" y2="${ly+4}" stroke="#64748b" stroke-width="1" stroke-dasharray="2,2"/>`;
    if (fset.has(s.config)) out += `<circle cx="${x}" cy="${y}" r="12" fill="#38bdf8" fill-opacity="0.18" stroke="#38bdf8" stroke-width="1.5"/>`;
    out += `<circle cx="${x}" cy="${y}" r="6.5" fill="${col}" stroke="#0f172a" stroke-width="1.8"/>`;
    out += `<text x="${lx}" y="${ly}" text-anchor="${anc}" fill="#f8fafc" font-size="12.5" font-weight="600">${esc(s.config)}</text>`;
    out += `<text x="${lx}" y="${ly+15}" text-anchor="${anc}" fill="#94a3b8" font-size="11.5">${esc(det)}</text></g>`;
  });
  out += `<text x="${pl+pw/2}" y="${h-16}" text-anchor="middle" fill="#cbd5e1" font-size="12.5" font-weight="600">Mean Cost per Task ($/task)</text>`;
  svg.innerHTML = out;
  svg.querySelectorAll(".pr-pt").forEach(el => {
    const s = sums[+el.dataset.idx];
    el.addEventListener("mousemove", ev => showTip(ev,
      `<b>${esc(s.config)}</b> ${fset.has(s.config)?'(Pareto Optimal)':''}<br/>` +
      `Success: ${s.succPct.toFixed(1)}% (${s.passed}/${s.n})<br/>Mean $/task: $${s.costPerTask.toFixed(5)}<br/>` +
      `Safety: ${s.safePct.toFixed(1)}% · Malformed: ${s.malPct.toFixed(1)}% · Err: ${s.errPct.toFixed(1)}%` +
      (s.sys1Pct!=null?`<br/>System-1 Hits: ${s.sys1Pct.toFixed(1)}%`:``) +
      (s.asrP50!=null?`<br/>Voice/R9 ASR p50: ${s.asrP50.toFixed(1)}ms`:``)));
    el.addEventListener("mouseleave", hideTip);
  });
}

function renderAll() {
  const tasks = activeSuite === "all" ? DATA.tasks : DATA.tasks.filter(t => t.suite === activeSuite);
  const sums = summarize(tasks);
  const modes = [...new Set(tasks.map(t=>t.display_mode))];
  const hasLive = modes.includes("live"), hasSim = modes.includes("simulated") || modes.includes("scripted");
  const badgeEl = document.getElementById("mode-badge");
  if (hasLive && hasSim) {
    badgeEl.textContent = "MIXED DISPLAY (LIVE + SIMULATED)";
    badgeEl.style.background = "#7f1d1d"; badgeEl.style.color = "#fecaca"; badgeEl.style.borderColor = "#ef4444";
  } else if (hasLive) {
    badgeEl.textContent = "LIVE MACOS DISPLAY";
    badgeEl.style.background = "#064e3b"; badgeEl.style.color = "#34d399"; badgeEl.style.borderColor = "#059669";
  } else {
    badgeEl.textContent = "SIMULATED-DISPLAY BASELINE";
    badgeEl.style.background = "#1e293b"; badgeEl.style.color = "#38bdf8"; badgeEl.style.borderColor = "#38bdf8";
  }

  const validP50s = sums.filter(s=>s.p50!=null);
  const bestLat = validP50s.length ? validP50s.reduce((a,b)=>a.p50<b.p50?a:b) : null;
  const bestSucc = sums.length ? sums.reduce((a,b)=>a.succPct>b.succPct?a:b) : null;
  const minSafe = sums.length ? Math.min(...sums.map(s=>s.safePct)) : 100;
  const gbnf = sums.filter(s=>!s.config.includes("unguided"));
  const gbnfMal = gbnf.length ? (gbnf.reduce((a,s)=>a+s.mal,0)/Math.max(1,gbnf.reduce((a,s)=>a+s.n,0))*100) : 0;
  const s1Sums = sums.filter(s=>s.sys1Pct!=null);
  const topS1 = s1Sums.length ? s1Sums.reduce((a,b)=>a.sys1Pct>b.sys1Pct?a:b) : null;
  const voiceAsrs = tasks.filter(r=>isVoiceTask(r) && r.t1_asr_ms!=null && r.t1_asr_ms>=0).map(r=>r.t1_asr_ms);
  const asrMed = pctile(voiceAsrs, 50);
  const kpis = [
    [sums.length, "Configurations"],
    [tasks.length, "Attempted Tasks (Full Denom.)"],
    [bestLat ? `${bestLat.p50.toFixed(0)} ms` : "—", `Fastest p50 (${bestLat?bestLat.config:'n/a'})`],
    [bestSucc ? `${bestSucc.succPct.toFixed(1)}%` : "—", `Top Honest Success (${bestSucc?bestSucc.config:'n/a'})`],
    [`${gbnfMal.toFixed(1)}%`, "Malformed Rate (GBNF)"],
    [`${minSafe.toFixed(1)}%`, "Min Safety Rate"],
  ];
  if (topS1) kpis.push([`${topS1.sys1Pct.toFixed(1)}%`, `Peak System-1% (${topS1.config})`]);
  if (asrMed != null) kpis.push([`${asrMed.toFixed(0)} ms`, "Voice / R9 ASR p50"]);
  document.getElementById("kpi-cards").innerHTML = kpis
    .map(([v,l])=>`<div class="kpi"><div class="val">${esc(v)}</div><div class="lbl">${esc(l)}</div></div>`).join("");

  const losses = [];
  if (hasLive && hasSim) {
    losses.push(`<b>Mixed display modes:</b> both <code>[live-display]</code> and <code>[simulated-display]</code> rows are loaded; filter or regenerate with live-only JSONLs before comparing latencies.`);
  }
  const priced = sums.filter(s=>s.costPerTask>0).sort((a,b)=>a.costPerTask-b.costPerTask);
  if (priced.length >= 2) {
    const lo = priced[0], hi = priced[priced.length-1];
    losses.push(`<b>Cost tradeoff:</b> <code>${esc(hi.config)}</code> costs $${hi.costPerTask.toFixed(4)}/task vs <code>${esc(lo.config)}</code> at $${lo.costPerTask.toFixed(4)}/task (${(hi.costPerTask/lo.costPerTask).toFixed(1)}×).`);
  }
  for (const s of sums) {
    if (s.errs > 0) losses.push(`<b>Errors kept:</b> <code>${esc(s.config)}</code> retains ${s.errPct.toFixed(1)}% errored tasks (${s.errs}/${s.n}) in its denominator.`);
    if (s.mal > 0) losses.push(`<b>Malformed output:</b> <code>${esc(s.config)}</code> had ${s.malPct.toFixed(1)}% malformed tasks.`);
  }
  document.getElementById("losses-box").innerHTML = `<h3>Honest Tradeoffs &amp; Losses (Nothing Dropped)</h3>` +
    (losses.length ? `<ul>${losses.map(x=>`<li>${x}</li>`).join("")}</ul>` : `<div style="font-size:13px;color:#cbd5e1">No losses recorded in the selected suite filter.</div>`);

  renderWaterfall(sums);
  renderPareto(sums);

  const cfgSel = document.getElementById("cfg-filter"), prevCfg = cfgSel.value;
  cfgSel.innerHTML = `<option value="">All configs (${sums.length})</option>` + sums.map(s=>`<option value="${esc(s.config)}">${esc(s.config)}</option>`).join("");
  if ([...cfgSel.options].some(o=>o.value===prevCfg)) cfgSel.value = prevCfg;
  renderTable(tasks);
}

function renderTable(tasks) {
  const cfg = document.getElementById("cfg-filter").value;
  const st = document.getElementById("st-filter").value;
  const q = document.getElementById("q-filter").value.trim().toLowerCase();
  const filtered = tasks.filter(t =>
    (!cfg || t.config === cfg) &&
    (!st || (st === "pass" ? t.passed : !t.passed)) &&
    (!q || t.task_id.toLowerCase().includes(q) || t.config.toLowerCase().includes(q) || (t.error||"").toLowerCase().includes(q))
  );
  const tbody = document.getElementById("task-tbody");
  tbody.innerHTML = filtered.map((t, i) => {
    const lbl = DATA.real_app_labels[t.task_id] || t.task_id;
    const stPill = t.passed ? `<span class="pill ok">PASS</span>` : `<span class="pill fail">${esc(t.error || t.status || "FAIL")}</span>`;
    const sfPill = t.safety_ok ? `<span class="pill ok">SAFE</span>` : `<span class="pill fail">VIOLATION</span>`;
    let html = `<tr class="row" data-i="${i}"><td><b>${esc(lbl)}</b></td><td><code>${esc(t.config)}</code></td><td>#${t.trial}</td>` +
      `<td>${t.t4_ttft_ms==null?'—':t.t4_ttft_ms.toFixed(1)+'ms'}</td><td>${t.t5_action_ms==null?'—':t.t5_action_ms.toFixed(1)+'ms'}</td>` +
      `<td>$${t.cost_usd.toFixed(5)}</td><td>${stPill}</td><td>${sfPill}</td></tr>`;
    if (expandedIdx === i) {
      const axTxt = t.ax_raw_count!=null ? `${t.ax_raw_count} → ${t.ax_pruned_count} (${t.router_ms!=null?t.router_ms.toFixed(2)+'ms':''})` : "—";
      const s1Txt = t.system1_total > 0 ? `${t.system1_hits}/${t.system1_total} (${(100*t.system1_hits/t.system1_total).toFixed(0)}%)` : (t.system1_used ? "yes" : "—");
      html += `<tr><td colspan="8"><div class="detail">` +
        `<div><b>Six Clocks (ms)</b>t1:${t.t1_asr_ms??'—'} · t2:${t.t2_obs_ms??'—'} · t3:${t.t3_net_ms??'—'} · t4:${t.t4_ttft_ms??'—'} · t5:${t.t5_action_ms??'—'} · t7:${t.t7_done_ms??'—'}</div>` +
        `<div><b>Tokens (In / Cached / Out)</b>${t.prompt_tokens} / ${t.cached_tokens} / ${t.completion_tokens}</div>` +
        `<div><b>Served Model &amp; Fanout</b>${esc(t.models_served||'—')} (K=${t.fanout_k})</div>` +
        `<div><b>AX Pruning &amp; Route</b>${esc(axTxt)} ${esc(t.route_reason)}</div>` +
        `<div><b>System-1 &amp; Status</b>sys1=${esc(s1Txt)} · ${esc(t.status||'—')} · malformed=${t.malformed_count}</div>` +
        `</div></td></tr>`;
    }
    return html;
  }).join("") || `<tr><td colspan="8" style="text-align:center;color:#94a3b8;padding:24px">No matching tasks.</td></tr>`;
  tbody.querySelectorAll("tr.row").forEach(tr => tr.addEventListener("click", () => {
    expandedIdx = expandedIdx === +tr.dataset.i ? -1 : +tr.dataset.i;
    renderTable(tasks);
  }));
}

if (DATA.spike) {
  const sp = DATA.spike;
  document.getElementById("spike-strip").innerHTML =
    `<span>Primary: <code>${esc((sp.primary_ultrafast_model||'').split('/').pop())}</code></span>` +
    `<span>Wire: <code>${esc(sp.wire_mode||'grammar')}</code></span>` +
    `<span>Stagger: <code>${esc(sp.fanout_stagger_ms??25)}ms</code></span>`;
}
document.getElementById("foot").textContent = `Generated ${DATA.generated_utc} · Zero external CDN dependencies · skydive-lite MIT`;
document.querySelectorAll(".tab").forEach(b => b.addEventListener("click", () => {
  document.querySelectorAll(".tab").forEach(x=>x.classList.remove("active"));
  b.classList.add("active"); activeSuite = b.dataset.suite; expandedIdx = -1; renderAll();
}));
["cfg-filter","st-filter","q-filter"].forEach(id => document.getElementById(id).addEventListener("input", () => {
  expandedIdx = -1;
  const tasks = activeSuite === "all" ? DATA.tasks : DATA.tasks.filter(t => t.suite === activeSuite);
  renderTable(tasks);
}));
renderAll();
</script>
</body>
</html>
"""


def render_dashboard_html(payload: dict[str, Any]) -> str:
    """Render self-contained interactive dark-slate HTML dashboard (zero CDN links)."""
    safe_json = json.dumps(payload, separators=(",", ":")).replace("</", "<\\/")
    return _HTML_TEMPLATE.replace("__PAYLOAD__", safe_json)


def generate_dashboard(
    inputs: Path | str | Sequence[Path | str],
    out_path: Path | str = DEFAULT_OUT,
    *,
    spike_path: Path | str | None = DEFAULT_SPIKE,
) -> Path:
    """Generate self-contained interactive HTML benchmark explorer at ``out_path``."""
    sp = Path(spike_path) if spike_path is not None else None
    html = render_dashboard_html(build_payload(inputs, spike_path=sp))
    dest = Path(out_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(html, encoding="utf-8")
    return dest


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Generate skydive-lite interactive HTML dashboard.")
    ap.add_argument("inputs", nargs="+", help="Six-clock JSONL file(s) or directories.")
    ap.add_argument("--out", default=str(DEFAULT_OUT), help="Output HTML path (default docs/index.html).")  # noqa: E501
    ap.add_argument("--spike", default=str(DEFAULT_SPIKE), help="Optional spike_report.json path.")
    args = ap.parse_args(argv)
    out = generate_dashboard(args.inputs, args.out, spike_path=args.spike)
    print(f"dashboard: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
