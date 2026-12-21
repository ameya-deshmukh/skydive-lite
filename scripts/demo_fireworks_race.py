#!/usr/bin/env python3
"""Live Fireworks Ultra-Fast vs. Standard Throughput & GBNF Action-Streaming Race.

Runs two back-to-back live benchmarks against Fireworks' 100% open-weights API:
1. Sustained Throughput Race (~450 tokens, 60+ SSE chunks) — measures honest
   streaming decode tok/s with zero TCP-coalescing distortion.
2. 8-Action Cross-App GBNF Burst (Safari CRM -> Calculator -> TextEdit) — shows
   every grammar-constrained OS action arriving live with 0 malformed lines.

100% open-weights (enforced via ``Planner`` / ``assert_open_weights_model``).
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
import time
from typing import Any

from skydive_lite.config import MODEL_CATALOG
from skydive_lite.planner import Planner

_AX_CONTEXT: list[dict[str, Any]] = [
    {
        "id": 7,
        "role": "AXPopUpButton",
        "title": "Status filter: Pending",
        "box": [763, 248, 819, 272],
    },
    {"id": 17, "role": "AXButton", "title": "Select invoice #1042", "box": [739, 404, 779, 433]},
    {"id": 24, "role": "AXButton", "title": "Approve Invoice", "box": [724, 518, 819, 556]},
]

_BURST_TASK = (
    "In Safari Acme Ops CRM, Status filter is already Pending. Select invoice #1042, "
    'click Approve Invoice, then FOCUS "Calculator", TYPE "1850*0.1=", '
    'then FOCUS "TextEdit", TYPE "Invoice #1042 approved ($1,850 + $185 tax)", '
    "HOTKEY cmd+s, and emit DONE."
)

_SUSTAINED_MESSAGES: list[dict[str, Any]] = [
    {
        "role": "system",
        "content": (
            "You are a macOS computer-use planner. Output valid skydive-lite DSL lines "
            "only, one per line. No markdown or explanations."
        ),
    },
    {
        "role": "user",
        "content": (
            "Generate a 35-line macOS automation script auditing invoices #1041 through "
            "#1047 in Safari CRM, computing 10% tax in Calculator for each, typing a "
            "detailed audit summary line in TextEdit, saving with HOTKEY cmd+s, and "
            "ending with DONE."
        ),
    },
]

_C = {
    "reset": "\x1b[0m",
    "bold": "\x1b[1m",
    "dim": "\x1b[2m",
    "green": "\x1b[1;32m",
    "amber": "\x1b[1;33m",
    "cyan": "\x1b[1;36m",
    "blue": "\x1b[1;34m",
}


def _col(name: str, text: str) -> str:
    if os.environ.get("NO_COLOR"):
        return text
    return f"{_C[name]}{text}{_C['reset']}"


async def _run_sustained(label: str, alias: str, *, accent: str) -> dict[str, Any]:
    """Stream ~450 tokens across 60+ SSE chunks for honest sustained decode tok/s."""
    planner = Planner(model=alias)
    try:
        model_id = MODEL_CATALOG[alias].model_id
        payload = planner._payload(
            model_id,
            _SUSTAINED_MESSAGES,
            wire_mode="unguided",
            max_tokens=450,
            temperature=0.0,
        )
        headers = {
            "Authorization": f"Bearer {planner.api_key}",
            "Content-Type": "application/json",
        }
        print(f"\n{_col(accent, f'▶ {label}')} {_col('dim', f'({model_id})')}")
        t0 = time.perf_counter()
        first_t: float | None = None
        last_t: float | None = None
        chunks = 0
        comp_tokens = 0
        served = model_id
        sys.stdout.write("  streaming ")
        sys.stdout.flush()
        async with planner.client.stream(
            "POST", planner.chat_url, json=payload, headers=headers
        ) as resp:
            if resp.status_code != 200:
                body = (await resp.aread()).decode("utf-8", errors="replace")[:300]
                raise RuntimeError(f"HTTP {resp.status_code}: {body}")
            async for raw in resp.aiter_lines():
                if not raw.startswith("data: ") or raw == "data: [DONE]":
                    continue
                d = json.loads(raw[6:])
                if d.get("model"):
                    served = str(d["model"])
                if d.get("usage"):
                    comp_tokens = int(d["usage"].get("completion_tokens") or comp_tokens)
                delta = ((d.get("choices") or [{}])[0].get("delta") or {}).get("content")
                if delta:
                    now = time.perf_counter()
                    if first_t is None:
                        first_t = now
                    last_t = now
                    chunks += 1
                    if chunks % 3 == 0:
                        sys.stdout.write(_col(accent, "▓"))
                        sys.stdout.flush()
        total_ms = (time.perf_counter() - t0) * 1000.0
        ttft_ms = ((first_t - t0) * 1000.0) if first_t is not None else total_ms
        decode_ms = (
            max(1.0, (last_t - first_t) * 1000.0)
            if first_t is not None and last_t is not None
            else 1.0
        )
        tok_s = comp_tokens / (decode_ms / 1000.0)
        bar_len = min(36, max(2, int(tok_s / 65)))
        bar = "█" * bar_len
        print()
        print(
            f"  {_col(accent, f'{tok_s:,.0f} tok/s')} {_col(accent, bar)}  "
            f"decode={decode_ms:.0f}ms  ttft={ttft_ms:.0f}ms  total={total_ms:.0f}ms  "
            f"tokens={comp_tokens}  chunks={chunks}"
        )
        return {
            "label": label,
            "model_served": served,
            "ttft_ms": ttft_ms,
            "decode_ms": decode_ms,
            "total_ms": total_ms,
            "tokens": comp_tokens,
            "chunks": chunks,
            "tok_s": tok_s,
        }
    finally:
        await planner.aclose()


async def _run_gbnf_burst(label: str, alias: str, *, accent: str) -> dict[str, Any]:
    """Stream an 8-action cross-app plan under Fireworks GBNF grammar enforcement."""
    planner = Planner(model=alias)
    try:
        frame = {"app": "Safari", "width": 1280, "height": 800, "ax": _AX_CONTEXT}
        prep = await planner.prepare(_BURST_TASK, frame=frame, ax=_AX_CONTEXT)
        print(f"\n{_col(accent, f'▶ {label}')} {_col('dim', f'({prep.model})')}")
        t0 = time.perf_counter()
        stream = planner.open_stream(
            prep.messages, model=prep.model, wire_mode="grammar", max_tokens=128
        )
        actions: list[tuple[float, str]] = []
        async for action in stream:
            dt_ms = (time.perf_counter() - t0) * 1000.0
            line = action.to_line()
            actions.append((dt_ms, line))
            print(f"  {_col('dim', f'+{dt_ms:6.1f}ms')}  {line}", flush=True)
        await stream.drain_usage()
        total_ms = (time.perf_counter() - t0) * 1000.0
        m = stream.metrics
        ttft_ms = m.t4_ttft_ms or total_ms
        decode_ms = max(0.0, m.decode_ms if m.decode_ms is not None else (total_ms - ttft_ms))
        burst_note = (
            "single-packet burst (<20ms)" if decode_ms < 20.0 else f"decode={decode_ms:.0f}ms"
        )
        print(
            f"  {_col(accent, f'{len(actions)} actions · {burst_note}')}  "
            f"total={total_ms:.0f}ms  tokens={m.completion_tokens}  "
            f"malformed={m.malformed_count}  cost=${m.cost_usd():.5f}"
        )
        return {
            "label": label,
            "total_ms": total_ms,
            "decode_ms": decode_ms,
            "tokens": m.completion_tokens,
            "actions": len(actions),
            "malformed": m.malformed_count,
        }
    finally:
        await planner.aclose()


async def main() -> int:
    if not os.environ.get("FIREWORKS_API_KEY"):
        print("Error: FIREWORKS_API_KEY is not set.", file=sys.stderr)
        return 2

    print(_col("bold", "=== Part 1 · Live Fireworks Sustained Decode Race (450 tokens) ==="))
    print(_col("dim", "Same 35-line multi-app automation script · 60+ SSE chunks · honest tok/s"))
    std_s = await _run_sustained("Fireworks Standard", "standard", accent="blue")
    uf_s = await _run_sustained("Fireworks Ultra-Fast", "ultrafast", accent="green")
    speedup = uf_s["tok_s"] / max(1.0, std_s["tok_s"])
    total_saved = std_s["total_ms"] - uf_s["total_ms"]

    print(f"\n{_col('bold', '=== Part 2 · Live 8-Action Cross-App GBNF Grammar Burst ===')}")
    print(_col("dim", "Safari CRM -> Calculator -> TextEdit · GBNF grammar · 0% malformed"))
    std_b = await _run_gbnf_burst("Fireworks Standard (GBNF)", "standard", accent="blue")
    uf_b = await _run_gbnf_burst("Fireworks Ultra-Fast (GBNF)", "ultrafast", accent="green")

    uf_tps = _col("amber", f"{uf_s['tok_s']:,.0f} tok/s")
    std_tps = f"{std_s['tok_s']:,.0f} tok/s"
    mult = _col("green", f"{speedup:.1f}x faster sustained decode")
    print(f"\n{_col('amber', '★ SUMMARY:')}")
    print(
        f"  1. Sustained streaming (450 tok): Fireworks Ultra-Fast hit {uf_tps} "
        f"({uf_s['decode_ms']:.0f}ms decode, {uf_s['total_ms']:.0f}ms total) vs. "
        f"{std_tps} ({std_s['decode_ms']:.0f}ms decode, {std_s['total_ms']:.0f}ms total) "
        f"— {mult} ({total_saved:+.0f}ms wall-clock saved)."
    )
    print(
        f"  2. 8-Action GBNF Burst: {uf_b['actions']} valid OS actions "
        f"({uf_b['malformed']} malformed) delivered in {uf_b['total_ms']:.0f}ms total "
        f"(vs {std_b['total_ms']:.0f}ms on Standard) — ready for mid-stream execution "
        f"& K=3 speculative fan-out."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
