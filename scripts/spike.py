#!/usr/bin/env python3
"""Empirical Fireworks API and local-tooling spike for skydive-lite.

Runs 6 probes against https://api.fireworks.ai/inference/v1/chat/completions using a
persistent HTTP/2 client and writes measured results + routing decisions to
spike_report.json.
"""

from __future__ import annotations

import asyncio
import base64
import importlib.util
import io
import json
import math
import os
import shutil
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
from PIL import Image, ImageDraw

from skydive_lite.config import (
    FIREWORKS_CHAT_URL,
    assert_open_weights_model,
)
from skydive_lite.protocol import (
    ACTION_JSON_SCHEMA,
    GBNF_GRAMMAR,
    ProtocolError,
    parse_actions_json,
    parse_actions_text,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
REPORT_PATH = REPO_ROOT / "spike_report.json"
N_SAMPLES = 5

# --- Model IDs from SPECS.md (verified live via `nexus model list --json`) ---
ULTRAFAST_1214 = "accounts/fireworks/routers/deepseek-v4p1-flash-1214-ultrafast"
ULTRAFAST_1017 = "accounts/fireworks/routers/deepseek-v4p1-flash-1017-ultrafast"
STANDARD_1214 = "accounts/fireworks/models/deepseek-v4p1-flash-1214"
STANDARD_FALLBACK = "accounts/fireworks/models/deepseek-v4p1-flash"
KIMI_ULTRAFAST = "accounts/fireworks/routers/kimi-k3p1-pro-ultrafast"
GLM_FLASH = "accounts/fireworks/models/glm-5p3-flash"
GLM_FLASH_LATEST = "accounts/fireworks/routers/glm-flash-latest"
AUTO_MODEL = "auto"

DSL_HINT = (
    "Reply with exactly one action line in this DSL (no prose, no code fences):\n"
    'CLICK_AX <id> | DBLCLICK_AX <id> | CLICK_XY <x> <y> | TYPE "<text>" | '
    'PRESS <key> | HOTKEY <mods+key> | SCROLL <x> <y> <delta> | FOCUS "<text>" | '
    'WAIT <ms> | ASK "<text>" | DONE "<text>"\n'
    "Coordinates are normalized 0..1000. AX ids refer to the AX table."
)

AX_TABLE_ROWS: list[tuple[int, str, str, list[int]]] = [
    (1, "AXButton", "New Note", [20, 40, 110, 72]),
    (2, "AXButton", "Delete", [120, 40, 190, 72]),
    (3, "AXButton", "Share", [200, 40, 270, 72]),
    (4, "AXButton", "Export", [280, 40, 350, 72]),
    (5, "AXButton", "Filter", [360, 40, 430, 72]),
    (6, "AXTextField", "Search Notes", [440, 40, 720, 72]),
    (7, "AXButton", "Save", [1150, 40, 1250, 72]),
    (8, "AXButton", "Cancel", [1040, 40, 1140, 72]),
    (9, "AXStaticText", "Notes", [20, 120, 90, 150]),
    (10, "AXStaticText", "Drafts", [20, 170, 90, 200]),
    (11, "AXStaticText", "Archive", [20, 220, 90, 250]),
    (12, "AXStaticText", "Trash", [20, 270, 90, 300]),
    (13, "AXStaticText", "Settings", [20, 320, 90, 350]),
    (14, "AXRow", "Invoice #4092", [240, 160, 700, 200]),
    (15, "AXRow", "Invoice #4093", [240, 210, 700, 250]),
    (16, "AXRow", "Receipt #2210", [240, 260, 700, 300]),
    (17, "AXRow", "Order #1042", [240, 310, 700, 350]),
    (18, "AXRow", "Order #1043", [240, 360, 700, 400]),
    (19, "AXRow", "Ticket #771", [240, 410, 700, 450]),
    (20, "AXRow", "Report Q3", [240, 460, 700, 500]),
    (21, "AXRow", "Report Q4", [240, 510, 700, 550]),
    (22, "AXPopUpButton", "Status: Pending", [820, 160, 1010, 200]),
    (23, "AXPopUpButton", "Priority: Normal", [1020, 160, 1210, 200]),
    (24, "AXTextField", "Title", [820, 230, 1210, 270]),
    (25, "AXTextArea", "Body", [820, 290, 1210, 520]),
    (26, "AXCheckBox", "Notify team", [820, 550, 940, 580]),
    (27, "AXButton", "Attach File", [820, 600, 930, 640]),
    (28, "AXButton", "Send", [950, 600, 1040, 640]),
    (29, "AXTab", "Details", [820, 660, 920, 700]),
    (30, "AXTab", "Activity", [930, 660, 1040, 700]),
]


def percentile(values: list[float], p: float) -> float | None:
    if not values:
        return None
    s = sorted(values)
    if len(s) == 1:
        return s[0]
    k = (len(s) - 1) * p / 100.0
    f, c = math.floor(k), math.ceil(k)
    if f == c:
        return s[f]
    return s[f] + (s[c] - s[f]) * (k - f)


def r2(x: float | None) -> float | None:
    return None if x is None else round(float(x), 2)


def ax_table_text() -> str:
    lines = ["AX tree (30 interactive elements):"]
    for eid, role, title, box in AX_TABLE_ROWS:
        lines.append(f'[{eid}] {role} "{title}" box={box}')
    return "\n".join(lines)


def render_ui_image(width: int = 1280, height: int = 800) -> Image.Image:
    """Deterministic synthetic UI mockup matching the AX table."""
    img = Image.new("RGB", (width, height), (245, 246, 248))
    d = ImageDraw.Draw(img)
    # Window chrome + toolbar
    d.rectangle([0, 0, width, 90], fill=(232, 234, 238))
    d.rectangle([0, 90, 220, height], fill=(224, 227, 232))
    labels = ["New Note", "Delete", "Share", "Export", "Filter", "Save", "Cancel"]
    for i, label in enumerate(labels):
        x0 = 20 if i < 5 else (1040 if i == 6 else 1150)
        x1 = x0 + (100 if i < 5 else 90)
        color = (52, 120, 246) if label == "Save" else (255, 255, 255)
        d.rectangle([x0, 28, x1, 62], fill=color, outline=(160, 168, 180))
        d.text((x0 + 8, 38), label, fill=(20, 20, 20))
    d.rectangle([440, 28, 720, 62], fill=(255, 255, 255), outline=(160, 168, 180))
    d.text((452, 38), "Search Notes", fill=(120, 120, 120))
    # Sidebar
    for i, label in enumerate(["Notes", "Drafts", "Archive", "Trash", "Settings"]):
        d.text((24, 132 + i * 50), label, fill=(30, 30, 30))
    # Row list
    titles = [
        "Invoice #4092",
        "Invoice #4093",
        "Receipt #2210",
        "Order #1042",
        "Order #1043",
        "Ticket #771",
        "Report Q3",
        "Report Q4",
    ]
    for i, title in enumerate(titles):
        y0 = 160 + i * 50
        fill = (214, 228, 252) if i == 3 else (255, 255, 255)
        d.rectangle([240, y0, 700, y0 + 40], fill=fill, outline=(190, 196, 206))
        d.text((252, y0 + 12), title, fill=(20, 20, 20))
    # Detail pane
    d.rectangle([820, 160, 1010, 200], fill=(255, 244, 214), outline=(180, 170, 140))
    d.text((832, 172), "Status: Pending", fill=(30, 30, 30))
    d.rectangle([1020, 160, 1210, 200], fill=(255, 255, 255), outline=(180, 180, 180))
    d.text((1032, 172), "Priority: Normal", fill=(30, 30, 30))
    d.rectangle([820, 230, 1210, 270], fill=(255, 255, 255), outline=(180, 180, 180))
    d.text((832, 242), "Order #1042", fill=(30, 30, 30))
    d.rectangle([820, 290, 1210, 520], fill=(255, 255, 255), outline=(180, 180, 180))
    d.text((832, 302), "Body text...", fill=(60, 60, 60))
    # A green triangle canvas target (no AX node) for grounding checks
    d.polygon([(900, 700), (950, 760), (850, 760)], fill=(34, 170, 80))
    return img


def jpeg_data_url(img: Image.Image, quality: int = 70) -> str:
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=quality)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"


def build_vision_messages(data_url: str, instruction: str) -> list[dict[str, Any]]:
    user_text = f"{ax_table_text()}\n\nInstruction: {instruction}"
    return [
        {"role": "system", "content": f"You are a macOS computer-use planner. {DSL_HINT}"},
        {
            "role": "user",
            "content": [
                {"type": "text", "text": user_text},
                {"type": "image_url", "image_url": {"url": data_url}},
            ],
        },
    ]


def build_text_messages(system_text: str, user_text: str) -> list[dict[str, Any]]:
    return [
        {"role": "system", "content": system_text},
        {"role": "user", "content": user_text},
    ]


def build_throughput_messages() -> list[dict[str, Any]]:
    """Long structured output (~150-200 tokens) so the decode window is measurable."""
    sentence = "The quick brown fox jumps over the lazy dog near the quiet riverbank at sunrise."
    return build_text_messages(
        "You are a macOS computer-use planner. Reply with exactly 8 action lines in DSL: "
        'TYPE "<text>", one per line, no prose.',
        f"Output exactly 8 TYPE actions in the DSL (one per line, no prose). Each TYPE "
        f"action must type this sentence: {sentence}",
    )


def extract_usage(usage: Any) -> dict[str, Any]:
    if not isinstance(usage, dict):
        return {}
    details = usage.get("prompt_tokens_details")
    if not isinstance(details, dict):
        details = {}
    cached = usage.get("cached_tokens")
    if cached is None:
        cached = details.get("cached_tokens")
    return {
        "prompt_tokens": usage.get("prompt_tokens"),
        "completion_tokens": usage.get("completion_tokens"),
        "cached_tokens": cached,
    }


def _headers() -> dict[str, str]:
    key = os.environ.get("FIREWORKS_API_KEY")
    if not key:
        raise RuntimeError("FIREWORKS_API_KEY is not set")
    return {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}


async def stream_chat(
    client: httpx.AsyncClient,
    model: str,
    messages: list[dict[str, Any]],
    *,
    response_format: dict[str, Any] | None = None,
    max_tokens: int = 64,
    temperature: float = 0.0,
    reasoning_effort: str | None = "none",
    cancel_after_content_chunks: int | None = None,
    on_line: Any = None,
) -> dict[str, Any]:
    """Run one streaming chat completion, measuring TTFT and decode speed.

    ``ttft_ms`` is time-to-first *content* delta (action-parseable output); reasoning
    deltas (``reasoning_content``) are tracked separately via ``first_delta_ms`` and
    ``reasoning_chars``. DeepSeek v4.1 Flash / Kimi emit reasoning by default, which is
    disabled with ``reasoning_effort="none"`` unless overridden.
    """
    assert_open_weights_model(model)
    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "stream": True,
        "stream_options": {"include_usage": True},
        "max_tokens": max_tokens,
        "temperature": temperature,
    }
    if reasoning_effort is not None:
        payload["reasoning_effort"] = reasoning_effort
    if response_format is not None:
        payload["response_format"] = response_format

    result: dict[str, Any] = {
        "model_requested": model,
        "status": None,
        "ttft_ms": None,
        "first_delta_ms": None,
        "total_ms": None,
        "completion_tokens": None,
        "prompt_tokens": None,
        "cached_tokens": None,
        "decode_tps": None,
        "decode_window_ms": None,
        "model_served": None,
        "text": "",
        "content_chunks": 0,
        "reasoning_chars": 0,
        "usage_raw": None,
        "error": None,
        "cancelled": False,
    }
    t0 = time.perf_counter()
    t_first: float | None = None
    t_first_any: float | None = None
    t_last = t0
    usage: dict[str, Any] = {}
    parts: list[str] = []
    try:
        async with client.stream(
            "POST", FIREWORKS_CHAT_URL, json=payload, headers=_headers()
        ) as resp:
            result["status"] = resp.status_code
            if resp.status_code != 200:
                body = await resp.aread()
                result["error"] = body.decode("utf-8", errors="replace")[:600]
                result["total_ms"] = round((time.perf_counter() - t0) * 1000, 2)
                return result
            async for raw_line in resp.aiter_lines():
                if not raw_line or not raw_line.startswith("data:"):
                    continue
                data = raw_line[5:].strip()
                if not data or data == "[DONE]":
                    continue
                try:
                    chunk = json.loads(data)
                except json.JSONDecodeError:
                    continue
                now = time.perf_counter()
                if chunk.get("usage"):
                    usage = extract_usage(chunk["usage"])
                    result["usage_raw"] = chunk["usage"]
                if chunk.get("model"):
                    result["model_served"] = chunk["model"]
                choices = chunk.get("choices") or []
                if choices:
                    delta = choices[0].get("delta") or {}
                    reasoning = delta.get("reasoning_content")
                    if reasoning:
                        if t_first_any is None:
                            t_first_any = now
                            result["first_delta_ms"] = round((now - t0) * 1000, 2)
                        result["reasoning_chars"] += len(reasoning)
                    content = delta.get("content")
                    if content:
                        if t_first_any is None:
                            t_first_any = now
                            result["first_delta_ms"] = round((now - t0) * 1000, 2)
                        if t_first is None:
                            t_first = now
                            result["ttft_ms"] = round((now - t0) * 1000, 2)
                        t_last = now
                        parts.append(content)
                        result["content_chunks"] += 1
                        if on_line is not None:
                            on_line(content)
                        if (
                            cancel_after_content_chunks is not None
                            and result["content_chunks"] >= cancel_after_content_chunks
                        ):
                            result["cancelled"] = True
                            break
    except Exception as exc:  # noqa: BLE001 - record any transport failure honestly
        result["error"] = f"{type(exc).__name__}: {exc}"
        result["total_ms"] = round((time.perf_counter() - t0) * 1000, 2)
        return result

    result["text"] = "".join(parts)
    result["total_ms"] = round((time.perf_counter() - t0) * 1000, 2)
    result["prompt_tokens"] = usage.get("prompt_tokens")
    result["completion_tokens"] = usage.get("completion_tokens")
    result["cached_tokens"] = usage.get("cached_tokens")
    if t_first is not None:
        decode_window = t_last - t_first
        result["decode_window_ms"] = round(decode_window * 1000, 2)
        # Fireworks may batch short generations into a single network read, which makes
        # first-to-last-delta timing meaningless; only report tok/s for a real window.
        if decode_window >= 0.02 and result["content_chunks"] >= 2:
            ctoks = usage.get("completion_tokens")
            if isinstance(ctoks, int) and ctoks > 0:
                result["decode_tps"] = round(max(ctoks - 1, 1) / decode_window, 2)
            else:
                result["decode_tps"] = round((result["content_chunks"] - 1) / decode_window, 2)
    return result


def summarize_requests(results: list[dict[str, Any]]) -> dict[str, Any]:
    ok = [r for r in results if r["status"] == 200 and r["error"] is None]
    ttfts = [r["ttft_ms"] for r in ok if r["ttft_ms"] is not None]
    tpss = [r["decode_tps"] for r in ok if r["decode_tps"] is not None]
    cached = [r["cached_tokens"] for r in ok if r["cached_tokens"] is not None]
    first_deltas = [r["first_delta_ms"] for r in ok if r["first_delta_ms"] is not None]
    return {
        "n": len(results),
        "ok": len(ok),
        "http_statuses": sorted({r["status"] for r in results if r["status"] is not None}),
        "vision_accepted": any(r["status"] == 200 and bool(r["text"]) for r in results),
        "p50_ttft_ms": r2(percentile(ttfts, 50)),
        "p95_ttft_ms": r2(percentile(ttfts, 95)),
        "p50_first_delta_ms": r2(percentile(first_deltas, 50)),
        "decode_tps_p50": r2(percentile(tpss, 50)),
        "model_served": next((r["model_served"] for r in results if r["model_served"]), None),
        "cached_token_hits": sum(1 for c in cached if c and c > 0),
        "reasoning_chars_total": sum(r["reasoning_chars"] for r in results),
        "empty_content_responses": sum(
            1 for r in results if r["status"] == 200 and not r["text"]
        ),
        "errors": [r["error"] for r in results if r["error"]][:2],
    }


def slim_result(r: dict[str, Any], keep_text: bool = False) -> dict[str, Any]:
    out = {
        "status": r["status"],
        "ttft_ms": r["ttft_ms"],
        "first_delta_ms": r["first_delta_ms"],
        "reasoning_chars": r["reasoning_chars"],
        "total_ms": r["total_ms"],
        "prompt_tokens": r["prompt_tokens"],
        "cached_tokens": r["cached_tokens"],
        "completion_tokens": r["completion_tokens"],
        "decode_tps": r["decode_tps"],
        "decode_window_ms": r["decode_window_ms"],
        "model_served": r["model_served"],
        "error": r["error"],
    }
    if keep_text:
        out["text"] = r["text"][:400]
    return out


async def run_probe1(
    client: httpx.AsyncClient,
    data_url: str,
    models: list[str],
) -> dict[str, Any]:
    """Probe 1: vision + serverless matrix, N=5 warm requests per model."""
    messages = build_vision_messages(data_url, "Click the Save button.")
    thr_messages = build_throughput_messages()
    out: dict[str, Any] = {}
    for model in models:
        assert_open_weights_model(model)
        eff: str | None = "none"
        warmup = await stream_chat(client, model, messages, max_tokens=32, reasoning_effort=eff)
        if warmup["status"] == 400 and warmup["error"]:
            # Some models/routes reject reasoning_effort; retry without it and record that.
            eff = None
            warmup = await stream_chat(
                client, model, messages, max_tokens=32, reasoning_effort=eff
            )
        results = []
        for _ in range(N_SAMPLES):
            results.append(
                await stream_chat(client, model, messages, max_tokens=32, reasoning_effort=eff)
            )
        # Decode throughput on long structured output (1 warm + 3 measured).
        await stream_chat(
            client, model, thr_messages, max_tokens=400, reasoning_effort=eff
        )
        thr_results = []
        for _ in range(3):
            thr_results.append(
                await stream_chat(
                    client, model, thr_messages, max_tokens=400, reasoning_effort=eff
                )
            )
        thr_tps = [r["decode_tps"] for r in thr_results if r["decode_tps"] is not None]
        summary = summarize_requests(results)
        summary["reasoning_effort"] = eff
        summary["warmup_status"] = warmup["status"]
        summary["warmup_error"] = warmup["error"]
        summary["decode_tps_p50"] = r2(percentile(thr_tps, 50))
        summary["decode_tps_samples"] = len(thr_tps)
        summary["throughput_ok"] = sum(1 for r in thr_results if r["status"] == 200)
        out[model] = {
            "summary": summary,
            "requests": [slim_result(r) for r in results],
            "throughput_requests": [slim_result(r) for r in thr_results],
        }
        print(
            f"[probe1] {model}: statuses={summary['http_statuses']} "
            f"vision={summary['vision_accepted']} p50={summary['p50_ttft_ms']}ms "
            f"tps={summary['decode_tps_p50']} (n_tps={len(thr_tps)}) eff={eff}",
            flush=True,
        )
    return out


async def run_reasoning_ablation(
    client: httpx.AsyncClient, model: str, data_url: str
) -> dict[str, Any]:
    """Measure default reasoning vs reasoning_effort='none' on the winning model."""
    messages = build_vision_messages(data_url, "Click the Save button.")
    out: dict[str, Any] = {}
    for label, eff in (("default", None), ("reasoning_effort_none", "none")):
        results = []
        for _ in range(3):
            results.append(
                await stream_chat(client, model, messages, max_tokens=48, reasoning_effort=eff)
            )
        summary = summarize_requests(results)
        summary["reasoning_effort"] = eff
        summary["completion_tokens_p50"] = r2(
            percentile(
                [r["completion_tokens"] for r in results if r["completion_tokens"] is not None],
                50,
            )
        )
        out[label] = {
            "summary": summary,
            "requests": [slim_result(r, keep_text=True) for r in results],
        }
        print(
            f"[ablation] {label}: vision={summary['vision_accepted']} "
            f"p50_content_ttft={summary['p50_ttft_ms']}ms "
            f"p50_first_delta={summary['p50_first_delta_ms']}ms "
            f"empty={summary['empty_content_responses']}",
            flush=True,
        )
    return out


async def run_probe2(client: httpx.AsyncClient, model: str) -> dict[str, Any]:
    """Probe 2: unguided vs GBNF grammar vs JSON schema on the winning ultra-fast model."""
    messages = build_vision_messages(
        jpeg_data_url(render_ui_image()),
        "Click the Save button.",
    )
    json_schema_format = {
        "type": "json_schema",
        "json_schema": {"name": "action_plan", "schema": ACTION_JSON_SCHEMA},
    }
    grammar_format = {"type": "grammar", "grammar": GBNF_GRAMMAR}
    modes: dict[str, dict[str, Any] | None] = {
        "unguided": None,
        "grammar": grammar_format,
        "json_schema": json_schema_format,
    }
    # Long structured output (8 TYPE lines, valid in all three modes) so the
    # first-to-last-delta decode window is measurable despite server-side batching.
    throughput_messages = build_throughput_messages()
    out: dict[str, Any] = {}
    for mode, fmt in modes.items():
        warmup = await stream_chat(
            client, model, messages, response_format=fmt, max_tokens=48
        )
        results = []
        valid = 0
        for _ in range(N_SAMPLES):
            r = await stream_chat(
                client, model, messages, response_format=fmt, max_tokens=48
            )
            results.append(r)
            if r["status"] == 200 and r["error"] is None:
                try:
                    if mode == "json_schema":
                        actions = parse_actions_json(r["text"])
                    else:
                        actions = parse_actions_text(r["text"])
                    if actions:
                        valid += 1
                except ProtocolError:
                    pass
        summary = summarize_requests(results)
        summary["parse_valid"] = valid
        summary["parse_valid_rate"] = round(valid / N_SAMPLES, 3)
        summary["warmup_status"] = warmup["status"]
        summary["warmup_error"] = warmup["error"]
        summary["sample_text"] = next((r["text"][:200] for r in results if r["text"]), "")

        # Throughput measurement on long output (N=5 warm).
        await stream_chat(
            client, model, throughput_messages, response_format=fmt, max_tokens=400
        )
        thr_results = []
        for _ in range(N_SAMPLES):
            thr_results.append(
                await stream_chat(
                    client, model, throughput_messages, response_format=fmt, max_tokens=400
                )
            )
        thr_tps = [r["decode_tps"] for r in thr_results if r["decode_tps"] is not None]
        thr_summary = summarize_requests(thr_results)
        thr_summary["decode_tps_p50_measurable"] = r2(percentile(thr_tps, 50))
        thr_summary["decode_tps_samples"] = len(thr_tps)
        summary["throughput"] = thr_summary
        out[mode] = {
            "summary": summary,
            "requests": [slim_result(r, keep_text=True) for r in results],
            "throughput_requests": [slim_result(r, keep_text=True) for r in thr_results],
        }
        print(
            f"[probe2] {mode}: statuses={summary['http_statuses']} "
            f"valid={summary['parse_valid']}/{N_SAMPLES} "
            f"p50={summary['p50_ttft_ms']}ms tps={thr_summary['decode_tps_p50_measurable']} "
            f"(n_tps={len(thr_tps)})",
            flush=True,
        )
    return out


def long_prefix(tag: str, approx_tokens: int = 1500) -> str:
    """Deterministic ~1,500-token system prefix (approx 4 chars/token)."""
    target_chars = approx_tokens * 4
    base = (
        "The quick brown fox jumps over the lazy dog while the UI planner inspects "
        "the accessibility tree and verifies each normalized bounding box. "
    )
    parts = [f"PREFIX {tag}."]
    total = len(parts[0])
    i = 0
    while total < target_chars:
        line = f"Row {i:03d}: {base}"
        parts.append(line)
        total += len(line) + 1
        i += 1
    return "\n".join(parts)


async def run_probe3(client: httpx.AsyncClient, model: str) -> dict[str, Any]:
    """Probe 3: prefix caching & usage accounting across 5 sequential turns."""
    system_text = long_prefix("cache-probe-1500")
    turns = []
    for i in range(5):
        messages = build_text_messages(
            system_text,
            f'Turn {i}: acknowledge with DONE "ok".',
        )
        r = await stream_chat(client, model, messages, max_tokens=16)
        turns.append(
            {
                "turn": i,
                "status": r["status"],
                "ttft_ms": r["ttft_ms"],
                "prompt_tokens": r["prompt_tokens"],
                "completion_tokens": r["completion_tokens"],
                "cached_tokens": r["cached_tokens"],
                "usage_in_final_chunk": bool(r["usage_raw"]),
                "usage_raw_keys": sorted(r["usage_raw"].keys()) if r["usage_raw"] else [],
                "error": r["error"],
            }
        )
    ok_turns = [t for t in turns if t["status"] == 200]
    cached = [t["cached_tokens"] for t in ok_turns if t["cached_tokens"] is not None]
    summary = {
        "prefix_chars": len(system_text),
        "approx_prefix_tokens": len(system_text) // 4,
        "n_turns": len(turns),
        "ok_turns": len(ok_turns),
        "usage_present_all": bool(ok_turns) and all(t["usage_in_final_chunk"] for t in ok_turns),
        "prompt_tokens_present": bool(ok_turns)
        and all(t["prompt_tokens"] is not None for t in ok_turns),
        "completion_tokens_present": bool(ok_turns)
        and all(t["completion_tokens"] is not None for t in ok_turns),
        "cached_tokens_present": bool(ok_turns)
        and all(t["cached_tokens"] is not None for t in ok_turns),
        "cached_token_hits": sum(1 for c in cached if c and c > 0),
        "total_cached_tokens": sum(cached),
        "prompt_tokens_first": ok_turns[0]["prompt_tokens"] if ok_turns else None,
        "p50_ttft_ms": r2(percentile([t["ttft_ms"] for t in ok_turns if t["ttft_ms"]], 50)),
    }
    print(
        f"[probe3] turns={summary['ok_turns']}/{len(turns)} "
        f"usage_present={summary['usage_present_all']} "
        f"cached_hits={summary['cached_token_hits']}",
        flush=True,
    )
    return {"summary": summary, "turns": turns}


async def _fanout_burst(
    client: httpx.AsyncClient,
    model: str,
    prefix: str,
    stagger_ms: int,
) -> list[dict[str, Any]]:
    suffixes = [
        'Slot 0 (AX-first): reply with DONE "s0".',
        'Slot 1 (visual-spatial): reply with DONE "s1".',
        'Slot 2 (safety-conservative): reply with DONE "s2".',
    ]

    async def slot(idx: int) -> dict[str, Any]:
        if stagger_ms and idx:
            await asyncio.sleep(stagger_ms * idx / 1000.0)
        messages = build_text_messages(prefix, suffixes[idx])
        return await stream_chat(client, model, messages, max_tokens=16)

    return list(await asyncio.gather(*(slot(i) for i in range(3))))


async def run_probe4(client: httpx.AsyncClient, model: str) -> dict[str, Any]:
    """Probe 4: K=3 fan-out bursts at 0ms and 25ms stagger."""
    out: dict[str, Any] = {}
    for stagger_ms in (0, 25):
        bursts: list[dict[str, Any]] = []
        all_results: list[dict[str, Any]] = []
        for b in range(N_SAMPLES):
            # Unique prefix per burst so cross-burst cache warmth cannot confound.
            prefix = long_prefix(f"fanout-stagger{stagger_ms}-burst{b}")
            results = await _fanout_burst(client, model, prefix, stagger_ms)
            all_results.extend(results)
            bursts.append(
                {
                    "burst": b,
                    "statuses": [r["status"] for r in results],
                    "ttft_ms": [r["ttft_ms"] for r in results],
                    "cached_tokens": [r["cached_tokens"] for r in results],
                    "errors": [r["error"] for r in results if r["error"]],
                }
            )
        ok = [r for r in all_results if r["status"] == 200 and r["error"] is None]
        n_429 = sum(1 for r in all_results if r["status"] == 429)
        cached_vals = [r["cached_tokens"] for r in ok if r["cached_tokens"] is not None]
        ttfts = [r["ttft_ms"] for r in ok if r["ttft_ms"] is not None]
        summary = {
            "stagger_ms": stagger_ms,
            "total_requests": len(all_results),
            "ok": len(ok),
            "count_429": n_429,
            "rate_429": round(n_429 / len(all_results), 4),
            "http_statuses": sorted(
                {r["status"] for r in all_results if r["status"] is not None}
            ),
            "p50_ttft_ms": r2(percentile(ttfts, 50)),
            "p95_ttft_ms": r2(percentile(ttfts, 95)),
            "cached_token_hits": sum(1 for c in cached_vals if c and c > 0),
            "total_cached_tokens": sum(cached_vals),
        }
        out[f"stagger_{stagger_ms}ms"] = {"summary": summary, "bursts": bursts}
        print(
            f"[probe4] stagger={stagger_ms}ms 429s={n_429}/{len(all_results)} "
            f"p50={summary['p50_ttft_ms']}ms cached_hits={summary['cached_token_hits']} "
            f"cached_tokens={summary['total_cached_tokens']}",
            flush=True,
        )
    return out


async def run_probe5(client: httpx.AsyncClient, model: str) -> dict[str, Any]:
    """Probe 5: cancel 5 SSE streams after 15 content chunks, then verify pool health."""
    messages = build_text_messages(
        "You are a concise writer.",
        "Write a 300-word description of a macOS desktop with a menu bar, dock, and windows.",
    )
    cancels = []
    for i in range(N_SAMPLES):
        r = await stream_chat(
            client,
            model,
            messages,
            max_tokens=256,
            temperature=0.7,
            cancel_after_content_chunks=15,
        )
        cancels.append(
            {
                "i": i,
                "status": r["status"],
                "content_chunks_before_cancel": r["content_chunks"],
                "cancelled": r["cancelled"],
                "elapsed_ms": r["total_ms"],
                "error": r["error"],
            }
        )
    health = await stream_chat(
        client,
        model,
        build_text_messages("Reply with one word.", "Say OK."),
        max_tokens=8,
    )
    summary = {
        "cancels_attempted": len(cancels),
        "cancels_clean": sum(
            1 for c in cancels if c["status"] == 200 and c["cancelled"] and not c["error"]
        ),
        "pool_healthy": health["status"] == 200 and health["error"] is None,
        "post_cancel_status": health["status"],
        "post_cancel_ttft_ms": health["ttft_ms"],
        "post_cancel_text": health["text"][:100],
    }
    print(
        f"[probe5] clean_cancels={summary['cancels_clean']}/{len(cancels)} "
        f"post_cancel_status={health['status']}",
        flush=True,
    )
    return {"summary": summary, "cancels": cancels}


def run_probe6() -> dict[str, Any]:
    """Probe 6: local tooling checks (Pillow JPEG, swiftc, local ASR)."""
    img = render_ui_image()
    times = []
    size_bytes = 0
    for _ in range(10):
        t0 = time.perf_counter()
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=70)
        times.append((time.perf_counter() - t0) * 1000)
        size_bytes = len(buf.getvalue())

    swiftc_info: dict[str, Any] = {"available": False, "version": None}
    swiftc = shutil.which("swiftc")
    if swiftc:
        try:
            proc = subprocess.run(
                [swiftc, "--version"], capture_output=True, text=True, timeout=20
            )
            swiftc_info = {
                "available": proc.returncode == 0,
                "path": swiftc,
                "version": (proc.stdout or proc.stderr).strip().splitlines()[0]
                if (proc.stdout or proc.stderr).strip()
                else None,
            }
        except Exception as exc:  # noqa: BLE001
            swiftc_info["error"] = str(exc)

    parakeet_installed = (
        importlib.util.find_spec("parakeet_mlx") is not None
        or shutil.which("parakeet-mlx") is not None
    )
    whisper_paths = list(
        dict.fromkeys(
            p
            for p in (
                shutil.which("whisper-cli"),
                shutil.which("whisper-cpp"),
                shutil.which("whisper"),
                "/opt/homebrew/bin/whisper-cli",
                "/usr/local/bin/whisper-cli",
            )
            if p
        )
    )
    whisper_installed = bool(whisper_paths)

    if parakeet_installed:
        recommendation = "parakeet-mlx"
    elif whisper_installed:
        recommendation = "whisper.cpp"
    else:
        recommendation = "install_whisper_cpp"

    return {
        "pillow_jpeg_1280x800_q70": {
            "p50_encode_ms": r2(percentile(times, 50)),
            "p95_encode_ms": r2(percentile(times, 95)),
            "bytes": size_bytes,
        },
        "swiftc": swiftc_info,
        "asr": {
            "parakeet_mlx_installed": parakeet_installed,
            "whisper_cpp_installed": whisper_installed,
            "whisper_paths": whisper_paths,
            "recommendation": recommendation,
        },
    }


def inspect_nexus_models() -> dict[str, Any]:
    """Query `nexus model list --json` if available; return live IDs + pricing."""
    info: dict[str, Any] = {"available": False, "models": {}, "error": None}
    nexus = shutil.which("nexus")
    if not nexus:
        info["error"] = "nexus CLI not found"
        return info
    try:
        proc = subprocess.run(
            [nexus, "model", "list", "--json"], capture_output=True, text=True, timeout=30
        )
        if proc.returncode != 0:
            info["error"] = (proc.stderr or proc.stdout)[:300]
            return info
        data = json.loads(proc.stdout)
        models = data.get("models", []) if isinstance(data, dict) else []
        info["available"] = True
        info["count"] = len(models)
        info["models"] = {
            m["id"]: {
                "vision": m.get("vision"),
                "pricing": m.get("pricing"),
            }
            for m in models
            if isinstance(m, dict) and "id" in m
        }
    except Exception as exc:  # noqa: BLE001
        info["error"] = f"{type(exc).__name__}: {exc}"
    return info


def pick_models(nexus_info: dict[str, Any]) -> dict[str, str | None]:
    live = nexus_info.get("models", {})
    if not live:
        return {
            "ultrafast_1214": ULTRAFAST_1214,
            "ultrafast_1017": None,
            "standard": STANDARD_1214,
            "kimi": KIMI_ULTRAFAST,
            "glm_vlm": GLM_FLASH,
        }
    return {
        "ultrafast_1214": ULTRAFAST_1214 if ULTRAFAST_1214 in live else None,
        "ultrafast_1017": ULTRAFAST_1017 if ULTRAFAST_1017 in live else None,
        "standard": (
            STANDARD_1214
            if STANDARD_1214 in live
            else (STANDARD_FALLBACK if STANDARD_FALLBACK in live else None)
        ),
        "kimi": KIMI_ULTRAFAST if KIMI_ULTRAFAST in live else None,
        "glm_vlm": (
            GLM_FLASH
            if GLM_FLASH in live
            else (GLM_FLASH_LATEST if GLM_FLASH_LATEST in live else None)
        ),
    }


def compute_decisions(
    probe1: dict[str, Any],
    probe2: dict[str, Any],
    probe4: dict[str, Any],
    models: dict[str, str | None],
) -> dict[str, Any]:
    # --- Primary ultra-fast model ---
    candidates = [m for m in (models.get("ultrafast_1214"), models.get("ultrafast_1017")) if m]
    best_model: str | None = None
    best_ttft: float | None = None
    for m in candidates:
        s = probe1.get(m, {}).get("summary", {})
        if s.get("vision_accepted") and s.get("p50_ttft_ms") is not None:
            if best_ttft is None or s["p50_ttft_ms"] < best_ttft:
                best_ttft = s["p50_ttft_ms"]
                best_model = m
    if best_model is None:
        best_model = candidates[0] if candidates else ULTRAFAST_1214

    primary_summary = probe1.get(best_model, {}).get("summary", {})
    vision_ok = bool(primary_summary.get("vision_accepted"))
    p50 = primary_summary.get("p50_ttft_ms")
    single_stage = vision_ok and p50 is not None and p50 < 550
    vision_mode = "single_stage" if single_stage else "two_stage_glm_vlm"

    # --- Wire mode ---
    ung = probe2.get("unguided", {}).get("summary", {})
    gram = probe2.get("grammar", {}).get("summary", {})
    js = probe2.get("json_schema", {}).get("summary", {})

    def _accepted_and_valid(s: dict[str, Any]) -> bool:
        return bool(s) and s.get("ok", 0) > 0 and s.get("parse_valid_rate", 0) >= 1.0

    unguided_tps = (ung.get("throughput") or {}).get("decode_tps_p50_measurable")
    unguided_ttft = ung.get("p50_ttft_ms")
    grammar_tps = (gram.get("throughput") or {}).get("decode_tps_p50_measurable")
    grammar_ttft = gram.get("p50_ttft_ms")
    tps_ok = False
    if unguided_tps and grammar_tps is not None:
        tps_ok = grammar_tps >= 0.70 * unguided_tps
    elif unguided_tps is None and grammar_tps is not None:
        tps_ok = True  # unguided had no usable decode baseline
    ttft_ok = False
    if grammar_ttft is not None and unguided_ttft is not None:
        ttft_ok = (grammar_ttft - unguided_ttft) < 100
    elif grammar_ttft is not None and unguided_ttft is None:
        ttft_ok = True
    if _accepted_and_valid(gram) and tps_ok and ttft_ok:
        wire_mode = "grammar"
    elif _accepted_and_valid(js):
        wire_mode = "json_schema"
    else:
        wire_mode = "unguided_validated"

    # --- Fan-out stagger ---
    c0 = probe4.get("stagger_0ms", {}).get("summary", {})
    c25 = probe4.get("stagger_25ms", {}).get("summary", {})
    stagger = 0
    if c25 and c0:
        if (c25.get("total_cached_tokens", 0) or 0) > (c0.get("total_cached_tokens", 0) or 0):
            stagger = 25
        elif (c25.get("total_cached_tokens", 0) or 0) == (
            c0.get("total_cached_tokens", 0) or 0
        ) and (c25.get("cached_token_hits", 0) or 0) > (c0.get("cached_token_hits", 0) or 0):
            stagger = 25

    kimi = models.get("kimi")
    kimi_summary = probe1.get(kimi, {}).get("summary", {}) if kimi else {}
    kimi_available = bool(kimi_summary.get("ok", 0) > 0)

    return {
        "primary_ultrafast_model": best_model,
        "standard_baseline_model": models.get("standard") or STANDARD_1214,
        "vision_mode": vision_mode,
        "wire_mode": wire_mode,
        "fanout_stagger_ms": stagger,
        "kimi_available": kimi_available,
    }


async def main() -> int:
    if not os.environ.get("FIREWORKS_API_KEY"):
        print("ERROR: FIREWORKS_API_KEY is not set", file=sys.stderr)
        return 1

    print("Inspecting `nexus model list --json` ...", flush=True)
    nexus_info = inspect_nexus_models()
    models = pick_models(nexus_info)
    print(f"Resolved models: {models}", flush=True)

    data_url = jpeg_data_url(render_ui_image())
    probe1_models = [
        m
        for m in (
            models.get("ultrafast_1214"),
            models.get("ultrafast_1017"),
            models.get("standard"),
            models.get("kimi"),
            models.get("glm_vlm"),
            AUTO_MODEL,
        )
        if m
    ]

    timeout = httpx.Timeout(connect=10.0, read=60.0, write=10.0, pool=10.0)
    limits = httpx.Limits(max_connections=16, max_keepalive_connections=16)
    async with httpx.AsyncClient(http2=True, timeout=timeout, limits=limits) as client:
        print("Running probe 1 (vision matrix) ...", flush=True)
        probe1 = await run_probe1(client, data_url, probe1_models)

        # Pick the winning ultra-fast model from probe 1 before probes 2-5.
        p1_decisions = compute_decisions(probe1, {}, {}, models)
        winning = p1_decisions["primary_ultrafast_model"]
        print(f"Winning ultra-fast model: {winning}", flush=True)

        print("Running reasoning ablation (default vs reasoning_effort=none) ...", flush=True)
        reasoning_ablation = await run_reasoning_ablation(client, winning, data_url)

        print("Running probe 2 (constrained decoding) ...", flush=True)
        probe2 = await run_probe2(client, winning)

        print("Running probe 3 (prefix caching) ...", flush=True)
        probe3 = await run_probe3(client, winning)

        print("Running probe 4 (K=3 fan-out) ...", flush=True)
        probe4 = await run_probe4(client, winning)

        print("Running probe 5 (mid-stream cancel) ...", flush=True)
        probe5 = await run_probe5(client, winning)

    print("Running probe 6 (local tooling) ...", flush=True)
    probe6 = run_probe6()

    decisions = compute_decisions(probe1, probe2, probe4, models)

    # Attach live pricing for chosen models from nexus listing if available.
    live = nexus_info.get("models", {})
    pricing_snapshot = {
        m: live[m]["pricing"]
        for m in (
            decisions["primary_ultrafast_model"],
            decisions["standard_baseline_model"],
            models.get("kimi"),
            models.get("glm_vlm"),
        )
        if m and m in live
    }

    report: dict[str, Any] = {
        "generated_at": datetime.now(UTC).isoformat(),
        "endpoint": FIREWORKS_CHAT_URL,
        "spike_version": 1,
        "request_defaults": {
            "reasoning_effort": "none",
            "stream": True,
            "stream_options": {"include_usage": True},
            "temperature": 0.0,
            "ttft_definition": "ms from request start to first non-empty delta.content",
        },
        "nexus_models": {
            "available": nexus_info["available"],
            "count": nexus_info.get("count"),
            "error": nexus_info.get("error"),
            "resolved": models,
            "live_pricing": pricing_snapshot,
        },
        "probe1_vision_matrix": probe1,
        "probe1_reasoning_ablation": reasoning_ablation,
        "probe2_constrained": probe2,
        "probe3_prefix_cache": probe3,
        "probe4_fanout": probe4,
        "probe5_cancel": probe5,
        "probe6_local_tooling": probe6,
        "decisions": decisions,
    }
    REPORT_PATH.write_text(json.dumps(report, indent=2) + "\n")
    print(f"Wrote {REPORT_PATH}")
    print("Decisions:", json.dumps(decisions, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
