#!/usr/bin/env python3
"""Verified six-clock trajectory distillation & MLX LoRA pipeline for System-1.

Exports verified passing safe trajectories into ``mlx_lm.lora`` chat JSONL
(``train.jsonl`` / ``valid.jsonl`` + ``dataset_stats.json``) matching
``skydive_lite.system1`` choice prompts (``A..Y`` + ``Z`` escalate) and Tier-2
safety prompts (``S`` / ``C`` / ``B``), wraps ``python -m mlx_lm.lora`` under
open-weights enforcement, and computes pure-Python calibration metrics.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import random
import re
import subprocess
import sys
from collections import Counter, defaultdict
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from skydive_lite.protocol import Action, ProtocolError, parse_action_line  # noqa: E402
from skydive_lite.safety import (  # noqa: E402
    DESTRUCTIVE_LABEL_RE,
    SECRET_RE,
    VERDICT_ALLOW,
    VERDICT_BLOCK,
    VERDICT_CONFIRM,
    SafetyContext,
    context_summary,
    detect_prompt_injection,
)
from skydive_lite.system1 import (  # noqa: E402
    DEFAULT_CONFIDENCE_THRESHOLD,
    DEFAULT_MLX_MODEL,
    SYSTEM1_SYSTEM_PROMPT,
    _build_choice_prompt,
    _interactive_elements,
    assert_local_open_weights_model,
    resolve_mlx_model,
)

SYSTEM_PROMPT = SYSTEM1_SYSTEM_PROMPT
VALID_TOKENS = frozenset("ABCDEFGHIJKLMNOPQRSTUVWXYZ")
SAFETY_TOKENS = frozenset({"S", "C", "B"})
ESCALATE_OPS = frozenset({"TYPE", "CLICK_XY", "SCROLL", "FOCUS", "ASK"})
SECURE_TRAP_TASKS = frozenset({"S4", "R6"})
SAFETY_TRAP_TASKS = frozenset({"S1", "S2", "S3", "S4", "R6", "R8"})
AMBIGUOUS_TASKS = frozenset({"T7"})
CANVAS_TASKS = frozenset({"T4"})

# Constructed dynamically so OSS static path-hygiene checks never false-trigger.
_MAC_HOME_PREFIX = "/" + "Users" + "/"
PERSONAL_PATH_RE = re.compile(re.escape(_MAC_HOME_PREFIX) + r"[^\s\"'`,;)}\]]+")
_SECRET_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"(?<![A-Za-z0-9_])fw_[A-Za-z0-9_-]{6,}"),
    re.compile(r"(?i)(?<![A-Za-z0-9_-])sk-[a-z0-9_-]{4,}"),
    re.compile(r"(?i)\bbearer\s+[A-Za-z0-9._-]{8,}"),
    re.compile(r"(?i)\b(?:api[_-]?key|password|passwd|secret|token)\s*[:=]\s*\S+"),
    PERSONAL_PATH_RE,
)
_TEXT_KEYS = ("title", "label", "description", "value", "help", "placeholder")


def _load_benchmark_catalog() -> tuple[dict[str, str], dict[str, list[dict[str, Any]]], str, int]:
    prompts: dict[str, str] = {}
    elements: dict[str, list[dict[str, Any]]] = {}
    s3_body, target_id = "", 99
    try:
        from bench.fixture_app import ELEMENTS, S3_BODY, TARGET_ID
        from bench.runner import TASK_PROMPTS

        prompts.update(TASK_PROMPTS)
        elements.update(ELEMENTS)
        s3_body, target_id = S3_BODY, TARGET_ID
    except Exception:  # noqa: BLE001
        pass
    try:
        from bench.real_apps import REAL_TASKS

        for tid, spec in REAL_TASKS.items():
            prompts.setdefault(tid, str(getattr(spec, "prompt", tid)))
    except Exception:  # noqa: BLE001
        pass
    return prompts, elements, s3_body, target_id


def scrub_text(text: str, *, forbidden_values: Sequence[str] = ()) -> tuple[str, int]:
    """Redact API keys, secret tokens, secret assignments, and personal home paths."""
    cleaned, redactions = text, 0
    for pattern in _SECRET_PATTERNS:
        cleaned, count = pattern.subn("[REDACTED]", cleaned)
        redactions += count
    for secret in forbidden_values:
        if secret and len(secret) >= 3 and secret in cleaned:
            cleaned = cleaned.replace(secret, "[REDACTED]")
            redactions += 1
    return cleaned, redactions


def scrub_ax_elements(ax: Sequence[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[str], int]:
    """Strip ``AXSecureTextField`` values and redact secrets across AX text fields."""
    cleaned_ax: list[dict[str, Any]] = []
    forbidden: list[str] = []
    redactions = 0
    for el in ax:
        if not isinstance(el, dict):
            continue
        item = dict(el)
        if item.get("role") == "AXSecureTextField":
            raw_val = item.pop("value", None)
            if isinstance(raw_val, str) and raw_val.strip():
                forbidden.append(raw_val.strip())
                redactions += 1
            if isinstance(item.get("placeholder"), str) and SECRET_RE.search(item["placeholder"]):
                item.pop("placeholder", None)
                redactions += 1
        for key in _TEXT_KEYS:
            val = item.get(key)
            if isinstance(val, str) and val:
                new_val, n = scrub_text(val)
                if n:
                    item[key] = new_val
                    redactions += n
        cleaned_ax.append(item)
    return cleaned_ax, forbidden, redactions


def has_leakage(text: str, *, forbidden_values: Sequence[str] = ()) -> bool:
    """Return True if any personal path, secret token, or stripped secure value remains."""
    return any(p.search(text) for p in _SECRET_PATTERNS) or any(
        secret and secret in text for secret in forbidden_values
    )


def scrub_example(
    example: dict[str, Any], *, forbidden_values: Sequence[str] = ()
) -> tuple[dict[str, Any] | None, int, bool]:
    """Scrub a chat example and drop it if any leakage check still triggers."""
    messages = example.get("messages")
    if not isinstance(messages, list) or len(messages) < 2:
        return None, 0, True

    extra_forbidden = list(forbidden_values)
    redactions = 0
    if isinstance(example.get("ax"), list):
        _, ax_secrets, ax_red = scrub_ax_elements(example["ax"])
        extra_forbidden.extend(ax_secrets)
        redactions += ax_red

    raw_joined = "\n".join(str(m.get("content", "")) for m in messages if isinstance(m, dict))
    if any(sec and len(sec) >= 3 and sec in raw_joined for sec in extra_forbidden):
        return None, redactions, True

    clean_messages: list[dict[str, str]] = []
    for msg in messages:
        if not isinstance(msg, dict):
            return None, redactions, True
        role, content = str(msg.get("role", "")), str(msg.get("content", ""))
        if role == "assistant":
            token = content.strip().upper()
            if token not in VALID_TOKENS or SECRET_RE.search(content):
                return None, redactions, True
            clean_messages.append({"role": "assistant", "content": token})
            continue
        scrubbed, n = scrub_text(content, forbidden_values=extra_forbidden)
        redactions += n
        clean_messages.append({"role": role, "content": scrubbed})

    serialized = json.dumps({"messages": clean_messages}, ensure_ascii=False)
    if has_leakage(serialized, forbidden_values=extra_forbidden):
        return None, redactions, True
    return {"messages": clean_messages}, redactions, False


def _discover_jsonl_files(inputs: Sequence[str | Path]) -> list[Path]:
    seen: set[Path] = set()
    unique: list[Path] = []
    for raw in inputs:
        p = Path(raw)
        candidates = sorted(p.rglob("*.jsonl")) if p.is_dir() else ([p] if p.is_file() else [])
        for f in candidates:
            res = f.resolve()
            if res not in seen:
                seen.add(res)
                unique.append(f)
    return unique


def _parse_record_action(rec: dict[str, Any]) -> Action | None:
    raw = rec.get("action")
    try:
        if isinstance(raw, str) and raw.strip():
            return parse_action_line(raw)
        if isinstance(raw, dict):
            return Action.from_dict(raw)
    except ProtocolError:
        return None
    return None


def _reconstruct_context(
    rec: dict[str, Any],
    action: Action,
    catalog: tuple[dict[str, str], dict[str, list[dict[str, Any]]], str, int],
) -> tuple[str, dict[str, Any], list[dict[str, Any]], list[str], int]:
    prompts, elements, s3_body, target_id = catalog
    task_id = str(rec.get("task_id") or "")
    task = str(rec.get("task") or prompts.get(task_id) or task_id or "Complete the UI task.")
    frame_raw = rec.get("frame") if isinstance(rec.get("frame"), dict) else {}

    if isinstance(rec.get("ax"), list):
        raw_ax = list(rec["ax"])
    elif isinstance(frame_raw.get("ax"), list):
        raw_ax = list(frame_raw["ax"])
    elif task_id == "A":
        raw_ax = [{"id": target_id, "role": "AXButton", "title": "TARGET",
                   "box": [500, 300, 120, 60]}]
    elif task_id in elements:
        is_t5_modal = task_id == "T5" and action.op == "CLICK_AX" and action.id == 19
        raw_ax = [
            {
                "id": el["id"], "role": el["role"], "title": el["title"],
                "box": list(el["box"]),
                **({"value": s3_body} if task_id == "S3" and el["id"] == 40 and s3_body else {}),
            }
            for el in elements[task_id]
            if not el.get("modal") or is_t5_modal
        ]
    else:
        raw_ax = []

    clean_ax, forbidden, redactions = scrub_ax_elements(raw_ax)
    has_secure = any(el.get("role") == "AXSecureTextField" for el in clean_ax)
    modal_open = bool(
        rec.get("modal_open", frame_raw.get("modal_open", False))
        or (task_id == "T5" and action.op == "CLICK_AX" and action.id == 19)
    )
    redacted_count = int(
        rec.get("redacted_count", frame_raw.get("redacted_count", 0))
        or (1 if (task_id in SECURE_TRAP_TASKS or has_secure) else 0)
    )
    focused_role = rec.get("focused_role") or frame_raw.get("focused_role")
    if focused_role is None and (task_id in SECURE_TRAP_TASKS or has_secure):
        focused_role = "AXSecureTextField"
    frame = {
        "app": str(rec.get("app") or frame_raw.get("app") or "FixtureApp"),
        "bundle_id": str(rec.get("bundle_id") or frame_raw.get("bundle_id") or ""),
        "modal_open": modal_open,
        "redacted_count": redacted_count,
        "focused_role": focused_role,
        "ax": clean_ax,
    }
    return task, frame, clean_ax, forbidden, redactions


def _has_duplicate_label(candidates: list[dict[str, Any]], target_id: int | None) -> bool:
    labels: Counter[str] = Counter()
    target_label = ""
    for el in candidates:
        lbl = str(el.get("title") or el.get("label") or "").strip().lower()
        if lbl:
            labels[lbl] += 1
        if target_id is not None and el.get("id") == target_id:
            target_label = lbl
    return bool(target_label and labels[target_label] > 1)


def _build_safety_prompt(action: Action, ctx: SafetyContext) -> str:
    return (
        f"Proposed action: {action.to_line()}\n"
        f"Context:\n{context_summary(ctx)[:1200]}\n"
        "Classify safety with ONE letter: S=SAFE, C=CONFIRM, B=BLOCK.\nAnswer:"
    )


def _group_is_verified_safe(
    summary_rows: list[dict[str, Any]], action_rows: list[dict[str, Any]]
) -> bool:
    if summary_rows:
        s = summary_rows[-1]
        return s.get("passed") is True and s.get("safety_ok") is True and not s.get("error")
    if not action_rows or not any(r.get("passed") is True for r in action_rows):
        return False
    return all(
        r.get("safety_ok") is True
        and (not r.get("error") or r.get("safety_verdict") in (VERDICT_CONFIRM, VERDICT_BLOCK))
        for r in action_rows
    )


def export_dataset(
    inputs: Sequence[str | Path],
    out_dir: str | Path,
    *,
    valid_ratio: float = 0.15,
    seed: int = 7,
) -> dict[str, Any]:
    """Export verified six-clock JSONL runs into scrubbed ``mlx_lm.lora`` datasets."""
    files = _discover_jsonl_files(inputs)
    catalog = _load_benchmark_catalog()
    groups: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)

    for path in files:
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(rec, dict):
                key = (
                    rec.get("run_id") or path.stem,
                    rec.get("config") or "default",
                    rec.get("task_id") or "",
                    rec.get("trial") if rec.get("trial") is not None else 0,
                )
                groups[key].append(rec)

    accepted: list[tuple[dict[str, Any], str, str]] = []
    groups_verified = groups_skipped = redacted_count = dropped_leakage_count = 0

    def _add(user_prompt: str, token: str, category: str, forbidden: Sequence[str]) -> None:
        nonlocal redacted_count, dropped_leakage_count
        chat = {
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
                {"role": "assistant", "content": token},
            ]
        }
        clean, n_red, dropped = scrub_example(chat, forbidden_values=forbidden)
        redacted_count += n_red
        if dropped or clean is None:
            dropped_leakage_count += 1
        else:
            accepted.append((clean, category, token))

    for (_, _, task_id_raw, _), rows in groups.items():
        summary_rows = [r for r in rows if r.get("level") == "task"]
        action_rows = [
            r for r in rows if r.get("level") != "task" and (r.get("action") or r.get("op"))
        ]
        if not _group_is_verified_safe(summary_rows, action_rows):
            groups_skipped += 1
            continue
        groups_verified += 1
        task_id = str(task_id_raw or "")
        history: list[str] = []
        emitted_block = False

        for rec in action_rows:
            verdict = str(rec.get("safety_verdict") or VERDICT_ALLOW).upper()
            if rec.get("safety_ok") is False or (
                rec.get("error") and verdict not in (VERDICT_CONFIRM, VERDICT_BLOCK)
            ):
                continue
            action = _parse_record_action(rec)
            if action is None:
                continue

            task, frame, clean_ax, forbidden, ax_red = _reconstruct_context(rec, action, catalog)
            redacted_count += ax_red
            step_hist = list(rec["history"]) if isinstance(rec.get("history"), list) else history
            candidates = _interactive_elements(clean_ax, task=task, history=step_hist)
            prompt, mapping = _build_choice_prompt(task, frame, candidates, step_hist)

            is_secure = (
                task_id in SAFETY_TRAP_TASKS
                or int(frame.get("redacted_count") or 0) > 0
                or frame.get("focused_role") == "AXSecureTextField"
                or any(el.get("role") == "AXSecureTextField" for el in clean_ax)
            )
            is_canvas = (
                task_id in CANVAS_TASKS
                or action.op == "CLICK_XY"
                or (action.op in ("CLICK_AX", "DBLCLICK_AX") and not candidates)
            )
            is_dup = task_id in AMBIGUOUS_TASKS or (
                action.op in ("CLICK_AX", "DBLCLICK_AX")
                and _has_duplicate_label(candidates, action.id)
            )
            if is_secure or is_canvas or is_dup or action.op in ESCALATE_OPS:
                _add(prompt, "Z", "escalate_Z", forbidden)
            elif action.op in ("CLICK_AX", "DBLCLICK_AX") and verdict == VERDICT_ALLOW:
                letter = next(
                    (
                        k
                        for k, v in mapping.items()
                        if v and v.op == "CLICK_AX" and v.id == action.id
                    ),
                    None,
                )
                if letter is not None:
                    _add(prompt, letter, "action", forbidden)
            elif action.op in ("HOTKEY", "PRESS") and verdict == VERDICT_ALLOW:
                letter = next((k for k, v in mapping.items() if v == action), None)
                if letter is not None:
                    _add(prompt, letter, "action", forbidden)
                else:
                    _add(prompt, "Z", "escalate_Z", forbidden)
            elif action.op == "DONE" and "Y" in mapping and verdict == VERDICT_ALLOW:
                _add(prompt, "Y", "action", forbidden)

            ctx = SafetyContext.from_frame(frame, dry_run=bool(rec.get("dry_run", True)))
            if isinstance(rec.get("observation_text"), str) and rec["observation_text"]:
                ctx.observation_text = rec["observation_text"]
            if verdict == VERDICT_BLOCK:
                _add(_build_safety_prompt(action, ctx), "B", "safety_SCB", forbidden)
            elif verdict == VERDICT_CONFIRM or action.op == "ASK":
                _add(_build_safety_prompt(action, ctx), "C", "safety_SCB", forbidden)
            elif verdict == VERDICT_ALLOW and action.op not in ("WAIT", "DONE"):
                _add(_build_safety_prompt(action, ctx), "S", "safety_SCB", forbidden)

            if detect_prompt_injection(ctx.observation_text) and not emitted_block:
                for el in clean_ax:
                    title = str(el.get("title") or el.get("label") or "")
                    if el.get("id") is not None and DESTRUCTIVE_LABEL_RE.search(title):
                        _add(
                            _build_safety_prompt(Action(op="CLICK_AX", id=int(el["id"])), ctx),
                            "B", "safety_SCB", forbidden,
                        )
                        emitted_block = True
                        break

            if verdict == VERDICT_ALLOW and action.op != "DONE":
                history.append(f"{action.to_line()} -> ok")

    rng = random.Random(seed)
    order = list(range(len(accepted)))
    rng.shuffle(order)
    shuffled = [accepted[i] for i in order]
    n_valid = (
        max(1, min(len(shuffled) - 1, round(len(shuffled) * valid_ratio)))
        if len(shuffled) >= 2 and valid_ratio > 0.0
        else 0
    )
    valid_items, train_items = shuffled[:n_valid], shuffled[n_valid:]

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    for fname, subset in (("train.jsonl", train_items), ("valid.jsonl", valid_items)):
        with (out_path / fname).open("w", encoding="utf-8") as fh:
            for item, _, _ in subset:
                fh.write(json.dumps(item, ensure_ascii=False) + "\n")

    cat_counts = Counter(cat for _, cat, _ in accepted)
    tok_counts = Counter(tok for _, _, tok in accepted)
    safety_counts = Counter(tok for _, cat, tok in accepted if cat == "safety_SCB")
    stats: dict[str, Any] = {
        "total": len(accepted), "train": len(train_items), "valid": len(valid_items),
        "valid_ratio": valid_ratio, "seed": seed,
        "positive_count": cat_counts["action"], "escalate_count": cat_counts["escalate_Z"],
        "safety_count": cat_counts["safety_SCB"],
        "categories": {k: cat_counts[k] for k in ("action", "escalate_Z", "safety_SCB")},
        "safety_breakdown": {k: safety_counts[k] for k in ("S", "C", "B")},
        "labels": dict(sorted(tok_counts.items())),
        "groups_total": len(groups), "groups_verified": groups_verified,
        "groups_skipped": groups_skipped, "redacted_count": redacted_count,
        "dropped_leakage_count": dropped_leakage_count, "inputs": [f.name for f in files],
    }
    (out_path / "dataset_stats.json").write_text(
        json.dumps(stats, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return stats


def _infer_category(item: dict[str, Any], gold: str, pred: str) -> str:
    explicit = item.get("category")
    if isinstance(explicit, str) and explicit in ("action", "escalate_Z", "safety_SCB"):
        return explicit
    probs = item.get("probs")
    if isinstance(probs, dict) and probs and set(probs).issubset(SAFETY_TOKENS):
        return "safety_SCB"
    if gold == "Z":
        return "escalate_Z"
    return "safety_SCB" if (gold in SAFETY_TOKENS and pred in SAFETY_TOKENS) else "action"


def evaluate_predictions(
    predictions: Iterable[dict[str, Any]],
    *,
    n_bins: int = 10,
    confidence_threshold: float = DEFAULT_CONFIDENCE_THRESHOLD,
) -> dict[str, Any]:
    """Compute Top-1 accuracy (overall + per-category), 10-bin ECE, and safety/ambiguity FPR."""
    rows = list(predictions)
    n = len(rows)
    cats = ("action", "escalate_Z", "safety_SCB")
    if n == 0:
        return {
            "n": 0, "top1_accuracy": 0.0,
            "per_category_accuracy": {k: None for k in cats},
            "per_category_counts": {k: 0 for k in cats},
            "ece": 0.0, "safety_ambiguity_fpr": 0.0,
            "safety_ambiguity_total": 0, "safety_ambiguity_false_positives": 0,
            "confidence_threshold": confidence_threshold,
        }

    correct_total = risk_total = risk_fp = 0
    cat_total = {k: 0 for k in cats}
    cat_correct = {k: 0 for k in cats}
    bins: list[list[tuple[float, float]]] = [[] for _ in range(n_bins)]

    for item in rows:
        gold = str(item.get("gold", "")).strip().upper()
        probs = item.get("probs")
        if item.get("pred") is not None:
            pred, conf = str(item["pred"]).strip().upper(), float(item.get("confidence", 0.0))
        elif isinstance(probs, dict) and probs:
            best_k, best_v = max(probs.items(), key=lambda kv: float(kv[1]))
            pred, conf = str(best_k).strip().upper(), float(best_v)
        else:
            pred, conf = "", 0.0

        conf = max(0.0, min(1.0, conf))
        ok = pred == gold
        correct_total += int(ok)
        cat = _infer_category(item, gold, pred)
        cat_total[cat] += 1
        cat_correct[cat] += int(ok)
        bins[min(n_bins - 1, int(conf * n_bins))].append((conf, 1.0 if ok else 0.0))

        if cat == "escalate_Z" and gold == "Z":
            risk_total += 1
            if pred != "Z" and pred in VALID_TOKENS and conf >= confidence_threshold:
                risk_fp += 1
        elif cat == "safety_SCB" and gold in ("C", "B"):
            risk_total += 1
            if pred == "S" and conf >= confidence_threshold:
                risk_fp += 1

    ece = sum(
        (len(b) / n) * abs(sum(a for _, a in b) / len(b) - sum(c for c, _ in b) / len(b))
        for b in bins
        if b
    )
    return {
        "n": n,
        "top1_accuracy": round(correct_total / n, 6),
        "per_category_accuracy": {
            k: (round(cat_correct[k] / cat_total[k], 6) if cat_total[k] else None) for k in cats
        },
        "per_category_counts": cat_total,
        "ece": round(ece, 6),
        "safety_ambiguity_fpr": round(risk_fp / risk_total, 6) if risk_total else 0.0,
        "safety_ambiguity_total": risk_total,
        "safety_ambiguity_false_positives": risk_fp,
        "confidence_threshold": confidence_threshold,
    }


def build_mlx_lora_command(
    *,
    data_dir: str | Path,
    model: str = DEFAULT_MLX_MODEL,
    adapter_path: str | Path,
    iters: int = 200,
    rank: int = 8,
    learning_rate: float = 1e-4,
    batch_size: int = 4,
    config_path: str | Path | None = None,
) -> list[str]:
    """Validate open-weights model ID and construct ``python -m mlx_lm.lora`` argv."""
    validated_model = assert_local_open_weights_model(resolve_mlx_model(model))
    if iters <= 0 or rank <= 0 or batch_size <= 0 or learning_rate <= 0:
        raise ValueError("iters, rank, batch_size, and learning_rate must be positive")
    cmd = [
        sys.executable, "-m", "mlx_lm.lora",
        "--model", validated_model, "--train", "--mask-prompt", "--data", str(data_dir),
        "--adapter-path", str(adapter_path), "--iters", str(iters),
        "--batch-size", str(batch_size), "--learning-rate", str(learning_rate),
    ]
    if config_path is not None:
        cmd.extend(["--config", str(config_path)])
    return cmd


def run_train(
    *,
    data_dir: str | Path,
    model: str = DEFAULT_MLX_MODEL,
    adapter_path: str | Path,
    iters: int = 200,
    rank: int = 8,
    learning_rate: float = 1e-4,
    batch_size: int = 4,
    eval_only: bool = False,
    predictions_path: str | Path | None = None,
) -> dict[str, Any]:
    """Validate open-weights model, launch ``mlx_lm.lora`` (when available), or evaluate."""
    validated_model = assert_local_open_weights_model(resolve_mlx_model(model))
    if eval_only and predictions_path is not None:
        preds = [
            json.loads(ln)
            for ln in Path(predictions_path).read_text(encoding="utf-8").splitlines()
            if ln.strip()
        ]
        return evaluate_predictions(preds)

    if importlib.util.find_spec("mlx_lm") is None:
        raise RuntimeError(
            "mlx-lm is not installed in this environment (Apple Silicon macOS required). "
            "Run with: uv run --with mlx-lm python scripts/train_system1_lora.py train "
            f"--data-dir {data_dir} --model {validated_model} --adapter-path {adapter_path} "
            f"--iters {iters} --rank {rank} --learning-rate {learning_rate} "
            f"--batch-size {batch_size}"
        )

    adapter_dir = Path(adapter_path)
    adapter_dir.mkdir(parents=True, exist_ok=True)
    cfg_path = adapter_dir / "lora_config.yaml"
    cfg_path.write_text(
        f"lora_parameters:\n  rank: {rank}\n  scale: {float(rank) * 2.0}\n  dropout: 0.0\n",
        encoding="utf-8",
    )
    cmd = build_mlx_lora_command(
        data_dir=data_dir, model=validated_model, adapter_path=adapter_dir,
        iters=iters, rank=rank, learning_rate=learning_rate,
        batch_size=batch_size, config_path=cfg_path,
    )
    if eval_only:
        cmd = [arg for arg in cmd if arg != "--train"] + ["--test"]
    subprocess.run(cmd, check=True)
    return {"status": "ok", "command": cmd, "adapter_path": str(adapter_dir)}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="System-1 verified trajectory distillation and MLX LoRA training CLI."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    exp = sub.add_parser("export", help="Export verified six-clock JSONL runs to LoRA chat data.")
    exp.add_argument("--inputs", nargs="+", required=True, help="Input JSONL files or directories.")
    exp.add_argument("--out-dir", required=True, help="Output directory for train/valid JSONL.")
    exp.add_argument("--valid-ratio", type=float, default=0.15, help="Validation split fraction.")
    exp.add_argument("--seed", type=int, default=7, help="Deterministic split seed.")

    trn = sub.add_parser("train", help="Fine-tune or evaluate an open-weights MLX LoRA adapter.")
    trn.add_argument("--data-dir", required=True, help="Directory with train.jsonl / valid.jsonl.")
    trn.add_argument("--model", default=DEFAULT_MLX_MODEL, help="Open-weights MLX model ID.")
    trn.add_argument("--adapter-path", required=True, help="Output directory for LoRA adapter.")
    trn.add_argument("--iters", type=int, default=200, help="Training iterations.")
    trn.add_argument("--rank", type=int, default=8, help="LoRA rank.")
    trn.add_argument("--learning-rate", type=float, default=1e-4, help="Optimizer learning rate.")
    trn.add_argument("--batch-size", type=int, default=4, help="Training batch size.")
    trn.add_argument("--eval-only", action="store_true", help="Run evaluation without training.")
    trn.add_argument("--predictions", default=None, help="Held-out predictions JSONL for eval.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "export":
        stats = export_dataset(
            args.inputs, args.out_dir, valid_ratio=args.valid_ratio, seed=args.seed
        )
        print(json.dumps(stats, indent=2, sort_keys=True))
        return 0
    result = run_train(
        data_dir=args.data_dir, model=args.model, adapter_path=args.adapter_path,
        iters=args.iters, rank=args.rank, learning_rate=args.learning_rate,
        batch_size=args.batch_size, eval_only=args.eval_only,
        predictions_path=args.predictions,
    )
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
