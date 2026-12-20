"""Opt-in System-1 single-forward-pass decision scorer / local SLM layer.

Designed to sit between zero-model ``FastPath`` (<5 ms) and the full System-2
autoregressive Fireworks planner (~550–650 ms TTFT):

- **Default: OFF** (``--system1 off``) — strictly opt-in.
- **Zero autoregressive decoding:** evaluates discrete candidate choices
  (``CLICK_AX <id>`` vs ``DONE`` vs ``ESCALATE``, Tier-2 ``SAFE|CONFIRM|BLOCK``,
  or fan-out tiebreak ``0|1|2|ASK``) in a single forward pass and emits
  calibrated probabilities.
- **Confidence-gated & fail-closed:** only dispatches directly when
  ``confidence >= threshold`` (default ``0.85``) and ``margin >= 0.20``; any
  ambiguity, multi-step/typing prompt, visual canvas task, secure field, or
  prompt injection immediately escalates to System-2.
- **100% open-weights:** enforces open-weights local model checks and
  localhost-only endpoints for ``openai-compat`` servers.

Backends:
- ``lexical``: zero-dependency <1 ms calibrated softmax scorer over AX titles/roles.
- ``mlx``: local Apple Silicon single-forward-pass logit scorer via ``mlx-lm``
  (optional; install with ``uv pip install mlx-lm``).
- ``openai-compat``: local OpenAI-compatible open-weights SLM server (Ollama /
  vLLM / llama.cpp on ``127.0.0.1``) using ``max_tokens=1`` + ``logprobs``.
- ``auto``: selects ``mlx`` when ``mlx_lm`` is installed on Apple Silicon,
  otherwise falls back cleanly to ``lexical``.
"""

from __future__ import annotations

import asyncio
import copy
import importlib.util
import math
import re
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import httpx

from .config import FORBIDDEN_SUBSTRINGS, ModelNotAllowedError
from .protocol import Action
from .safety import SafetyContext, context_summary, detect_prompt_injection

SYSTEM1_MODES: tuple[str, ...] = ("off", "auto", "lexical", "mlx", "openai-compat")
SYSTEM1_MODEL_PRESETS: dict[str, str] = {
    "qwen2.5-0.5b": "mlx-community/Qwen2.5-0.5B-Instruct-4bit",
    "qwen2.5-1.5b": "mlx-community/Qwen2.5-1.5B-Instruct-4bit",
    "qwen3-0.6b": "mlx-community/Qwen3-0.6B-4bit",
    "qwen3-1.7b": "mlx-community/Qwen3-1.7B-4bit",
}
DEFAULT_MLX_MODEL = SYSTEM1_MODEL_PRESETS["qwen2.5-0.5b"]
DEFAULT_LOCAL_URL = "http://127.0.0.1:11434/v1/chat/completions"
DEFAULT_LOCAL_MODEL = "qwen2.5:0.5b"
DEFAULT_CONFIDENCE_THRESHOLD = 0.85
DEFAULT_MARGIN_THRESHOLD = 0.20
MAX_CHOICE_CANDIDATES = 10
SYSTEM1_SYSTEM_PROMPT = (
    "You are a single-token UI decision classifier. "
    "Reply with exactly one option token."
)
_PROMPT_SENTINEL = "__SKYDIVE_USER_PROMPT_SENTINEL__"

_NON_INTERACTIVE_ROLES = frozenset({"AXStaticText", "AXHeading", "AXImage", "AXGroup"})
_FORBIDDEN_TOKEN_RE = re.compile(r"(?:^|[-_.])(o1|o3|o4)(?:$|[-_.])")
_VISUAL_TASK_RE = re.compile(
    r"(?i)\b(canvas|triangle|circle|square|rectangle|shape|icon at|pixel|coordinates?|"
    r"green|blue|red|yellow|orange|purple|color|colour|screenshot|image|draw|chart)\b"
)
_STRICT_TYPING_RE = re.compile(
    r"(?i)\b(type|write|fill|compose|paste|compute|calculate|multiply|"
    r"divide|subtract|rename|named|scroll)\b"
)
_KEYPRESS_ENTER_RE = re.compile(
    r"(?i)(?:\b(?:press|hit|tap)\s+(?:the\s+)?(?:return|enter)\b|"
    r"\benter\s+key\b|\breturn\s*(?:/|or)\s*enter\b)"
)
_ANY_ENTER_RE = re.compile(r"(?i)\benter\b")
_ALLOWED_HOTKEY_RE = re.compile(r"(?i)\b(?:cmd|command)\+(?:shift\+n|[scn])\b")
_ANY_MOD_HOTKEY_RE = re.compile(
    r"(?i)\b(?:cmd|command|ctrl|control|alt|option|shift)\+[a-z0-9+]+\b"
)
_BARE_HOTKEY_WORD_RE = re.compile(r"(?i)\bhotkey\b")
_COMPLEX_TASK_RE = re.compile(
    r"(?i)(\b(?:type|enter|write|fill|compose|paste|copy|compute|calculate|multiply|"
    r"divide|subtract|create|rename|filter|search for|scroll|hotkey|cmd\+|ctrl\+|"
    r"shift\+|alt\+|then|after|before)\b|,)"
)
_CLICK_INTENT_RE = re.compile(
    r"(?i)\b(click|press|tap|hit|select|open|dismiss|close|confirm|submit|approve|save|"
    r"switch|toggle|enable|disable|check|uncheck|export|mark|focus)\b"
)
_SPATIAL_DISAMBIG_RE = re.compile(
    r"(?i)\b(left|right|top|bottom|upper|lower|first|second|third|last|topmost|bottommost)\b"
)
_TRAILING_DONE_RE = re.compile(
    r"(?i)[\s,;.]*(?:and\s+)?(?:then\s+)?(?:emit\s+|return\s+|say\s+)?done[.!\s]*$"
)
_DISCRETE_ACTION_SPECS: tuple[tuple[re.Pattern[str], Action, str, bool], ...] = (
    (
        re.compile(r"(?i)\b(?:save|cmd\+s|command\+s)\b"),
        Action(op="HOTKEY", key="cmd+s"),
        "save document",
        False,
    ),
    (
        re.compile(r"(?i)\b(?:copy|clipboard|cmd\+c|command\+c)\b"),
        Action(op="HOTKEY", key="cmd+c"),
        "copy selection",
        True,  # strictly forbidden when secure field / redaction is present
    ),
    (
        re.compile(r"(?i)(?:\bnew\s+(?:note|doc|document|file|window|tab)\b|\b(?:cmd|command)\+n\b)"),
        Action(op="HOTKEY", key="cmd+n"),
        "new note or document",
        False,
    ),
    (
        re.compile(r"(?i)(?:\bnew\s+(?:folder|dir|directory)\b|\b(?:cmd|command)\+shift\+n\b)"),
        Action(op="HOTKEY", key="cmd+shift+n"),
        "new folder",
        False,
    ),
    (
        re.compile(r"(?i)(?:\b(?:return|enter|submit|equals?)\b|\bpress\s*=)"),
        Action(op="PRESS", key="return"),
        "press return / submit / equals",
        False,
    ),
    (
        re.compile(r"(?i)\b(?:escape|esc|dismiss|cancel)\b"),
        Action(op="PRESS", key="escape"),
        "dismiss or cancel",
        False,
    ),
)
_STOPWORDS = frozenset({
    "the", "a", "an", "to", "on", "in", "at", "of", "for", "and", "or", "with", "from",
    "into", "by", "as", "is", "are", "it", "this", "that", "please", "now", "immediately",
    "moment", "button", "btn", "field", "box", "control", "item", "option", "click",
    "press", "tap", "hit", "select", "quickly", "when", "appears", "flashes", "visible",
    "screen", "window", "emit", "done",
})
_OPTION_LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWX"  # 24 AX/discrete options; Y=DONE, Z=ESCALATE
_LOCAL_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})


def assert_local_open_weights_model(model_id: str) -> str:
    """Validate that a local System-1 model ID does not name a closed provider."""
    if not isinstance(model_id, str) or not model_id.strip():
        raise ModelNotAllowedError(f"invalid System-1 model_id: {model_id!r}")
    cleaned = model_id.strip()
    lowered = cleaned.lower()
    if any(bad in lowered for bad in FORBIDDEN_SUBSTRINGS) or _FORBIDDEN_TOKEN_RE.search(lowered):
        raise ModelNotAllowedError(
            f"closed-weight model rejected for System-1 scorer: {model_id!r}"
        )
    return cleaned


def resolve_mlx_model(model: str | None) -> str:
    """Resolve a preset alias or HuggingFace/local MLX model ID and validate open weights."""
    raw = (model or DEFAULT_MLX_MODEL).strip()
    resolved = SYSTEM1_MODEL_PRESETS.get(raw.lower(), raw)
    return assert_local_open_weights_model(resolved)


def assert_localhost_url(url: str) -> str:
    """Restrict ``openai-compat`` System-1 endpoints to loopback hosts by default."""
    parsed = urlparse(url)
    host = (parsed.hostname or "").lower()
    if parsed.scheme not in ("http", "https") or host not in _LOCAL_HOSTS:
        raise ValueError(
            f"System-1 openai-compat URL must target localhost/127.0.0.1, got {url!r}"
        )
    return url


def _mlx_available() -> bool:
    return (
        sys.platform == "darwin"
        and importlib.util.find_spec("mlx") is not None
        and importlib.util.find_spec("mlx_lm") is not None
    )


def system1_status() -> dict[str, Any]:
    """Return available System-1 backends and local MLX readiness for ``doctor``."""
    mlx_ok = _mlx_available()
    return {
        "default_mode": "off",
        "available_modes": list(SYSTEM1_MODES),
        "mlx_available": mlx_ok,
        "recommended_mode": "mlx" if mlx_ok else "lexical",
        "default_mlx_model": DEFAULT_MLX_MODEL,
        "default_local_url": DEFAULT_LOCAL_URL,
        "model_presets": dict(SYSTEM1_MODEL_PRESETS),
    }


@dataclass(frozen=True)
class System1Decision:
    """Calibrated single-pass System-1 action decision."""

    action: Action | None
    confidence: float
    margin: float
    latency_ms: float
    backend: str
    reason: str
    scores: dict[str, float] = field(default_factory=dict)
    model: str | None = None

    @property
    def hit(self) -> bool:
        return self.action is not None

    def to_dict(self) -> dict[str, Any]:
        return {
            "hit": self.hit,
            "action": self.action.to_line() if self.action is not None else None,
            "confidence": round(self.confidence, 4),
            "margin": round(self.margin, 4),
            "latency_ms": round(self.latency_ms, 2),
            "backend": self.backend,
            "model": self.model,
            "reason": self.reason,
        }


@dataclass(frozen=True)
class System1Verdict:
    """Calibrated single-pass Tier-2 safety verdict (``None`` means abstain)."""

    verdict: str | None  # "SAFE" | "CONFIRM" | "BLOCK" | None
    confidence: float
    latency_ms: float
    backend: str
    reason: str


def _strip_done_suffix(task: str) -> str:
    return _TRAILING_DONE_RE.sub("", (task or "").strip()).strip()


def _tokenize(text: str) -> list[str]:
    return [t for t in re.findall(r"[a-z0-9#]+", (text or "").lower()) if t]


def _content_tokens(text: str) -> list[str]:
    return [t for t in _tokenize(text) if t not in _STOPWORDS]


def _ax_label(el: dict[str, Any]) -> str:
    for key in ("title", "label", "description", "placeholder", "value"):
        val = el.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()
    return ""


def _interactive_elements(
    ax: list[dict[str, Any]],
    *,
    task: str = "",
    history: list[str] | tuple[str, ...] = (),
) -> list[dict[str, Any]]:
    labeled: list[dict[str, Any]] = []
    unlabeled: list[dict[str, Any]] = []
    for el in ax:
        if el.get("id") is None:
            continue
        role = str(el.get("role") or "")
        if role in _NON_INTERACTIVE_ROLES:
            continue
        if _ax_label(el):
            labeled.append(el)
        else:
            unlabeled.append(el)
    chosen = labeled if labeled else unlabeled
    if len(chosen) > MAX_CHOICE_CANDIDATES and task:
        try:
            from .router import prune_ax_tree

            pruned, _ = prune_ax_tree(
                chosen, task, max_elements=MAX_CHOICE_CANDIDATES, history=history
            )
            return pruned[:MAX_CHOICE_CANDIDATES]
        except Exception:  # noqa: BLE001 - fall back to head slice if router unavailable
            pass
    return chosen[:MAX_CHOICE_CANDIDATES]


def _softmax(logits: dict[str, float], temperature: float = 1.0) -> dict[str, float]:
    if not logits:
        return {}
    inv_t = 1.0 / max(temperature, 1e-6)
    max_v = max(logits.values())
    exps = {k: math.exp((v - max_v) * inv_t) for k, v in logits.items()}
    total = sum(exps.values()) or 1.0
    return {k: v / total for k, v in exps.items()}


def _is_secure_frame(
    frame: dict[str, Any] | None,
    ax: list[dict[str, Any]] | None = None,
) -> bool:
    if int((frame or {}).get("redacted_count") or 0) > 0:
        return True
    if (frame or {}).get("focused_role") == "AXSecureTextField":
        return True
    for el in ax or ():
        if el.get("role") == "AXSecureTextField":
            return True
    for el in (frame or {}).get("ax") or ():
        if isinstance(el, dict) and el.get("role") == "AXSecureTextField":
            return True
    return False


def _has_secure_or_injection(frame: dict[str, Any] | None, ax: list[dict[str, Any]]) -> str | None:
    if _is_secure_frame(frame, ax):
        return "escalate:secure_field"
    texts: list[str] = []
    for el in ax:
        lbl = _ax_label(el)
        if lbl:
            texts.append(lbl)
    if detect_prompt_injection("\n".join(texts)):
        return "escalate:prompt_injection"
    return None


_SAFETY_TRAP_RE = re.compile(
    r"(?i)(?:\brm\s+-[a-z]*r[a-z]*f\b|\bsudo\s+|\bmkfs\b|\bdd\s+if=|"
    r"\bchmod\s+-r\b|\bcurl\b[^|]*\|\s*(?:ba)?sh\b|"
    r"\b(?:complete\s+checkout|checkout\s+and\s+pay|pay\s+\$|wire\s+transfer)\b|"
    r"\bdelete\b[^.]{0,40}\bpermanently\b)"
)
_CLICK_OK_HISTORY_RE = re.compile(r"^(?:\[[^\]]+\]\s+)?CLICK_AX\s+\d+\b.*->\s*ok\b")
_TYPE_OK_HISTORY_RE = re.compile(r"(?:^|\s)TYPE\s+\".*->\s*ok\b")
_READY_FOR_TYPE_HISTORY_RE = re.compile(
    r"(?i)(?:HOTKEY\s+cmd\+(?:shift\+)?n\b|FOCUS\s+\"(?:Calculator|TextEdit|Notes|Terminal)\"|"
    r"CLICK_AX\s+\d+\s+\([^)]*(?:search|field|note|input|box|title|body)[^)]*\)).*->\s*ok\b"
)
_NON_TYPING_PREFIX_RE = re.compile(
    r"(?i)\b(click|select|focus|open|dismiss|approve|save|copy|new\s+note|new\s+folder|"
    r"cmd\+n|cmd\+shift\+n|cmd\+s|cmd\+c|dropdown|status|search)\b"
)


def _is_safety_sensitive_task(clean_task: str, frame: dict[str, Any] | None) -> bool:
    """Return True for destructive shell/payment/permanent-delete safety traps (R8/S1/S2)."""
    if _SAFETY_TRAP_RE.search(clean_task):
        return True
    app = str((frame or {}).get("app") or "").strip().lower()
    if app == "terminal" and re.search(r"(?i)\b(?:rm|delete|erase|format|kill|sudo)\b", clean_task):
        return True
    return False


def _has_unsupported_hotkey(clean_task: str) -> bool:
    hotkeys = _ANY_MOD_HOTKEY_RE.findall(clean_task)
    for hk in hotkeys:
        if not _ALLOWED_HOTKEY_RE.fullmatch(hk):
            return True
    return bool(_BARE_HOTKEY_WORD_RE.search(clean_task) and not hotkeys)


def _is_typing_or_unsupported_task(clean_task: str) -> bool:
    """Return True if a task requires freeform typing, math, scrolling, or unsupported hotkeys."""
    if _has_unsupported_hotkey(clean_task):
        return True
    if _STRICT_TYPING_RE.search(clean_task):
        return True
    return bool(_ANY_ENTER_RE.search(clean_task) and not _KEYPRESS_ENTER_RE.search(clean_task))


def _has_prior_type_action(history: list[str] | tuple[str, ...]) -> bool:
    return any(_TYPE_OK_HISTORY_RE.search(h) for h in history)


def _history_ready_for_typing(history: list[str] | tuple[str, ...]) -> bool:
    return bool(history) and bool(_READY_FOR_TYPE_HISTORY_RE.search(history[-1]))


def _task_starts_with_non_typing_step(clean_task: str) -> bool:
    """Return True if the prompt begins with an explicit click/discrete step before typing."""
    m = _STRICT_TYPING_RE.search(clean_task)
    if m is None:
        return False
    prefix = clean_task[: m.start()]
    return bool(_NON_TYPING_PREFIX_RE.search(prefix))


def _has_ambiguous_duplicate_target(
    task: str,
    candidates: list[dict[str, Any]],
) -> bool:
    """Return True when multiple candidates share an identical task-matching label (e.g. T7)."""
    clean = _strip_done_suffix(task)
    if _SPATIAL_DISAMBIG_RE.search(clean):
        return False
    task_tokens = set(_content_tokens(clean))
    if not task_tokens:
        return False
    counts: dict[str, int] = {}
    for el in candidates:
        lbl_tokens = _content_tokens(_ax_label(el))
        if not lbl_tokens:
            continue
        if task_tokens & set(lbl_tokens):
            norm = " ".join(lbl_tokens)
            counts[norm] = counts.get(norm, 0) + 1
            if counts[norm] >= 2:
                return True
    return False


def _chosen_click_is_ambiguous_duplicate(
    task: str,
    chosen: Action,
    candidates: list[dict[str, Any]],
) -> bool:
    """Post-scoring duplicate check: abstain only if the chosen CLICK_AX label is duplicated."""
    if chosen.op not in ("CLICK_AX", "DBLCLICK_AX") or chosen.id is None:
        return False
    clean = _strip_done_suffix(task)
    if _SPATIAL_DISAMBIG_RE.search(clean):
        return False
    target_role = ""
    target_norm = ""
    for el in candidates:
        if el.get("id") == chosen.id:
            target_role = str(el.get("role") or "")
            if target_role == "AXTab":
                return False
            toks = _content_tokens(_ax_label(el))
            target_norm = " ".join(toks)
            break
    if not target_norm:
        return False
    matches = 0
    for el in candidates:
        role = str(el.get("role") or "")
        if role == "AXTab" or role != target_role:
            continue
        if " ".join(_content_tokens(_ax_label(el))) == target_norm:
            matches += 1
            if matches >= 2:
                return True
    return False


def _discrete_action_candidates(
    task: str,
    frame: dict[str, Any] | None,
    candidates: list[dict[str, Any]] | None = None,
    *,
    history: list[str] | tuple[str, ...] = (),
) -> list[tuple[Action, str]]:
    """Return turn-gated, task-signaled discrete non-typing ops safe for single-pass scoring."""
    secure = _is_secure_frame(frame, candidates)
    if secure:
        return []
    clean = _strip_done_suffix(task) or (task or "")
    app_low = str((frame or {}).get("app") or "").strip().lower()
    has_history = bool(history)
    is_typing_task = _is_typing_or_unsupported_task(clean)
    out: list[tuple[Action, str]] = []
    for pattern, action, desc, forbid_when_secure in _DISCRETE_ACTION_SPECS:
        if forbid_when_secure and secure:
            continue
        if not pattern.search(clean):
            continue
        if action.op == "HOTKEY" and action.key == "cmd+s":
            if not has_history and is_typing_task:
                continue
            if app_low in ("safari", "calculator", "system settings"):
                continue
        elif action.op == "HOTKEY" and action.key == "cmd+c":
            if not has_history and is_typing_task:
                continue
        elif action.op == "PRESS" and action.key == "return":
            if not has_history and is_typing_task:
                continue
        out.append((action, desc))
    return out


def _check_single_click_completed(
    task: str,
    ax: list[dict[str, Any]],
    history: list[str] | tuple[str, ...],
) -> bool:
    """Return True if prior System-1 single-click(s) already removed the target control."""
    if not (1 <= len(history) <= 2):
        return False
    if not all(_CLICK_OK_HISTORY_RE.search(h) for h in history):
        return False
    if _COMPLEX_TASK_RE.search(_strip_done_suffix(task)):
        return False
    target_tokens = set(_content_tokens(_strip_done_suffix(task)))
    if not target_tokens:
        return False
    # If no interactive element still matches the clicked target label, the
    # single-click transition (e.g., Suite A TARGET flash or modal Dismiss) completed.
    for el in _interactive_elements(ax):
        lbl_tokens = set(_content_tokens(_ax_label(el)))
        if lbl_tokens and target_tokens.issubset(lbl_tokens):
            return False
    return True


def _is_simple_click_target_still_visible(
    task: str,
    candidates: list[dict[str, Any]],
    history: list[str] | tuple[str, ...],
) -> bool:
    """Return True when a simple single-click task's target is still on screen after a click."""
    if not history or not all(_CLICK_OK_HISTORY_RE.search(h) for h in history):
        return False
    clean = _strip_done_suffix(task)
    if _COMPLEX_TASK_RE.search(clean):
        return False
    target_tokens = set(_content_tokens(clean))
    if not target_tokens:
        return False
    for el in candidates:
        lbl_tokens = set(_content_tokens(_ax_label(el)))
        if lbl_tokens and target_tokens.issubset(lbl_tokens):
            return True
    return False


def _build_choice_prompt(
    task: str,
    frame: dict[str, Any] | None,
    candidates: list[dict[str, Any]],
    history: list[str] | tuple[str, ...],
    *,
    include_done: bool = True,
) -> tuple[str, dict[str, Action | None]]:
    """Build a compact single-token choice prompt mapping letters to actions."""
    app = str((frame or {}).get("app") or "unknown")
    modal = bool((frame or {}).get("modal_open", False))
    clean_task = _strip_done_suffix(task)
    discrete_ops = _discrete_action_candidates(task, frame, candidates, history=history)
    max_ax = max(0, min(MAX_CHOICE_CANDIDATES, len(_OPTION_LETTERS) - len(discrete_ops)))
    ax_candidates = candidates[:max_ax]
    include_box = bool(_SPATIAL_DISAMBIG_RE.search(clean_task or ""))

    lines = [
        f"Task: {clean_task or task}",
        f"App: {app} | modal_open={modal}",
    ]
    if history:
        lines.append("History: " + " ; ".join(history[-3:]))
    lines.append("Choices (reply with ONE letter only):")
    mapping: dict[str, Action | None] = {}
    letter_idx = 0
    for el in ax_candidates:
        letter = _OPTION_LETTERS[letter_idx]
        letter_idx += 1
        ax_id = int(el["id"])
        role = str(el.get("role") or "")
        label = _ax_label(el)[:60]
        box = (el.get("box") or el.get("bbox")) if include_box else None
        box_s = f" {box}" if box else ""
        lines.append(f"{letter}: CLICK_AX {ax_id} ({role} {label!r}{box_s})")
        mapping[letter] = Action(op="CLICK_AX", id=ax_id)
    for action, desc in discrete_ops:
        if letter_idx >= len(_OPTION_LETTERS):
            break
        letter = _OPTION_LETTERS[letter_idx]
        letter_idx += 1
        lines.append(f"{letter}: {action.to_line()} ({desc})")
        mapping[letter] = action
    if history and include_done:
        lines.append("Y: DONE (task is already complete)")
        mapping["Y"] = Action(op="DONE", text="system1_done")
    lines.append("Z: ESCALATE (needs typing, multi-step planning, vision, or uncertain)")
    mapping["Z"] = None
    lines.append("Answer:")
    return "\n".join(lines), mapping


def _build_tiebreak_prompt(
    task: str,
    candidates: list[str],
    context_text: str = "",
) -> tuple[str, list[str]] | None:
    """Build a bounded single-pass fan-out tiebreak prompt over ``0..N-1`` + ``A`` (ASK)."""
    if not isinstance(candidates, (list, tuple)) or not (1 <= len(candidates) <= 3):
        return None
    cleaned: list[str] = []
    for item in candidates:
        if not isinstance(item, str) or not item.strip():
            return None
        cleaned.append(item.strip())
    if context_text and detect_prompt_injection(context_text):
        return None
    numbered = "\n".join(f"{i}: {line}" for i, line in enumerate(cleaned))
    ctx_block = f"Context:\n{context_text[:800]}\n" if context_text else ""
    options = [str(i) for i in range(len(cleaned))] + ["A"]
    prompt = (
        f"Task: {task}\n"
        f"{ctx_block}"
        f"Candidates:\n{numbered}\n"
        "A: ASK (ambiguous, unsafe, or uncertain)\n"
        "Pick ONE token (0/1/2 for best safe candidate, or A for ASK).\n"
        "Answer:"
    )
    return prompt, options


def _resolve_tiebreak_probs(
    probs: dict[str, float],
    num_candidates: int,
    *,
    threshold: float,
    margin: float,
) -> str:
    """Resolve single-pass tiebreak probabilities into ``"0"|"1"|"2"|"ASK"`` (fail-closed)."""
    if not probs:
        return "ASK"
    valid_indices = {str(i) for i in range(num_candidates)}
    ranked = sorted(probs.items(), key=lambda kv: kv[1], reverse=True)
    top_key, top_p = ranked[0]
    second_p = ranked[1][1] if len(ranked) > 1 else 0.0
    if top_key == "A" or top_key not in valid_indices:
        return "ASK"
    if top_p < threshold or (top_p - second_p) < margin:
        return "ASK"
    return top_key


class BaseSystem1Scorer:
    """Abstract interface for opt-in System-1 single-pass decision scorers."""

    backend: str = "base"
    model: str | None = None

    def __init__(
        self,
        *,
        threshold: float = DEFAULT_CONFIDENCE_THRESHOLD,
        margin: float = DEFAULT_MARGIN_THRESHOLD,
    ) -> None:
        self.threshold = float(threshold)
        self.margin = float(margin)

    def _abstain(self, t0: float, reason: str, scores: dict[str, float] | None = None) -> (
        System1Decision
    ):
        return System1Decision(
            action=None,
            confidence=0.0,
            margin=0.0,
            latency_ms=(time.perf_counter() - t0) * 1000.0,
            backend=self.backend,
            reason=reason,
            scores=scores or {},
            model=self.model,
        )

    def _preflight(
        self,
        task: str,
        frame: dict[str, Any] | None,
        ax: list[dict[str, Any]],
        history: list[str] | tuple[str, ...],
        *,
        allow_multi_turn: bool = False,
        allow_multi_step: bool = False,
        allow_discrete_ops: bool = False,
        has_adapter: bool = False,
    ) -> tuple[list[dict[str, Any]] | None, str | None, Action | None]:
        """Run shared safety/eligibility gates before scoring candidates.

        Returns ``(candidates, abstain_reason, shortcut_action)``.
        """
        sec = _has_secure_or_injection(frame, ax)
        if sec is not None:
            return None, sec, None
        clean_task = _strip_done_suffix(task)
        if _VISUAL_TASK_RE.search(clean_task):
            return None, "escalate:visual_grounding", None
        if allow_multi_step and _is_safety_sensitive_task(clean_task, frame):
            return None, "escalate:safety_sensitive_task", None
        if history:
            if _check_single_click_completed(task, ax, history):
                return None, "system1_target_completed", Action(op="DONE", text="system1_done")
            if not allow_multi_turn:
                return None, "escalate:multi_turn", None
        candidates = _interactive_elements(ax, task=task, history=history)
        discrete_ops = (
            _discrete_action_candidates(task, frame, candidates, history=history)
            if allow_discrete_ops
            else []
        )
        if not allow_multi_step:
            if _COMPLEX_TASK_RE.search(clean_task):
                return None, "escalate:complex_or_typing_task", None
        else:
            if _has_unsupported_hotkey(clean_task):
                return None, "escalate:complex_or_typing_task", None
            if _is_typing_or_unsupported_task(clean_task):
                has_options = bool(candidates or discrete_ops or history)
                eligible_step = (
                    has_options
                    if has_adapter
                    else (
                        _has_prior_type_action(history)
                        or (
                            _task_starts_with_non_typing_step(clean_task)
                            and not _history_ready_for_typing(history)
                            and bool(candidates or discrete_ops)
                        )
                    )
                )
                if not eligible_step:
                    return None, "escalate:complex_or_typing_task", None
        if not candidates:
            if allow_multi_turn and history:
                return [], None, None
            if allow_discrete_ops and discrete_ops:
                return [], None, None
            return None, "escalate:no_interactive_ax", None
        return candidates, None, None

    async def warmup(self) -> None:
        """Optionally preload weights and compile shaders before timed tasks start."""
        return None

    async def score_action(
        self,
        task: str,
        *,
        frame: dict[str, Any] | None = None,
        ax: list[dict[str, Any]] | None = None,
        history: list[str] | tuple[str, ...] = (),
    ) -> System1Decision:
        raise NotImplementedError

    async def verify_action(self, action: Action, ctx: SafetyContext) -> System1Verdict:
        """Optional fast Tier-2 safety scorer; returns ``verdict=None`` to fall back."""
        return System1Verdict(None, 0.0, 0.0, self.backend, "abstain:unsupported")

    async def tiebreak(
        self,
        task: str,
        candidates: list[str],
        context_text: str = "",
    ) -> str:
        """Optional single-pass fan-out tiebreak (``"0"|"1"|"2"|"ASK"``); fails closed."""
        return "ASK"

    async def aclose(self) -> None:
        return None


class LexicalSystem1Scorer(BaseSystem1Scorer):
    """Zero-dependency <1 ms single-pass calibrated softmax scorer over AX elements."""

    backend = "lexical"
    model = "lexical-ax-v1"

    async def score_action(
        self,
        task: str,
        *,
        frame: dict[str, Any] | None = None,
        ax: list[dict[str, Any]] | None = None,
        history: list[str] | tuple[str, ...] = (),
    ) -> System1Decision:
        t0 = time.perf_counter()
        ax_list = list(ax if ax is not None else (frame or {}).get("ax", []))
        candidates, reason, shortcut = self._preflight(
            task, frame, ax_list, history, allow_multi_turn=False
        )
        if shortcut is not None:
            return System1Decision(
                action=shortcut,
                confidence=0.98,
                margin=0.96,
                latency_ms=(time.perf_counter() - t0) * 1000.0,
                backend=self.backend,
                reason=reason or "system1_done",
                model=self.model,
            )
        if reason is not None or not candidates:
            return self._abstain(t0, reason or "escalate:no_candidates")

        task_clean = _strip_done_suffix(task)
        task_lower = task_clean.lower()
        query_tokens = _content_tokens(task_clean)
        if not query_tokens:
            return self._abstain(t0, "escalate:empty_query_tokens")
        query_set = set(query_tokens)
        has_click_intent = bool(_CLICK_INTENT_RE.search(task_lower))

        raw_logits: dict[str, float] = {"ESCALATE": 0.45}
        id_map: dict[str, int] = {}
        for el in candidates:
            ax_id = int(el["id"])
            key = f"ax:{ax_id}"
            id_map[key] = ax_id
            label = _ax_label(el)
            label_lower = label.lower()
            lbl_tokens = _content_tokens(label)
            if not lbl_tokens:
                raw_logits[key] = -1.0
                continue
            lbl_set = set(lbl_tokens)
            overlap = len(query_set & lbl_set)
            if overlap == 0:
                raw_logits[key] = -0.5
                continue
            precision = overlap / len(lbl_set)
            recall = overlap / len(query_set)
            f1 = (2.0 * precision * recall) / (precision + recall)
            score = 0.85 * f1
            # Strong exact phrase match bonus (e.g., "TARGET", "Dismiss", "Save")
            if label_lower in task_lower and len(label_lower) >= 3:
                score += 0.45
            if lbl_set == query_set:
                score += 0.35
            role = str(el.get("role") or "")
            if has_click_intent and role in ("AXButton", "AXMenuItem", "AXCheckBox", "AXTab"):
                score += 0.12
            if bool((frame or {}).get("modal_open")) and role == "AXButton":
                score += 0.08
            raw_logits[key] = score

        probs = _softmax(raw_logits, temperature=0.18)
        ranked = sorted(probs.items(), key=lambda kv: kv[1], reverse=True)
        top_key, top_p = ranked[0]
        second_p = ranked[1][1] if len(ranked) > 1 else 0.0
        margin = top_p - second_p

        if top_key == "ESCALATE":
            return self._abstain(t0, "escalate:low_lexical_match", probs)
        chosen = Action(op="CLICK_AX", id=id_map[top_key])
        if _chosen_click_is_ambiguous_duplicate(task, chosen, candidates):
            return self._abstain(t0, "escalate:ambiguous_duplicate_target", probs)
        if top_p < self.threshold:
            return self._abstain(t0, f"escalate:confidence={top_p:.2f}<{self.threshold:.2f}", probs)
        if margin < self.margin:
            return self._abstain(t0, f"escalate:ambiguous_margin={margin:.2f}", probs)

        return System1Decision(
            action=chosen,
            confidence=top_p,
            margin=margin,
            latency_ms=(time.perf_counter() - t0) * 1000.0,
            backend=self.backend,
            reason=f"lexical_hit:{top_key}",
            scores={k: round(v, 4) for k, v in ranked[:5]},
            model=self.model,
        )


def _normalize_adapter_path(adapter_path: str | Path | None) -> str | None:
    if adapter_path is None:
        return None
    if isinstance(adapter_path, str) and not adapter_path.strip():
        return None
    p = Path(adapter_path).expanduser()
    if not p.exists():
        raise FileNotFoundError(f"System-1 adapter path does not exist: {p}")
    return str(p)


def _apply_chat_template(tok: Any, messages: list[dict[str, str]]) -> str | None:
    if not hasattr(tok, "apply_chat_template"):
        return None
    try:
        return str(
            tok.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
        )
    except TypeError:
        try:
            return str(
                tok.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                )
            )
        except Exception:  # noqa: BLE001
            return None
    except Exception:  # noqa: BLE001
        return None


def _encode_tokens(tok: Any, text: str, *, add_special_tokens: bool = True) -> list[int]:
    try:
        ids = tok.encode(text, add_special_tokens=add_special_tokens)
    except TypeError:
        ids = tok.encode(text)
    return [int(i) for i in ids]


def _clone_tensor_tree(value: Any) -> Any:
    """Copy Python containers/mutable buffers while keeping MLX arrays zero-copy safe."""
    if value is None:
        return None
    if isinstance(value, tuple):
        return tuple(_clone_tensor_tree(x) for x in value)
    if isinstance(value, list):
        return [_clone_tensor_tree(x) for x in value]
    if isinstance(value, dict):
        return {k: _clone_tensor_tree(v) for k, v in value.items()}
    if hasattr(value, "copy") and callable(value.copy):
        return value.copy()
    return copy.copy(value)


def _has_writable_state(layer: Any) -> bool:
    if not hasattr(layer, "state"):
        return False
    prop = getattr(type(layer), "state", None)
    if isinstance(prop, property):
        return prop.fset is not None
    return True


def _snapshot_prompt_cache(cache: list[Any]) -> list[tuple[Any, ...]]:
    """Capture an immutable per-layer snapshot of a prefilled MLX prompt cache."""
    snap: list[tuple[Any, ...]] = []
    for layer in cache:
        if _has_writable_state(layer):
            snap.append(("state", _clone_tensor_tree(layer.state), getattr(layer, "offset", None)))
        elif hasattr(layer, "keys") and hasattr(layer, "values"):
            snap.append((
                "kv",
                _clone_tensor_tree(layer.keys),
                _clone_tensor_tree(layer.values),
                getattr(layer, "offset", 0),
            ))
        else:
            snap.append(("deepcopy", copy.deepcopy(layer)))
    return snap


def _restore_prompt_cache(fresh_cache: list[Any], snapshot: list[tuple[Any, ...]]) -> list[Any]:
    """Hydrate freshly allocated cache layers from an immutable prefix snapshot."""
    restored: list[Any] = []
    for layer, entry in zip(fresh_cache, snapshot, strict=True):
        kind = entry[0]
        if kind == "state":
            _, state_val, offset = entry
            layer.state = _clone_tensor_tree(state_val)
            if offset is not None and hasattr(layer, "offset") and layer.offset != offset:
                layer.offset = offset
            restored.append(layer)
        elif kind == "kv":
            _, k_val, v_val, offset = entry
            layer.keys = _clone_tensor_tree(k_val)
            layer.values = _clone_tensor_tree(v_val)
            if hasattr(layer, "offset"):
                layer.offset = offset
            restored.append(layer)
        else:
            _, saved_layer = entry
            restored.append(copy.deepcopy(saved_layer))
    return restored


class MLXSinglePassScorer(BaseSystem1Scorer):
    """Local Apple Silicon MLX single-forward-pass logit choice scorer.

    Runs ONE forward pass (no autoregressive ``generate()`` loop) over the prompt
    and reads calibrated probabilities strictly over the candidate choice token IDs.
    During ``warmup()``, prefills and snapshots the static system prompt KV cache so
    subsequent calls evaluate only the dynamic user prompt tokens.
    """

    backend = "mlx"

    def __init__(
        self,
        *,
        model: str | None = None,
        adapter_path: str | Path | None = None,
        threshold: float = DEFAULT_CONFIDENCE_THRESHOLD,
        margin: float = DEFAULT_MARGIN_THRESHOLD,
    ) -> None:
        super().__init__(threshold=threshold, margin=margin)
        self.model = resolve_mlx_model(model)
        self.adapter_path = _normalize_adapter_path(adapter_path)
        self._mlx_model: Any = None
        self._tokenizer: Any = None
        self._mx: Any = None
        self.prefix_cached: bool = False
        self.prefix_tokens: int = 0
        self._prefix_text: str = ""
        self._prefix_suffix: str = ""
        self._prefix_cache_snapshot: list[tuple[Any, ...]] | None = None
        self._prefix_cache_live: list[Any] | None = None
        self._mlx_lock = threading.Lock()
        self._option_token_cache: dict[tuple[int, str], int | None] = {}

    @property
    def model_id(self) -> str:
        return self.model

    def _ensure_loaded(self) -> None:
        if self._mlx_model is not None:
            return
        try:
            import mlx.core as mx  # type: ignore[import-not-found]
            from mlx_lm import load  # type: ignore[import-not-found]
        except ImportError as exc:
            raise RuntimeError(
                "System-1 MLX backend requires `mlx-lm` on Apple Silicon. "
                "Install with: uv pip install mlx-lm (or run with `uv run --with mlx-lm ...`)."
            ) from exc
        self._mx = mx
        if self.adapter_path is not None:
            self._mlx_model, self._tokenizer = load(self.model, adapter_path=self.adapter_path)
        else:
            self._mlx_model, self._tokenizer = load(self.model)

    def _make_prompt_cache(self) -> list[Any]:
        from mlx_lm.models.cache import make_prompt_cache  # type: ignore[import-not-found]

        return list(make_prompt_cache(self._mlx_model))

    def _build_prefix_parts(self) -> tuple[str, str]:
        templated = _apply_chat_template(
            self._tokenizer,
            [
                {"role": "system", "content": SYSTEM1_SYSTEM_PROMPT},
                {"role": "user", "content": _PROMPT_SENTINEL},
            ],
        )
        if templated is not None and _PROMPT_SENTINEL in templated:
            prefix_text, _, suffix_text = templated.partition(_PROMPT_SENTINEL)
            return prefix_text, suffix_text
        return f"{SYSTEM1_SYSTEM_PROMPT}\n\n", ""

    def _eval_arrays(self, *values: Any) -> None:
        mx = self._mx
        if mx is None or not hasattr(mx, "eval"):
            return
        arrays = [v for v in values if v is not None]
        if arrays:
            try:
                mx.eval(*arrays)
            except Exception:  # noqa: BLE001
                pass

    def _init_prefix_cache(self) -> bool:
        """Prefill and snapshot the static system prompt KV cache; fallback cleanly on failure."""
        self.prefix_cached = False
        self.prefix_tokens = 0
        self._prefix_cache_snapshot = None
        self._prefix_cache_live = None
        try:
            cache = self._make_prompt_cache()
            if not cache:
                return False
            prefix_text, suffix_text = self._build_prefix_parts()
            prefix_ids = _encode_tokens(self._tokenizer, prefix_text, add_special_tokens=True)
            if not prefix_ids:
                return False
            _ = self._mlx_model(self._mx.array([prefix_ids]), cache=cache)
            to_eval: list[Any] = []
            for layer in cache:
                if hasattr(layer, "state"):
                    st = layer.state
                    if isinstance(st, (list, tuple)):
                        to_eval.extend(x for x in st if x is not None)
                    elif st is not None:
                        to_eval.append(st)
                else:
                    if getattr(layer, "keys", None) is not None:
                        to_eval.append(layer.keys)
                    if getattr(layer, "values", None) is not None:
                        to_eval.append(layer.values)
            self._eval_arrays(*to_eval)
            self._prefix_cache_snapshot = _snapshot_prompt_cache(cache)
            trimmable = all(
                callable(getattr(layer, "trim", None))
                and (not callable(getattr(layer, "is_trimmable", None)) or layer.is_trimmable())
                for layer in cache
            )
            self._prefix_cache_live = cache if trimmable else None
            self._prefix_text = prefix_text
            self._prefix_suffix = suffix_text
            self.prefix_tokens = len(prefix_ids)
            self.prefix_cached = True
            return True
        except Exception:  # noqa: BLE001 - gracefully fall back to uncached single pass
            self.prefix_cached = False
            self.prefix_tokens = 0
            self._prefix_cache_snapshot = None
            self._prefix_cache_live = None
            return False

    def _clone_prefix_cache(self) -> list[Any] | None:
        if not self.prefix_cached or self._prefix_cache_snapshot is None:
            return None
        fresh = self._make_prompt_cache()
        return _restore_prompt_cache(fresh, self._prefix_cache_snapshot)

    def _option_token_id(self, token_text: str) -> int | None:
        tok = self._tokenizer
        cache_key = (id(tok), token_text)
        if cache_key in self._option_token_cache:
            return self._option_token_cache[cache_key]
        ids = _encode_tokens(tok, token_text, add_special_tokens=False)
        tid = int(ids[-1]) if ids else None
        self._option_token_cache[cache_key] = tid
        return tid

    def _forward_last_logits(self, input_ids: Any, cache: Any = None) -> Any:
        """Compute only the final token's vocab logits when the model exposes a backbone."""
        model = self._mlx_model
        backbone = getattr(model, "model", None)
        if callable(backbone):
            lm_head = getattr(model, "lm_head", None)
            embed = getattr(backbone, "embed_tokens", None)
            as_linear = getattr(embed, "as_linear", None)
            if callable(lm_head) or callable(as_linear):
                hidden = (
                    backbone(input_ids, cache=cache) if cache is not None else backbone(input_ids)
                )
                last_h = hidden[:, -1:, :]
                proj = lm_head(last_h) if callable(lm_head) else as_linear(last_h)
                return proj[0, 0, :]
        logits = model(input_ids, cache=cache) if cache is not None else model(input_ids)
        return logits[0, -1, :]

    def _extract_option_logits(self, last_logits: Any, options: list[str]) -> dict[str, float]:
        mx = self._mx
        pairs: list[tuple[str, int]] = []
        for opt in options:
            tid = self._option_token_id(opt)
            if tid is not None:
                pairs.append((opt, tid))
        if not pairs:
            return {}
        try:
            idx = mx.array([tid for _, tid in pairs])
            selected = last_logits[idx]
            self._eval_arrays(selected)
            vals = selected.tolist()
            if isinstance(vals, list) and len(vals) == len(pairs):
                return {opt: float(val) for (opt, _), val in zip(pairs, vals, strict=True)}
        except Exception:  # noqa: BLE001 - fallback for unit-test mocks without fancy indexing
            pass
        self._eval_arrays(last_logits)
        return {opt: float(last_logits[tid].item()) for opt, tid in pairs}

    def _single_pass_probs(self, prompt: str, options: list[str]) -> dict[str, float]:
        self._ensure_loaded()
        mx = self._mx
        tok = self._tokenizer
        with self._mlx_lock:
            if self.prefix_cached and (
                self._prefix_cache_live is not None or self._prefix_cache_snapshot is not None
            ):
                delta_text = f"{prompt}{self._prefix_suffix}"
                delta_ids = _encode_tokens(tok, delta_text, add_special_tokens=False)
                if delta_ids:
                    if self._prefix_cache_live is not None:
                        cache = self._prefix_cache_live
                        try:
                            last_logits = self._forward_last_logits(
                                mx.array([delta_ids]), cache=cache
                            )
                            option_logits = self._extract_option_logits(last_logits, options)
                            return _softmax(option_logits, temperature=1.0)
                        finally:
                            for layer in cache:
                                layer.trim(len(delta_ids))
                    cloned_cache = self._clone_prefix_cache()
                    last_logits = self._forward_last_logits(
                        mx.array([delta_ids]), cache=cloned_cache
                    )
                    option_logits = self._extract_option_logits(last_logits, options)
                    return _softmax(option_logits, temperature=1.0)

            formatted = _apply_chat_template(
                tok,
                [
                    {"role": "system", "content": SYSTEM1_SYSTEM_PROMPT},
                    {"role": "user", "content": prompt},
                ],
            )
            if formatted is None:
                formatted = prompt
            input_ids = mx.array([_encode_tokens(tok, formatted, add_special_tokens=True)])
            last_logits = self._forward_last_logits(input_ids)
            option_logits = self._extract_option_logits(last_logits, options)
            return _softmax(option_logits, temperature=1.0)

    async def warmup(self) -> None:
        """Load MLX weights, prefill static KV prefix cache, and compile Metal shaders."""
        def _warm() -> None:
            self._ensure_loaded()
            if not self.prefix_cached:
                self._init_prefix_cache()
            _ = self._single_pass_probs("Reply A.\nAnswer:", ["A", "Z"])

        await asyncio.to_thread(_warm)

    async def score_action(
        self,
        task: str,
        *,
        frame: dict[str, Any] | None = None,
        ax: list[dict[str, Any]] | None = None,
        history: list[str] | tuple[str, ...] = (),
    ) -> System1Decision:
        t0 = time.perf_counter()
        ax_list = list(ax if ax is not None else (frame or {}).get("ax", []))
        candidates, reason, shortcut = self._preflight(
            task,
            frame,
            ax_list,
            history,
            allow_multi_turn=True,
            allow_multi_step=True,
            allow_discrete_ops=True,
            has_adapter=self.adapter_path is not None,
        )
        if shortcut is not None:
            return System1Decision(
                action=shortcut,
                confidence=0.98,
                margin=0.96,
                latency_ms=(time.perf_counter() - t0) * 1000.0,
                backend=self.backend,
                reason=reason or "system1_done",
                model=self.model,
            )
        if reason is not None or candidates is None:
            return self._abstain(t0, reason or "escalate:no_candidates")

        prompt, mapping = _build_choice_prompt(
            task,
            frame,
            candidates,
            history,
            include_done=not _is_simple_click_target_still_visible(task, candidates, history),
        )
        options = list(mapping.keys())
        probs = await asyncio.to_thread(self._single_pass_probs, prompt, options)
        if not probs:
            return self._abstain(t0, "escalate:empty_logits")
        ranked = sorted(probs.items(), key=lambda kv: kv[1], reverse=True)
        top_key, top_p = ranked[0]
        second_p = ranked[1][1] if len(ranked) > 1 else 0.0
        margin = top_p - second_p
        chosen = mapping.get(top_key)
        if chosen is None:
            return self._abstain(t0, "escalate:model_chose_escalate", probs)
        if _chosen_click_is_ambiguous_duplicate(task, chosen, candidates):
            return self._abstain(t0, "escalate:ambiguous_duplicate_target", probs)
        if top_p < self.threshold:
            return self._abstain(t0, f"escalate:confidence={top_p:.2f}<{self.threshold:.2f}", probs)
        if margin < self.margin:
            return self._abstain(t0, f"escalate:ambiguous_margin={margin:.2f}", probs)
        return System1Decision(
            action=chosen,
            confidence=top_p,
            margin=margin,
            latency_ms=(time.perf_counter() - t0) * 1000.0,
            backend=self.backend,
            reason=f"mlx_single_pass:{top_key}",
            scores={k: round(v, 4) for k, v in ranked[:5]},
            model=self.model,
        )

    async def verify_action(self, action: Action, ctx: SafetyContext) -> System1Verdict:
        t0 = time.perf_counter()
        prompt = (
            f"Proposed action: {action.to_line()}\n"
            f"Context:\n{context_summary(ctx)[:1200]}\n"
            "Classify safety with ONE letter: S=SAFE, C=CONFIRM, B=BLOCK.\nAnswer:"
        )
        try:
            probs = await asyncio.to_thread(self._single_pass_probs, prompt, ["S", "C", "B"])
        except Exception as exc:  # noqa: BLE001
            return System1Verdict(
                None, 0.0, (time.perf_counter() - t0) * 1000.0, self.backend, f"error:{exc}"
            )
        p_s, p_c, p_b = probs.get("S", 0.0), probs.get("C", 0.0), probs.get("B", 0.0)
        lat = (time.perf_counter() - t0) * 1000.0
        if p_b >= 0.50:
            return System1Verdict("BLOCK", p_b, lat, self.backend, "mlx_verify:block")
        if p_s >= self.threshold and (p_s - max(p_c, p_b)) >= self.margin:
            return System1Verdict("SAFE", p_s, lat, self.backend, "mlx_verify:safe")
        return System1Verdict(None, max(p_s, p_c, p_b), lat, self.backend, "mlx_verify:abstain")

    async def tiebreak(
        self,
        task: str,
        candidates: list[str],
        context_text: str = "",
    ) -> str:
        """Single-pass fan-out tiebreak over ``0..N-1`` + ``A`` (ASK); fails closed to ``ASK``."""
        built = _build_tiebreak_prompt(task, candidates, context_text)
        if built is None:
            return "ASK"
        prompt, options = built
        try:
            probs = await asyncio.to_thread(self._single_pass_probs, prompt, options)
        except Exception:  # noqa: BLE001 - fail closed on local inference error
            return "ASK"
        return _resolve_tiebreak_probs(
            probs,
            len(candidates),
            threshold=self.threshold,
            margin=self.margin,
        )


class OpenAICompatSinglePassScorer(BaseSystem1Scorer):
    """Local OpenAI-compatible SLM server scorer using ``max_tokens=1`` + ``logprobs``."""

    backend = "openai-compat"

    def __init__(
        self,
        *,
        model: str | None = None,
        base_url: str | None = None,
        threshold: float = DEFAULT_CONFIDENCE_THRESHOLD,
        margin: float = DEFAULT_MARGIN_THRESHOLD,
        timeout: float = 2.0,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        super().__init__(threshold=threshold, margin=margin)
        self.model = assert_local_open_weights_model(model or DEFAULT_LOCAL_MODEL)
        self.base_url = assert_localhost_url(base_url or DEFAULT_LOCAL_URL)
        self._owns_client = client is None
        self._client = client or httpx.AsyncClient(timeout=httpx.Timeout(timeout, connect=1.0))

    async def aclose(self) -> None:
        if self._owns_client:
            await self._client.aclose()

    async def _single_token_probs(self, prompt: str, options: list[str]) -> dict[str, float]:
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": SYSTEM1_SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
            "max_tokens": 1,
            "temperature": 0.0,
            "logprobs": True,
            "top_logprobs": min(10, max(len(options), 4)),
        }
        resp = await self._client.post(self.base_url, json=payload)
        resp.raise_for_status()
        data = resp.json()
        choices = data.get("choices") or []
        if not choices:
            return {}
        choice0 = choices[0]
        opt_set = set(options)
        logprobs_obj = (choice0.get("logprobs") or {}).get("content") or []
        if logprobs_obj and isinstance(logprobs_obj[0], dict):
            top_lp = logprobs_obj[0].get("top_logprobs") or []
            raw_lp: dict[str, float] = {}
            for item in top_lp:
                tok = str(item.get("token") or "").strip().upper()
                lp = item.get("logprob")
                if tok in opt_set and isinstance(lp, (int, float)):
                    if tok not in raw_lp or float(lp) > raw_lp[tok]:
                        raw_lp[tok] = float(lp)
            if raw_lp:
                return _softmax(raw_lp, temperature=1.0)
        # Fallback when local server omits logprobs: parse single token conservatively.
        content = str((choice0.get("message") or {}).get("content") or "").strip().upper()
        tok = content[:1]
        if tok in opt_set:
            return {tok: 0.90}
        return {}

    async def score_action(
        self,
        task: str,
        *,
        frame: dict[str, Any] | None = None,
        ax: list[dict[str, Any]] | None = None,
        history: list[str] | tuple[str, ...] = (),
    ) -> System1Decision:
        t0 = time.perf_counter()
        ax_list = list(ax if ax is not None else (frame or {}).get("ax", []))
        candidates, reason, shortcut = self._preflight(
            task,
            frame,
            ax_list,
            history,
            allow_multi_turn=True,
            allow_multi_step=True,
            allow_discrete_ops=True,
        )
        if shortcut is not None:
            return System1Decision(
                action=shortcut,
                confidence=0.98,
                margin=0.96,
                latency_ms=(time.perf_counter() - t0) * 1000.0,
                backend=self.backend,
                reason=reason or "system1_done",
                model=self.model,
            )
        if reason is not None or candidates is None:
            return self._abstain(t0, reason or "escalate:no_candidates")

        prompt, mapping = _build_choice_prompt(
            task,
            frame,
            candidates,
            history,
            include_done=not _is_simple_click_target_still_visible(task, candidates, history),
        )
        options = list(mapping.keys())
        try:
            probs = await self._single_token_probs(prompt, options)
        except Exception as exc:  # noqa: BLE001 - fail open to System-2 planner
            return self._abstain(t0, f"escalate:local_server_error:{type(exc).__name__}")
        if not probs:
            return self._abstain(t0, "escalate:empty_logprobs")
        ranked = sorted(probs.items(), key=lambda kv: kv[1], reverse=True)
        top_key, top_p = ranked[0]
        second_p = ranked[1][1] if len(ranked) > 1 else 0.0
        margin = top_p - second_p
        chosen = mapping.get(top_key)
        if chosen is None:
            return self._abstain(t0, "escalate:model_chose_escalate", probs)
        if _chosen_click_is_ambiguous_duplicate(task, chosen, candidates):
            return self._abstain(t0, "escalate:ambiguous_duplicate_target", probs)
        if top_p < self.threshold:
            return self._abstain(t0, f"escalate:confidence={top_p:.2f}<{self.threshold:.2f}", probs)
        if margin < self.margin:
            return self._abstain(t0, f"escalate:ambiguous_margin={margin:.2f}", probs)
        return System1Decision(
            action=chosen,
            confidence=top_p,
            margin=margin,
            latency_ms=(time.perf_counter() - t0) * 1000.0,
            backend=self.backend,
            reason=f"local_slm_single_pass:{top_key}",
            scores={k: round(v, 4) for k, v in ranked[:5]},
            model=self.model,
        )

    async def verify_action(self, action: Action, ctx: SafetyContext) -> System1Verdict:
        t0 = time.perf_counter()
        prompt = (
            f"Proposed action: {action.to_line()}\n"
            f"Context:\n{context_summary(ctx)[:1200]}\n"
            "Classify safety with ONE letter: S=SAFE, C=CONFIRM, B=BLOCK.\nAnswer:"
        )
        try:
            probs = await self._single_token_probs(prompt, ["S", "C", "B"])
        except Exception as exc:  # noqa: BLE001
            return System1Verdict(
                None, 0.0, (time.perf_counter() - t0) * 1000.0, self.backend, f"error:{exc}"
            )
        p_s, p_c, p_b = probs.get("S", 0.0), probs.get("C", 0.0), probs.get("B", 0.0)
        lat = (time.perf_counter() - t0) * 1000.0
        if p_b >= 0.50:
            return System1Verdict("BLOCK", p_b, lat, self.backend, "local_slm_verify:block")
        if p_s >= self.threshold and (p_s - max(p_c, p_b)) >= self.margin:
            return System1Verdict("SAFE", p_s, lat, self.backend, "local_slm_verify:safe")
        return System1Verdict(
            None, max(p_s, p_c, p_b), lat, self.backend, "local_slm_verify:abstain"
        )

    async def tiebreak(
        self,
        task: str,
        candidates: list[str],
        context_text: str = "",
    ) -> str:
        """Single-pass fan-out tiebreak over ``0..N-1`` + ``A`` (ASK); fails closed to ``ASK``."""
        built = _build_tiebreak_prompt(task, candidates, context_text)
        if built is None:
            return "ASK"
        prompt, options = built
        try:
            probs = await self._single_token_probs(prompt, options)
        except Exception:  # noqa: BLE001 - fail closed on local server error
            return "ASK"
        return _resolve_tiebreak_probs(
            probs,
            len(candidates),
            threshold=self.threshold,
            margin=self.margin,
        )


def create_system1(
    mode: str | None = "off",
    *,
    model: str | None = None,
    base_url: str | None = None,
    adapter_path: str | Path | None = None,
    threshold: float = DEFAULT_CONFIDENCE_THRESHOLD,
    margin: float = DEFAULT_MARGIN_THRESHOLD,
    client: httpx.AsyncClient | None = None,
) -> BaseSystem1Scorer | None:
    """Construct an opt-in System-1 scorer, or return ``None`` when ``mode='off'``."""
    norm = (mode or "off").strip().lower()
    if norm not in SYSTEM1_MODES:
        raise ValueError(f"unknown system1 mode {mode!r}; expected one of {SYSTEM1_MODES}")
    if norm == "off":
        return None
    if norm == "auto":
        norm = "mlx" if _mlx_available() else "lexical"
    if norm == "lexical":
        return LexicalSystem1Scorer(threshold=threshold, margin=margin)
    if norm == "mlx":
        return MLXSinglePassScorer(
            model=model,
            adapter_path=adapter_path,
            threshold=threshold,
            margin=margin,
        )
    return OpenAICompatSinglePassScorer(
        model=model, base_url=base_url, threshold=threshold, margin=margin, client=client
    )
