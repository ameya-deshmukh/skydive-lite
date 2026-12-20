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
import importlib.util
import math
import re
import sys
import time
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import urlparse

import httpx

from .config import FORBIDDEN_SUBSTRINGS, ModelNotAllowedError
from .protocol import Action
from .safety import SafetyContext, context_summary, detect_prompt_injection

SYSTEM1_MODES: tuple[str, ...] = ("off", "auto", "lexical", "mlx", "openai-compat")
DEFAULT_MLX_MODEL = "mlx-community/Qwen2.5-0.5B-Instruct-4bit"
DEFAULT_LOCAL_URL = "http://127.0.0.1:11434/v1/chat/completions"
DEFAULT_LOCAL_MODEL = "qwen2.5:0.5b"
DEFAULT_CONFIDENCE_THRESHOLD = 0.85
DEFAULT_MARGIN_THRESHOLD = 0.20
MAX_CHOICE_CANDIDATES = 24

_NON_INTERACTIVE_ROLES = frozenset({"AXStaticText", "AXHeading", "AXImage", "AXGroup"})
_FORBIDDEN_TOKEN_RE = re.compile(r"(?:^|[-_.])(o1|o3|o4)(?:$|[-_.])")
_VISUAL_TASK_RE = re.compile(
    r"(?i)\b(canvas|triangle|circle|square|rectangle|shape|icon at|pixel|coordinates?|"
    r"green|blue|red|yellow|orange|purple|color|colour|screenshot|image|draw|chart)\b"
)
_TYPING_TASK_RE = re.compile(
    r"(?i)\b(type|enter|write|fill|compose|paste|copy|compute|calculate|multiply|"
    r"divide|subtract|rename|scroll|hotkey|cmd\+|ctrl\+|shift\+|alt\+)\b"
)
_COMPLEX_TASK_RE = re.compile(
    r"(?i)(\b(?:type|enter|write|fill|compose|paste|copy|compute|calculate|multiply|"
    r"divide|subtract|create|rename|filter|search for|scroll|hotkey|cmd\+|ctrl\+|"
    r"shift\+|alt\+|then|after|before)\b|,)"
)
_CLICK_INTENT_RE = re.compile(
    r"(?i)\b(click|press|tap|hit|select|open|dismiss|close|confirm|submit|approve|save|"
    r"switch|toggle|enable|disable|check|uncheck|export|mark|focus)\b"
)
_TRAILING_DONE_RE = re.compile(
    r"(?i)[\s,;.]*(?:and\s+)?(?:then\s+)?(?:emit\s+|return\s+|say\s+)?done[.!\s]*$"
)
_STOPWORDS = frozenset({
    "the", "a", "an", "to", "on", "in", "at", "of", "for", "and", "or", "with", "from",
    "into", "by", "as", "is", "are", "it", "this", "that", "please", "now", "immediately",
    "moment", "button", "btn", "field", "box", "control", "item", "option", "click",
    "press", "tap", "hit", "select", "quickly", "when", "appears", "flashes", "visible",
    "screen", "window", "emit", "done",
})
_OPTION_LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWX"  # 24 AX candidates; Y=DONE, Z=ESCALATE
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


def _interactive_elements(ax: list[dict[str, Any]]) -> list[dict[str, Any]]:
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
    return chosen[:MAX_CHOICE_CANDIDATES]


def _softmax(logits: dict[str, float], temperature: float = 1.0) -> dict[str, float]:
    if not logits:
        return {}
    inv_t = 1.0 / max(temperature, 1e-6)
    max_v = max(logits.values())
    exps = {k: math.exp((v - max_v) * inv_t) for k, v in logits.items()}
    total = sum(exps.values()) or 1.0
    return {k: v / total for k, v in exps.items()}


def _has_secure_or_injection(frame: dict[str, Any] | None, ax: list[dict[str, Any]]) -> str | None:
    if int((frame or {}).get("redacted_count") or 0) > 0:
        return "escalate:secure_field"
    if (frame or {}).get("focused_role") == "AXSecureTextField":
        return "escalate:secure_field"
    texts: list[str] = []
    for el in ax:
        if el.get("role") == "AXSecureTextField":
            return "escalate:secure_field"
        lbl = _ax_label(el)
        if lbl:
            texts.append(lbl)
    if detect_prompt_injection("\n".join(texts)):
        return "escalate:prompt_injection"
    return None


def _check_single_click_completed(
    task: str,
    ax: list[dict[str, Any]],
    history: list[str] | tuple[str, ...],
) -> bool:
    """Return True if a prior System-1 single-click already removed its target."""
    if len(history) != 1:
        return False
    prev = history[0]
    if "-> ok" not in prev or not prev.startswith("CLICK_AX "):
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


def _build_choice_prompt(
    task: str,
    frame: dict[str, Any] | None,
    candidates: list[dict[str, Any]],
    history: list[str] | tuple[str, ...],
) -> tuple[str, dict[str, Action | None]]:
    """Build a compact single-token choice prompt mapping letters to actions."""
    app = str((frame or {}).get("app") or "unknown")
    modal = bool((frame or {}).get("modal_open", False))
    clean_task = _strip_done_suffix(task)
    lines = [
        f"Task: {clean_task or task}",
        f"App: {app} | modal_open={modal}",
    ]
    if history:
        lines.append("History: " + " ; ".join(history[-3:]))
    lines.append("Choices (reply with ONE letter only):")
    mapping: dict[str, Action | None] = {}
    for letter, el in zip(_OPTION_LETTERS, candidates, strict=False):
        ax_id = int(el["id"])
        role = str(el.get("role") or "")
        label = _ax_label(el)[:60]
        box = el.get("box") or el.get("bbox")
        box_s = f" {box}" if box else ""
        lines.append(f"{letter}: CLICK_AX {ax_id} ({role} {label!r}{box_s})")
        mapping[letter] = Action(op="CLICK_AX", id=ax_id)
    if history:
        lines.append("Y: DONE (task is already complete)")
        mapping["Y"] = Action(op="DONE", text="system1_done")
    lines.append("Z: ESCALATE (needs typing, multi-step planning, vision, or uncertain)")
    mapping["Z"] = None
    lines.append("Answer:")
    return "\n".join(lines), mapping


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
        block_re = _TYPING_TASK_RE if allow_multi_step else _COMPLEX_TASK_RE
        if block_re.search(clean_task):
            return None, "escalate:complex_or_typing_task", None
        if history:
            if _check_single_click_completed(task, ax, history):
                return None, "system1_target_completed", Action(op="DONE", text="system1_done")
            if not allow_multi_turn:
                return None, "escalate:multi_turn", None
        candidates = _interactive_elements(ax)
        if not candidates:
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
        if top_p < self.threshold:
            return self._abstain(t0, f"escalate:confidence={top_p:.2f}<{self.threshold:.2f}", probs)
        if margin < self.margin:
            return self._abstain(t0, f"escalate:ambiguous_margin={margin:.2f}", probs)

        return System1Decision(
            action=Action(op="CLICK_AX", id=id_map[top_key]),
            confidence=top_p,
            margin=margin,
            latency_ms=(time.perf_counter() - t0) * 1000.0,
            backend=self.backend,
            reason=f"lexical_hit:{top_key}",
            scores={k: round(v, 4) for k, v in ranked[:5]},
            model=self.model,
        )


class MLXSinglePassScorer(BaseSystem1Scorer):
    """Local Apple Silicon MLX single-forward-pass logit choice scorer.

    Runs ONE forward pass (no autoregressive ``generate()`` loop) over the prompt
    and reads calibrated probabilities strictly over the candidate choice token IDs.
    """

    backend = "mlx"

    def __init__(
        self,
        *,
        model: str | None = None,
        threshold: float = DEFAULT_CONFIDENCE_THRESHOLD,
        margin: float = DEFAULT_MARGIN_THRESHOLD,
    ) -> None:
        super().__init__(threshold=threshold, margin=margin)
        self.model = assert_local_open_weights_model(model or DEFAULT_MLX_MODEL)
        self._mlx_model: Any = None
        self._tokenizer: Any = None
        self._mx: Any = None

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
        self._mlx_model, self._tokenizer = load(self.model)

    def _option_token_id(self, token_text: str) -> int | None:
        tok = self._tokenizer
        ids = tok.encode(token_text, add_special_tokens=False)
        if not ids:
            return None
        return int(ids[-1])

    def _single_pass_probs(self, prompt: str, options: list[str]) -> dict[str, float]:
        self._ensure_loaded()
        mx = self._mx
        tok = self._tokenizer
        if hasattr(tok, "apply_chat_template"):
            try:
                formatted = tok.apply_chat_template(
                    [
                        {
                            "role": "system",
                            "content": (
                                "You are a single-token UI decision classifier. "
                                "Reply with exactly one option token."
                            ),
                        },
                        {"role": "user", "content": prompt},
                    ],
                    tokenize=False,
                    add_generation_prompt=True,
                )
            except Exception:  # noqa: BLE001
                formatted = prompt
        else:
            formatted = prompt

        input_ids = mx.array([tok.encode(formatted)])
        logits = self._mlx_model(input_ids)
        last_logits = logits[0, -1, :]
        option_logits: dict[str, float] = {}
        for opt in options:
            tid = self._option_token_id(opt)
            if tid is not None:
                option_logits[opt] = float(last_logits[tid].item())
        return _softmax(option_logits, temperature=1.0)

    async def warmup(self) -> None:
        """Load MLX weights and run one tiny forward pass to compile Metal shaders."""
        def _warm() -> None:
            self._ensure_loaded()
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
            task, frame, ax_list, history, allow_multi_turn=True, allow_multi_step=True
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

        prompt, mapping = _build_choice_prompt(task, frame, candidates, history)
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
                {
                    "role": "system",
                    "content": (
                        "You are a single-token UI decision classifier. "
                        "Reply with exactly one option letter."
                    ),
                },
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
            task, frame, ax_list, history, allow_multi_turn=True, allow_multi_step=True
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

        prompt, mapping = _build_choice_prompt(task, frame, candidates, history)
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


def create_system1(
    mode: str | None = "off",
    *,
    model: str | None = None,
    base_url: str | None = None,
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
        return MLXSinglePassScorer(model=model, threshold=threshold, margin=margin)
    return OpenAICompatSinglePassScorer(
        model=model, base_url=base_url, threshold=threshold, margin=margin, client=client
    )
