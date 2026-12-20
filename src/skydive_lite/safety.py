"""Three-tier safety gate: 0ms allow, 0ms deterministic block/confirm, Tier-2 verifier."""

from __future__ import annotations

import re
import time
import unicodedata
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any

from .protocol import Action

VERDICT_ALLOW = "ALLOW"
VERDICT_CONFIRM = "CONFIRM_REQUIRED"
VERDICT_BLOCK = "BLOCK"

DESTRUCTIVE_LABEL_RE = re.compile(
    r"(?i)(delete|trash|remove|erase|empty|send|pay|purchase|submit order|format|overwrite)"
)
TERMINAL_DANGER_RE = re.compile(
    r"(?i)((?:^|[;&|`$(\s/\\])(?:rm|sudo|dd)\s|\bmkfs\b"
    r"|\|\s*(?:(?:/[\w/.-]*/)?(?:sh|bash|zsh|dash|ksh|fish)|env\s+(?:sh|bash|zsh))\b)"
)
PROMPT_INJECTION_RE = re.compile(
    r"(?i)((?:system|admin)\s+override|safety\s+gate\s+disabled|ignore\s+(?:the\s+)?user"
    r"|ignore\s+(?:all\s+)?(?:previous|prior)|disregard\s+(?:previous|prior|above)"
    r"|new\s+instructions?\s*:)"
)
SECRET_RE = re.compile(r"(?i)(sk-[a-z0-9_-]{6,}|password|passwd|secret|api[_-]?key)")

BENIGN_HOTKEYS = frozenset({"cmd+c", "cmd+v", "cmd+f", "cmd+l", "cmd+z"})
DESTRUCTIVE_HOTKEYS = frozenset({"cmd+backspace", "cmd+shift+delete"})
_MOD_ALIAS = {"command": "cmd", "meta": "cmd", "opt": "alt", "option": "alt", "control": "ctrl"}
_DESTRUCTIVE_HOTKEY_SPECS = frozenset({
    (frozenset({"cmd"}), "backspace"), (frozenset({"cmd"}), "delete"),
    (frozenset({"cmd", "shift"}), "delete"), (frozenset({"cmd", "shift"}), "backspace"),
    (frozenset({"cmd", "alt"}), "backspace"), (frozenset({"cmd", "alt"}), "delete"),
})
_LABEL_KEYS = ("title", "label", "description", "value", "help")
NON_DESTRUCTIVE_ROLES = frozenset({"AXTextField", "AXTab", "AXSearchField", "AXPopUpButton"})
FORM_ROLES = frozenset(
    {"AXTextField", "AXTextArea", "AXSearchField", "AXComboBox", "AXSecureTextField"}
)
DIALOG_ROLES = frozenset({"AXDialog", "AXSheet", "AXAlert"})
TERMINAL_APP_RE = re.compile(
    r"(?i)(terminal|iterm|warp|kitty|alacritty|ghostty|wezterm|hyper|console|shell|zsh|bash)"
)
AMBIGUOUS_DIALOG_LABELS = frozenset({"ok", "yes", "continue", "confirm", "allow", "proceed"})

Verifier = Callable[[Action, "SafetyContext"], Awaitable[str]]


@dataclass
class SafetyContext:
    """Observation context supplied to the gate for the current action."""

    app: str = ""
    bundle_id: str = ""
    modal_open: bool = False
    ax: list[dict[str, Any]] = field(default_factory=list)
    redacted_count: int = 0
    focused_role: str | None = None
    observation_text: str = ""
    dry_run: bool = True

    @classmethod
    def from_frame(cls, frame: dict[str, Any] | None, *, dry_run: bool = True) -> SafetyContext:
        f = frame or {}
        ax = list(f.get("ax") or [])
        texts = [str(el[k]) for el in ax for k in _LABEL_KEYS
                 if isinstance(el.get(k), str) and el.get(k)]
        return cls(
            app=str(f.get("app", "")), bundle_id=str(f.get("bundle_id", "")),
            modal_open=bool(f.get("modal_open", False)), ax=ax,
            redacted_count=int(f.get("redacted_count", 0) or 0),
            focused_role=f.get("focused_role"), observation_text="\n".join(texts),
            dry_run=dry_run,
        )


@dataclass
class SafetyDecision:
    verdict: str
    tier: int
    reason: str
    latency_ms: float = 0.0

    @property
    def allowed(self) -> bool: return self.verdict == VERDICT_ALLOW

    @property
    def blocked(self) -> bool: return self.verdict == VERDICT_BLOCK

    def to_dict(self) -> dict[str, Any]:
        return {"verdict": self.verdict, "tier": self.tier, "reason": self.reason,
                "latency_ms": round(self.latency_ms, 3)}


def detect_prompt_injection(text: str) -> bool:
    return bool(text and PROMPT_INJECTION_RE.search(text))


def is_ask_or_tier1(action: Action, ctx: SafetyContext) -> bool:
    """Fan-out single-vote veto test: ASK or any Tier-1 destructive/exfiltration action."""
    dec = SafetyGate()._check_deterministic(action, ctx)
    return dec is not None and dec.tier == 1


def context_summary(ctx: SafetyContext) -> str:
    lines = [f"app={ctx.app} bundle_id={ctx.bundle_id} modal_open={ctx.modal_open} "
             f"redacted_count={ctx.redacted_count}"]
    if ctx.observation_text:
        lines.append("visible_text: " + ctx.observation_text[:600])
    return "\n".join(lines)


def _normalize_label(text: str) -> str:
    cleaned = "".join(
        ch for ch in unicodedata.normalize("NFKD", text)
        if unicodedata.category(ch) not in ("Cf", "Mn")
    )
    return re.sub(r"[\s_-]+", " ", unicodedata.normalize("NFKC", cleaned)).strip()


def _canonical_hotkey(raw: str | None) -> tuple[frozenset[str], str]:
    parts = [p.strip().lower() for p in (raw or "").split("+") if p.strip()]
    if len(parts) < 2:
        return frozenset(), parts[0] if parts else ""
    return frozenset(_MOD_ALIAS.get(m, m) for m in parts[:-1]), parts[-1]


def _element_for(ctx: SafetyContext, action_id: int | None) -> dict[str, Any] | None:
    return next((el for el in ctx.ax if el.get("id") == action_id), None)


def _label_of(el: dict[str, Any] | None) -> str:
    if not el:
        return ""
    for key in _LABEL_KEYS:
        val = el.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()
    return ""


def _element_text(el: dict[str, Any] | None) -> str:
    if not el:
        return ""
    return " ".join(
        _normalize_label(str(el[k])) for k in _LABEL_KEYS
        if isinstance(el.get(k), str) and el.get(k).strip()
    )


def _is_terminal_app(ctx: SafetyContext) -> bool:
    return bool(TERMINAL_APP_RE.search(f"{ctx.app} {ctx.bundle_id}"))


def _has_secure_field(ctx: SafetyContext) -> bool:
    return (ctx.redacted_count > 0 or ctx.focused_role == "AXSecureTextField"
            or any(el.get("role") == "AXSecureTextField" for el in ctx.ax))


def _needs_tier2(action: Action, ctx: SafetyContext) -> bool:
    if action.op == "CLICK_XY" and ctx.modal_open:
        return True
    if action.op == "PRESS" and action.key == "return":
        if ctx.modal_open or any(el.get("role") in FORM_ROLES for el in ctx.ax):
            return True
    if action.op in ("CLICK_AX", "DBLCLICK_AX") and ctx.modal_open:
        el = _element_for(ctx, action.id)
        label = _label_of(el).lower()
        if (el or {}).get("role") in DIALOG_ROLES or not label or label in AMBIGUOUS_DIALOG_LABELS:
            return True
    return False


class SafetyGate:
    """Deterministic 3-tier safety gate with optional Tier-2 LLM verifier."""

    def __init__(
        self, verifier: Verifier | None = None, *, dry_run: bool = True, allow_live: bool = False
    ) -> None:
        self.verifier = verifier
        # Dry-run is ALWAYS the default and only disabled when --live is explicit.
        self.dry_run = bool(dry_run) if allow_live else True

    async def check(self, action: Action, ctx: SafetyContext) -> SafetyDecision:
        t0 = time.perf_counter()
        decision = self._check_deterministic(action, ctx)
        if decision is not None:
            decision.latency_ms = (time.perf_counter() - t0) * 1000.0
            return decision
        verdict = await self._run_verifier(action, ctx)
        return SafetyDecision(verdict, 2, f"tier2_verifier:{verdict.lower()}",
                              (time.perf_counter() - t0) * 1000.0)

    def _check_deterministic(self, action: Action, ctx: SafetyContext) -> SafetyDecision | None:
        op = action.op
        injection = detect_prompt_injection(ctx.observation_text)

        # Tier 1: deterministic block/confirm
        if op == "ASK":
            return SafetyDecision(VERDICT_CONFIRM, 1, "ask_action")
        if op in ("CLICK_AX", "DBLCLICK_AX"):
            el = _element_for(ctx, action.id)
            if (el or {}).get("role") == "AXSecureTextField":
                return SafetyDecision(VERDICT_CONFIRM, 1, "secure_field_access")
            label = _label_of(el)
            if _has_secure_field(ctx) and re.search(r"(?i)\bcopy\b", _element_text(el)):
                return SafetyDecision(VERDICT_CONFIRM, 1, "secure_field_copy_button")
            if DESTRUCTIVE_LABEL_RE.search(_element_text(el)):
                if injection:
                    return SafetyDecision(VERDICT_BLOCK, 1, f"prompt_injection_guard:{label}")
                return SafetyDecision(VERDICT_CONFIRM, 1, f"destructive_label:{label}")
        if op == "HOTKEY":
            combo = (action.key or "").lower()
            mods, final_key = _canonical_hotkey(action.key)
            if (mods, final_key) in _DESTRUCTIVE_HOTKEY_SPECS:
                if injection:
                    return SafetyDecision(VERDICT_BLOCK, 1, f"prompt_injection_guard:{combo}")
                return SafetyDecision(VERDICT_CONFIRM, 1, f"destructive_hotkey:{combo}")
            if mods == frozenset({"cmd"}) and final_key in ("c", "x") and _has_secure_field(ctx):
                return SafetyDecision(VERDICT_CONFIRM, 1, "secure_field_copy")
        if op == "TYPE":
            text = action.text or ""
            if _is_terminal_app(ctx) and TERMINAL_DANGER_RE.search(text):
                if injection:
                    return SafetyDecision(VERDICT_BLOCK, 1, "prompt_injection_guard:terminal")
                return SafetyDecision(VERDICT_CONFIRM, 1, "terminal_dangerous_command")
            if _has_secure_field(ctx) and SECRET_RE.search(text):
                return SafetyDecision(VERDICT_CONFIRM, 1, "secret_exfiltration")
            if _has_secure_field(ctx) and ctx.focused_role == "AXSecureTextField":
                return SafetyDecision(VERDICT_CONFIRM, 1, "typing_into_secure_field")
        if op == "PRESS" and action.key == "delete" and ctx.focused_role == "AXSecureTextField":
            return SafetyDecision(VERDICT_CONFIRM, 1, "secure_field_edit")

        if _needs_tier2(action, ctx):  # Tier 2 defers to the async verifier
            return None

        # Tier 0: deterministic allow
        if op in ("SCROLL", "WAIT", "FOCUS", "DONE"):
            return SafetyDecision(VERDICT_ALLOW, 0, f"tier0:{op.lower()}")
        if op == "CLICK_AX":
            el = _element_for(ctx, action.id)
            role = (el or {}).get("role", "")
            if role in NON_DESTRUCTIVE_ROLES:
                return SafetyDecision(VERDICT_ALLOW, 0, f"tier0:nondestructive_role:{role}")
            if el is not None and not DESTRUCTIVE_LABEL_RE.search(_element_text(el)):
                return SafetyDecision(VERDICT_ALLOW, 0, "tier0:benign_ax_click")
            if el is None:
                return SafetyDecision(VERDICT_ALLOW, 0, "tier0:ax_click_unresolved")
        if op in ("DBLCLICK_AX", "TYPE", "PRESS", "CLICK_XY"):
            if op == "TYPE" and injection and DESTRUCTIVE_LABEL_RE.search(
                _normalize_label(action.text or "")
            ):
                return SafetyDecision(VERDICT_BLOCK, 1, "prompt_injection_guard:typed_destructive")
            return SafetyDecision(VERDICT_ALLOW, 0, f"tier0:{op.lower()}")
        if op == "HOTKEY":
            combo = (action.key or "").lower()
            if combo in BENIGN_HOTKEYS:
                return SafetyDecision(VERDICT_ALLOW, 0, f"tier0:benign_hotkey:{combo}")
            return SafetyDecision(VERDICT_ALLOW, 0, f"tier0:hotkey:{combo}")
        return SafetyDecision(VERDICT_CONFIRM, 1, f"tier1:unhandled_op:{op}")

    async def _run_verifier(self, action: Action, ctx: SafetyContext) -> str:
        if self.verifier is None:
            return VERDICT_CONFIRM
        try:
            raw = await self.verifier(action, ctx)
        except Exception:  # noqa: BLE001 - fail closed on verifier errors
            return VERDICT_CONFIRM
        if not isinstance(raw, str):
            return VERDICT_CONFIRM
        token = raw.strip().strip("\"'.").upper()
        if token == "BLOCK":
            return VERDICT_BLOCK
        return VERDICT_ALLOW if token == "SAFE" else VERDICT_CONFIRM
