"""Zero-model local command router (<5ms) for common deterministic commands."""

from __future__ import annotations

import re
import time
from dataclasses import dataclass

from .protocol import Action

SCROLL_DEFAULT_DELTA = 3
SCROLL_MAX_DELTA = 99
MAX_FASTPATH_LEN = 200

_SCROLL_RE = re.compile(r"^scroll\s+(up|down)(?:\s+([1-9]\d{0,2}))?$")
_FOCUS_RE = re.compile(r"^focus\s+([A-Za-z0-9][A-Za-z0-9 ._\-+]{0,63})$", re.IGNORECASE)
_FOCUS_FORBIDDEN = frozenset(
    {
        "and", "then", "or", "with", "to", "for", "from", "into", "in", "on",
        "run", "click", "delete", "close", "open", "type", "press", "pay",
        "copy", "paste", "scroll", "undo", "stop", "rm", "sudo", "panel",
    }
)
_STOP_WORDS = frozenset({"stop", "halt", "cancel", "abort"})
_SIMPLE: dict[str, Action] = {
    "go back": Action(op="HOTKEY", key="cmd+left"),
    "back": Action(op="HOTKEY", key="cmd+left"),
    "undo": Action(op="HOTKEY", key="cmd+z"),
    "copy": Action(op="HOTKEY", key="cmd+c"),
    "paste": Action(op="HOTKEY", key="cmd+v"),
}


@dataclass(frozen=True)
class FastPathMatch:
    """Matched zero-model local command result."""

    actions: tuple[Action, ...]
    control: str | None = None  # "stop" when the user asked to halt
    latency_ms: float = 0.0

    @property
    def matched(self) -> bool:
        return bool(self.actions) or self.control is not None


def match_fastpath(text: str) -> FastPathMatch | None:
    """Return a deterministic action match for simple local commands, else ``None``."""
    t0 = time.perf_counter()
    if not text or len(text) > MAX_FASTPATH_LEN:
        return None
    stripped = text.strip(" \t")
    if not stripped or any(ord(c) < 32 and c != "\t" for c in stripped):
        return None
    original = " ".join(stripped.split())
    norm = original.lower().rstrip(".!?")

    def _done(actions: tuple[Action, ...], control: str | None = None) -> FastPathMatch:
        return FastPathMatch(
            actions=actions, control=control, latency_ms=(time.perf_counter() - t0) * 1000.0
        )

    if norm in _STOP_WORDS:
        return _done((), control="stop")

    if norm in _SIMPLE:
        return _done((_SIMPLE[norm],))

    m = _SCROLL_RE.match(norm)
    if m:
        direction, count_s = m.group(1), m.group(2)
        count = int(count_s) if count_s else 1
        delta = min(SCROLL_MAX_DELTA, max(1, count) * SCROLL_DEFAULT_DELTA)
        if direction == "down":
            delta = -delta
        return _done((Action(op="SCROLL", x=500, y=500, delta=delta),))

    m = _FOCUS_RE.match(original)
    if m:
        target = m.group(1).strip()
        words = target.lower().split()
        if 1 <= len(words) <= 4 and not any(w in _FOCUS_FORBIDDEN for w in words):
            return _done((Action(op="FOCUS", text=target),))

    return None
