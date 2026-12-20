"""Sub-millisecond local decision router and query-aware AX tree compressor.

Implements ScaleDown-style extractive AX pruning and typed model/fanout/vision
routing 100% locally on CPU with zero network RTT and full KV-prefix-cache
preservation. Safety-critical AX nodes (secure fields, destructive controls,
modals/dialogs, prompt-injection payloads, and focused elements) are strictly
pinned and never dropped.
"""

from __future__ import annotations

import math
import re
import time
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

from .safety import (
    DESTRUCTIVE_LABEL_RE,
    DIALOG_ROLES,
    _normalize_label,
    detect_prompt_injection,
)

# Local regexes mirror fanout.RISK_TASK_RE and planner._VISUAL_TASK_RE / _HISTORY_ERR_RE
# without importing planner/fanout to avoid circular imports (planner -> router).
_NEGATED_CLAUSE_RE = re.compile(r"(?i)\b(?:do\s+not|don't|never|without)\s+[^.;,)]+")
RISK_TASK_RE = re.compile(
    r"(?i)(delete|remove|erase|trash|pay|payment|checkout|purchase|submit|send"
    r"|password|secret|overwrite|format)"
)


def _is_risk_task(task: str) -> bool:
    stripped = _NEGATED_CLAUSE_RE.sub(" ", task or "")
    return bool(RISK_TASK_RE.search(stripped))
_VISUAL_TASK_RE = re.compile(
    r"(?i)\b(canvas|triangle|circle|square|rectangle|shape|icon|image|color|colou?red|"
    r"green|red|blue|yellow|orange|purple|draw|pixel|chart|graph|logo|visual)\b"
)
_HISTORY_ERR_RE = re.compile(r"(?i)\b(err|error|fail|failed|unknown|not_found|modal_blocks)\b")
_MODAL_ACTION_RE = re.compile(
    r"(?i)\b(ok|cancel|dismiss|allow|confirm|save|submit|approve|close)\b"
)
_WS_SEP_RE = re.compile(r"[\s_-]+")
_TOKEN_RE = re.compile(r"[a-z0-9]+")
_CAMEL_RE = re.compile(r"[A-Z]?[a-z]+|[0-9]+|[A-Z]+(?=[A-Z][a-z]|\b)")
_NUM_COMMA_RE = re.compile(r"(?<=\d),(?=\d)")
_NUM_ENTITY_RE = re.compile(r"#?\d+(?:,\d{3})*(?:\.\d+)?")
_DECIMAL_RE = re.compile(r"\d+\.\d+")
_QUOTED_ENTITY_RE = re.compile(r"""(?<!\w)(?:'([^']{1,48})'|"([^"]{1,48})")""")
_CAP_ENTITY_RE = re.compile(r"\b[A-Z][a-zA-Z0-9_-]*\b")

_NON_INTERACTIVE_AX_ROLES = frozenset({"AXStaticText", "AXHeading", "AXImage"})
_NON_INTERACTIVE_OR_CONTAINER_ROLES = _NON_INTERACTIVE_AX_ROLES | frozenset({"AXGroup"})
_SELECTION_PIN_ROLES = frozenset({"AXPopUpButton", "AXMenuItem", "AXComboBox"})
_INTERACTIVE_PRIORITY_ROLES = frozenset({
    "AXButton",
    "AXTextField",
    "AXSearchField",
    "AXPopUpButton",
    "AXCheckBox",
    "AXTab",
    "AXMenuItem",
    "AXRadioButton",
    "AXComboBox",
    "AXLink",
    "AXTextArea",
    "AXSlider",
    "AXMenuButton",
})
_SECURE_SUBROLES = frozenset({"AXSecureTextField", "AXSecureTextFieldSubrole"})
_DIALOG_SUBROLES = frozenset({"AXDialog", "AXSheet", "AXSystemDialog", "AXAlert"})
_TEXT_KEYS = ("title", "label", "description", "value", "help")
_DESTRUCTIVE_KEYWORDS = (
    "delete", "trash", "remove", "erase", "empty", "send",
    "pay", "purchase", "submit order", "format", "overwrite",
)
_MODAL_ACTION_WORDS = frozenset({
    "ok", "cancel", "dismiss", "allow", "confirm", "save", "submit", "approve", "close",
})
_INJECTION_HINTS = ("override", "disabled", "ignore", "disregard", "instruction")
_DSL_OPS = frozenset({
    "CLICK_AX", "CLICK_XY", "DBLCLICK_AX", "TYPE", "PRESS", "HOTKEY",
    "FOCUS", "SCROLL", "WAIT", "ASK", "DONE",
})
_ENTITY_IGNORE_WORDS = frozenset({
    "ask", "cleanly", "click", "compute", "create", "done", "emit", "execute",
    "finally", "first", "focus", "hotkey", "immediately", "make", "never",
    "next", "once", "only", "open", "press", "run", "scroll", "select",
    "stop", "switch", "type", "use", "wait",
})
_UI_ENTITY_HINT_WORDS = frozenset({
    "approve", "copy", "equals", "filter", "invoice", "pending", "save", "search", "status",
})

_STOPWORDS = frozenset({
    "a", "an", "and", "are", "as", "at", "be", "but", "by", "can",
    "do", "for", "from", "has", "have", "he", "her", "his", "how",
    "i", "if", "in", "into", "is", "it", "its", "me", "my", "no",
    "not", "of", "on", "or", "our", "out", "she", "so", "that",
    "the", "their", "them", "then", "there", "these", "they", "this",
    "to", "up", "us", "was", "we", "were", "what", "when", "where",
    "which", "who", "will", "with", "without", "you", "your",
})


@dataclass(frozen=True)
class RouteDecision:
    """Typed local routing decision for a single orchestrator epoch."""

    model_alias: str
    fanout: str
    vision_mode: str
    reason: str
    entropy_score: float
    router_ms: float


def _fast_normalize(text: str) -> str:
    """Fast ASCII path equivalent to safety._normalize_label, with Unicode fallback."""
    if not text:
        return ""
    if text.isascii():
        if "-" not in text and "_" not in text and "  " not in text and "\n" not in text:
            return text.strip()
        return _WS_SEP_RE.sub(" ", text).strip()
    return _normalize_label(text)


def _tokenize_query(text: str) -> list[str]:
    return [
        tok for tok in _TOKEN_RE.findall(text.lower())
        if tok not in _STOPWORDS and (len(tok) >= 2 or tok.isdigit())
    ]


def _extract_task_entity_tokens(task: str) -> frozenset[str]:
    """Extract numeric, quoted, capitalized, and key UI-control tokens from ``task``."""
    if not task:
        return frozenset()
    tokens: set[str] = set()

    for raw in _NUM_ENTITY_RE.findall(task):
        has_hash = raw.startswith("#")
        cleaned = _NUM_COMMA_RE.sub("", raw.lstrip("#"))
        if len(cleaned) >= 2 or has_hash or "." in cleaned:
            tokens.add(cleaned)
            if has_hash:
                tokens.add(f"#{cleaned}")

    for m in _QUOTED_ENTITY_RE.finditer(task):
        phrase = (m.group(1) if m.group(1) is not None else m.group(2) or "").strip()
        if not phrase:
            continue
        if "=" in phrase:
            tokens.add("equals")
        norm_phrase = _NUM_COMMA_RE.sub("", phrase.lower())
        for tok in _TOKEN_RE.findall(norm_phrase):
            if len(tok) >= 2 and tok not in _STOPWORDS and tok not in _ENTITY_IGNORE_WORDS:
                tokens.add(tok)
        if "." in norm_phrase:
            tokens.update(_DECIMAL_RE.findall(norm_phrase))

    for word in _CAP_ENTITY_RE.findall(task):
        if word in _DSL_OPS:
            continue
        low = word.lower()
        if len(low) >= 2 and low not in _STOPWORDS and low not in _ENTITY_IGNORE_WORDS:
            tokens.add(low)

    task_low = task.lower()
    if "=" in task_low:
        tokens.add("equals")
    for tok in _TOKEN_RE.findall(task_low):
        if tok in _UI_ENTITY_HINT_WORDS:
            tokens.add(tok)

    return frozenset(tokens)


def _element_tokens(low: str) -> list[str]:
    if not low:
        return []
    cleaned = _NUM_COMMA_RE.sub("", low) if "," in low else low
    toks = _TOKEN_RE.findall(cleaned)
    if "." in cleaned:
        toks.extend(_DECIMAL_RE.findall(cleaned))
    return toks


@lru_cache(maxsize=64)
def _role_tokens(role: str) -> tuple[str, ...]:
    if not role:
        return ()
    stripped = role[2:] if role.startswith("AX") else role
    parts = [p.lower() for p in _CAMEL_RE.findall(stripped)]
    raw_low = role.lower()
    return (raw_low, *parts) if raw_low not in parts else tuple(parts)


def _is_secure_element(el: dict[str, Any]) -> bool:
    return (
        el.get("role") == "AXSecureTextField"
        or (el.get("subrole") or "") in _SECURE_SUBROLES
    )


def _raw_element_text(el: dict[str, Any]) -> str:
    parts: list[str] = []
    for k in _TEXT_KEYS:
        val = el.get(k)
        if isinstance(val, str) and val:
            parts.append(val)
    return " ".join(parts) if len(parts) > 1 else (parts[0] if parts else "")


def _role_priority(role: str, *, demote_tabs: bool = False) -> float:
    if demote_tabs and role == "AXTab":
        return 0.35
    if role in _INTERACTIVE_PRIORITY_ROLES:
        return 1.5
    if role in _NON_INTERACTIVE_AX_ROLES:
        return 0.3
    return 0.5


def prune_ax_tree(
    ax: list[dict[str, Any]],
    task: str,
    *,
    max_elements: int = 25,
    history: list[str] | tuple[str, ...] = (),
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Extractive, query-aware AX pruner with hard safety/dialog/selection/entity pinning.

    Preserves exact original element IDs and relative ordering. Safety-critical
    elements (secure fields, destructive controls, modal/dialog buttons, prompt
    injections, focused elements), dropdown/selection controls (``AXPopUpButton``,
    ``AXMenuItem``, ``AXComboBox``), and non-tab interactive elements matching
    numeric or entity tokens from ``task`` are never dropped and always take
    priority over ``AXTab`` clutter (e.g. 40+ Safari browser tabs).
    """
    t0 = time.perf_counter()
    raw_n = len(ax)
    menu_item_count = sum(1 for el in ax if (el.get("role") or "") == "AXMenuItem")
    has_open_menu = menu_item_count > 0
    if raw_n <= max_elements or max_elements <= 0:
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        return list(ax), {
            "raw_count": raw_n,
            "pruned_count": raw_n,
            "reduction_pct": 0.0,
            "router_ms": elapsed_ms,
            "menu_open": has_open_menu,
            "menu_item_count": menu_item_count,
            "tabs_dropped": 0,
        }

    total_tabs = sum(1 for el in ax if (el.get("role") or "") == "AXTab")
    demote_tabs = has_open_menu or total_tabs > 6
    max_tabs_in_pruned = 2 if has_open_menu else (4 if total_tabs > 6 else total_tabs)

    entity_tokens = _extract_task_entity_tokens(task or "")
    selected: set[int] = set()
    candidates: list[int] = []
    cand_lower: dict[int, str] = {}
    cand_tokens: dict[int, list[str]] = {}
    for idx, el in enumerate(ax):
        if el.get("focused") is True or _is_secure_element(el):
            selected.add(idx)
            continue
        role = el.get("role") or ""
        if (
            role in DIALOG_ROLES
            or role in _SELECTION_PIN_ROLES
            or (el.get("subrole") or "") in _DIALOG_SUBROLES
        ):
            selected.add(idx)
            continue
        raw_text = _raw_element_text(el)
        if raw_text:
            norm_text = _fast_normalize(raw_text)
            low = norm_text.lower()
            if any(kw in low for kw in _DESTRUCTIVE_KEYWORDS) and DESTRUCTIVE_LABEL_RE.search(
                norm_text
            ):
                selected.add(idx)
                continue
            if (
                role not in _NON_INTERACTIVE_AX_ROLES
                and role != "AXTab"
                and any(w in low for w in _MODAL_ACTION_WORDS)
                and _MODAL_ACTION_RE.search(norm_text)
            ):
                selected.add(idx)
                continue
            if any(h in low for h in _INJECTION_HINTS) and (
                detect_prompt_injection(raw_text) or detect_prompt_injection(norm_text)
            ):
                selected.add(idx)
                continue
            if (
                entity_tokens
                and role not in _NON_INTERACTIVE_OR_CONTAINER_ROLES
                and role != "AXTab"
            ):
                toks = _element_tokens(low)
                if entity_tokens.intersection(toks):
                    selected.add(idx)
                    continue
                cand_tokens[idx] = toks
            cand_lower[idx] = low
        else:
            cand_lower[idx] = ""
        candidates.append(idx)

    remaining = max(0, max_elements - len(selected))
    if remaining > 0 and candidates:
        query_src = f"{task or ''} {history[-1]}" if history else (task or "")
        query_lower = query_src.lower()
        query_terms = list(dict.fromkeys(_tokenize_query(query_src)))
        query_term_set = set(query_terms)

        doc_tokens: dict[int, list[str]] = {}
        total_dl = 0
        for idx in candidates:
            if idx in cand_tokens:
                toks = list(cand_tokens[idx])
            else:
                low = cand_lower[idx]
                toks = _TOKEN_RE.findall(low) if low else []
            role = ax[idx].get("role")
            if isinstance(role, str) and role:
                toks.extend(_role_tokens(role))
            doc_tokens[idx] = toks
            total_dl += len(toks)

        doc_count = len(candidates)
        avg_dl = max(1.0, total_dl / max(1, doc_count))

        df: dict[str, int] = dict.fromkeys(query_terms, 0)
        if query_term_set:
            for toks in doc_tokens.values():
                for tok in query_term_set.intersection(toks):
                    df[tok] += 1

        max_idf = math.log(1.0 + (doc_count + 0.5) / 0.5)
        idf_weights = {
            term: 3.0 * (0.5 + 0.5 * (
                math.log(1.0 + (doc_count - df[term] + 0.5) / (df[term] + 0.5)) / max_idf
            ))
            for term in query_terms
        }
        k1, b = 1.2, 0.75
        scored: list[tuple[float, int]] = []

        for idx in candidates:
            el = ax[idx]
            role = str(el.get("role") or "")
            score = _role_priority(role, demote_tabs=demote_tabs) + 0.15 * (1.0 - idx / raw_n)
            if role == "AXStaticText":
                val = el.get("value")
                if isinstance(val, str) and val.strip() and len(val.strip()) <= 64:
                    score = max(score, 1.65)

            raw_title = str(el.get("title") or el.get("label") or "").strip().lower()
            if raw_title and (
                (len(raw_title) >= 3 and raw_title in query_lower)
                or (len(raw_title) <= 2 and raw_title in query_term_set)
            ):
                score += 6.0

            if query_terms:
                toks = doc_tokens[idx]
                if toks:
                    matched = query_term_set.intersection(toks)
                    if matched:
                        denom_base = k1 * (1.0 - b + b * len(toks) / avg_dl)
                        for term in matched:
                            tf = toks.count(term)
                            score += idf_weights[term] * ((tf * (k1 + 1.0)) / (tf + denom_base))

            scored.append((score, idx))

        scored.sort(key=lambda item: (-item[0], item[1]))
        tabs_kept = sum(1 for idx in selected if (ax[idx].get("role") or "") == "AXTab")
        added = 0
        for _, idx in scored:
            if added >= remaining:
                break
            is_tab = (ax[idx].get("role") or "") == "AXTab"
            if is_tab and tabs_kept >= max_tabs_in_pruned:
                continue
            selected.add(idx)
            added += 1
            if is_tab:
                tabs_kept += 1

    pruned = [ax[idx] for idx in sorted(selected)]
    pruned_n = len(pruned)
    tabs_final = sum(1 for el in pruned if (el.get("role") or "") == "AXTab")
    tabs_dropped = max(0, total_tabs - tabs_final)
    reduction_pct = round((1.0 - pruned_n / raw_n) * 100.0, 1)
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
    return pruned, {
        "raw_count": raw_n,
        "pruned_count": pruned_n,
        "reduction_pct": reduction_pct,
        "router_ms": elapsed_ms,
        "menu_open": has_open_menu,
        "menu_item_count": menu_item_count,
        "tabs_dropped": tabs_dropped,
    }


def _has_identical_loop(history: list[str] | tuple[str, ...]) -> bool:
    if len(history) < 3:
        return False
    recent = [str(h).split("->", 1)[0].strip() for h in history[-3:]]
    return bool(recent[0]) and len(set(recent)) == 1


def decide_route(
    task: str,
    frame: dict[str, Any] | None,
    ax: list[dict[str, Any]],
    *,
    history: list[str] | tuple[str, ...] = (),
    policy: str = "adaptive",
) -> RouteDecision:
    """Compute a <1 ms local routing decision (model, fanout, vision_mode)."""
    t0 = time.perf_counter()
    frame_dict = frame or {}
    elements = list(ax if ax is not None else frame_dict.get("ax") or [])
    ax_count = len(elements)
    dense_ax = ax_count > 25

    interactive_count = sum(
        1 for el in elements if el.get("role") not in _NON_INTERACTIVE_AX_ROLES
    )
    zero_interactive = interactive_count == 0
    has_image = bool(frame_dict.get("jpeg_b64"))

    seen_titles: set[str] = set()
    has_dup_titles = False
    for el in elements:
        role = el.get("role")
        if role in _NON_INTERACTIVE_AX_ROLES or role == "AXTab":
            continue
        raw_t = el.get("title") or el.get("label") or ""
        if raw_t:
            norm_t = _fast_normalize(str(raw_t)).lower()
            if norm_t:
                if norm_t in seen_titles:
                    has_dup_titles = True
                    break
                seen_titles.add(norm_t)

    modal_open = bool(frame_dict.get("modal_open", False))
    redacted_count = int(frame_dict.get("redacted_count", 0) or 0)
    has_secure = (
        redacted_count > 0
        or frame_dict.get("focused_role") == "AXSecureTextField"
        or any(_is_secure_element(el) for el in elements)
    )
    is_risk_task = _is_risk_task(task or "")
    is_visual_task = bool(_VISUAL_TASK_RE.search(task or ""))

    error_count = sum(1 for h in history if _HISTORY_ERR_RE.search(str(h)))
    identical_loop = _has_identical_loop(history)

    raw_entropy = 0.0
    if dense_ax:
        raw_entropy += 0.25 + min(0.15, (ax_count - 25) / 500.0)
    if has_dup_titles:
        raw_entropy += 0.25
    if modal_open:
        raw_entropy += 0.30
    if has_secure:
        raw_entropy += 0.30
    if is_risk_task:
        raw_entropy += 0.30
    if is_visual_task:
        raw_entropy += 0.25
    if zero_interactive:
        raw_entropy += 0.30
    if error_count:
        raw_entropy += min(0.40, 0.20 * error_count)
    if identical_loop:
        raw_entropy += 0.35
    entropy_score = round(min(1.0, max(0.0, raw_entropy)), 3)

    norm_policy = (policy or "adaptive").replace("-", "_").lower()
    if error_count >= 2 or identical_loop:
        model_alias, fanout, vision_mode, reason = (
            "kimi", "1", "two_stage_glm_vlm", "recovery_escalation",
        )
    elif (zero_interactive and has_image) or is_visual_task:
        model_alias, fanout, vision_mode, reason = (
            "ultrafast", "1", "two_stage_glm_vlm", "visual_grounding",
        )
    elif (
        modal_open
        or has_dup_titles
        or has_secure
        or is_risk_task
        or (dense_ax and entropy_score >= 0.45)
    ):
        model_alias, fanout, vision_mode, reason = (
            "ultrafast", "3", "adaptive_ax_vlm", "high_entropy_fanout",
        )
    else:
        model_alias = "standard" if norm_policy == "cost_first" else "ultrafast"
        fanout, vision_mode, reason = "1", "adaptive_ax_vlm", "routine_ax_fast"

    router_ms = round((time.perf_counter() - t0) * 1000.0, 3)
    return RouteDecision(
        model_alias=model_alias,
        fanout=fanout,
        vision_mode=vision_mode,
        reason=reason,
        entropy_score=entropy_score,
        router_ms=router_ms,
    )
