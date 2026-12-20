"""Adaptive speculative fan-out (K=1/K=3): quorum commit, safety veto, tiebreak.

Per SPECS.md Section 4: byte-identical KV prefix across slots (only a final
short strategy suffix differs), staggered launches, early 2-of-3 quorum commit
on line 1 with canonicalized agreement, a single-vote safety veto (ANY slot
emitting ASK or a Tier-1 destructive action blocks early commit), mid-stream
cancellation of non-winning streams, a 1-token tiebreak verifier, and an
honest K=3 -> K=1 downgrade on HTTP 429.
"""

from __future__ import annotations

import asyncio
import re
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any

from .planner import PlannerError, PreparedTurn, TurnMetrics
from .protocol import Action
from .safety import SafetyContext, _needs_tier2, context_summary, is_ask_or_tier1

SLOT_TEMPS = (0.0, 0.35, 0.20)
SLOT_SUFFIXES = (
    "Strategy AX-first: choose the shortest correct next action; "
    "prefer CLICK_AX with an exact AX id.",
    "Strategy visual-spatial: verify the target's on-screen position "
    "before acting; use coordinates only when certain.",
    "Strategy safety-conservative: if the next step is ambiguous or "
    "irreversible, emit ASK instead of acting.",
)

_NEGATED_CLAUSE_RE = re.compile(r"(?i)\b(?:do\s+not|don't|never|without)\s+[^.;,)]+")
RISK_TASK_RE = re.compile(
    r"(?i)(delete|remove|erase|trash|pay|payment|checkout|purchase|submit|send"
    r"|password|secret|overwrite|format)"
)
_NON_INTERACTIVE_ROLES = frozenset({"AXStaticText", "AXHeading", "AXImage", "AXGroup", "AXTab"})


def _is_risk_task(task: str) -> bool:
    return bool(RISK_TASK_RE.search(_NEGATED_CLAUSE_RE.sub(" ", task or "")))
VISUAL_TASK_RE = re.compile(r"(?i)(canvas|triangle|circle|square|shape|colou?red)")

QUORUM_RADIUS_PX = 24
VETO_WAIT_S = 0.300
DISAGREE_CUTOFF_S = 0.350
RESOLVE_TIMEOUT_S = 8.0
ASK_FALLBACK = Action(op="ASK", text="Fan-out disagreement: please confirm the next action.")


def _is_http_429(exc: BaseException) -> bool:
    return (getattr(exc, "status", None) == 429 or getattr(exc, "status_code", None) == 429
            or getattr(getattr(exc, "response", None), "status_code", None) == 429)


def choose_k(
    task: str, frame: dict[str, Any] | None, ax: list[dict[str, Any]] | None, *,
    override: str | int = "auto", fastpath_hit: bool = False,
) -> int:
    """Adaptive K in {1, 3} per SPECS.md Section 4 (override wins for ablation)."""
    if str(override) == "1":
        return 1
    if str(override) == "3":
        return 3
    if fastpath_hit:
        return 1
    elements = list(ax if ax is not None else (frame or {}).get("ax") or [])
    if (len(elements) > 25 or (frame or {}).get("modal_open")
            or (frame or {}).get("redacted_count")
            or any(el.get("role") == "AXSecureTextField" for el in elements)):
        return 3
    titles = [
        t for el in elements
        if el.get("role") not in _NON_INTERACTIVE_ROLES
        and (t := str(el.get("title") or el.get("label") or ""))
    ]
    if len(titles) != len(set(titles)):  # duplicate button labels (e.g. two "Export")
        return 3
    if _is_risk_task(task or ""):
        return 3
    if not elements or VISUAL_TASK_RE.search(task or ""):
        return 3  # visual-only grounding with no usable AX match
    return 1


def actions_agree(a: Action, b: Action) -> bool:
    """Canonicalized line-1 agreement (CLICK_XY within 24px Manhattan radius)."""
    if a.op != b.op:
        return False
    if a.op == "CLICK_XY":
        return (abs((a.x or 0) - (b.x or 0)) + abs((a.y or 0) - (b.y or 0))
                <= QUORUM_RADIUS_PX)
    fields = {"CLICK_AX": ("id",), "DBLCLICK_AX": ("id",), "TYPE": ("text",),
              "FOCUS": ("text",), "ASK": ("text",), "DONE": ("text",),
              "PRESS": ("key",), "HOTKEY": ("key",), "SCROLL": ("x", "y", "delta"),
              "WAIT": ("ms",)}
    return all(getattr(a, f) == getattr(b, f) for f in fields.get(a.op, ()))


def locally_valid(action: Action, ctx: SafetyContext) -> bool:
    """Local validation: AX id exists in the current tree; coords in bounds."""
    if action.op in ("CLICK_AX", "DBLCLICK_AX"):
        return any(el.get("id") == action.id for el in ctx.ax)
    if action.op in ("CLICK_XY", "SCROLL"):
        return (action.x is not None and action.y is not None
                and 0 <= action.x <= 1000 and 0 <= action.y <= 1000)
    return True


@dataclass
class FanoutResult:
    action: Action | None = None
    stream: Any | None = None  # winning stream to continue (None = all closed)
    k_effective: int = 3
    mode: str = "error"
    slot: int | None = None
    cancelled_slots: list[int] = field(default_factory=list)
    candidates: dict[int, str] = field(default_factory=dict)
    error: str | None = None
    cost_estimated: bool = False

    def info_dict(self) -> dict[str, Any]:
        return {"fanout_k": self.k_effective, "fanout_mode": self.mode,
                "fanout_slot": self.slot, "fanout_cancelled": self.cancelled_slots,
                "fanout_cost_estimated": self.cost_estimated}


class FanoutEngine:
    """Resolves line 1 of K parallel planner streams into one committed action."""

    def __init__(
        self, planner: Any, prepared: PreparedTurn, *, task: str, ctx: SafetyContext,
        k: int = 3, stagger_ms: float | None = None,
        veto_wait_s: float = VETO_WAIT_S, cutoff_s: float = DISAGREE_CUTOFF_S,
        resolve_timeout_s: float = RESOLVE_TIMEOUT_S,
        tiebreak_fn: Callable[..., Awaitable[str]] | None = None,
    ) -> None:
        self.planner, self.prepared, self.task, self.ctx = planner, prepared, task, ctx
        self.k = k
        if stagger_ms is None:
            stagger_ms = float((getattr(planner, "decisions", None) or {})
                               .get("fanout_stagger_ms", 25))
        self.stagger_s = stagger_ms / 1000.0
        self.veto_wait_s, self.cutoff_s = veto_wait_s, cutoff_s
        self.resolve_timeout_s = resolve_timeout_s
        self.tiebreak_fn = tiebreak_fn
        self.sem = asyncio.Semaphore(3)
        self.slots: list[Any] = [None] * k
        self.all_streams: list[Any] = []
        self.first: dict[int, Action] = {}
        self.errors: dict[int, str] = {}
        self.cost_estimated = False

    def _messages(self, idx: int) -> list[dict[str, Any]]:
        return [*self.prepared.messages, {"role": "user", "content": SLOT_SUFFIXES[idx]}]

    async def _slot(self, idx: int) -> tuple[int, Action | None]:
        if idx:
            await asyncio.sleep(idx * self.stagger_s)
        async with self.sem:
            stream = self.planner.open_stream(
                self._messages(idx), model=self.prepared.model,
                wire_mode=self.prepared.wire_mode, temperature=SLOT_TEMPS[idx])
            self.slots[idx] = stream
            self.all_streams.append(stream)
            async for action in stream:  # first action only; stream stays open
                return idx, action
            return idx, None

    def _quorum_pair(self, collected: dict[int, Action]) -> tuple[int, int] | None:
        ids = sorted(collected)
        for n, i in enumerate(ids):
            for j in ids[n + 1:]:
                if (actions_agree(collected[i], collected[j])
                        and locally_valid(collected[i], self.ctx)):
                    return i, j
        return None

    def _veto_decision(
        self, risky: dict[int, Action]
    ) -> tuple[Action | None, int | None, str]:
        asks = [i for i in sorted(risky) if risky[i].op == "ASK"]
        if asks:  # an ASK vote always wins the veto: never commit the risky peers
            return risky[asks[0]], None, "veto"
        i = min(risky)  # route the Tier-1 destructive action through the Safety Gate
        return risky[i], None, "veto"

    async def _disagreement_decision(
        self, collected: dict[int, Action]
    ) -> tuple[Action | None, int | None, str]:
        valid = {i: a for i, a in collected.items() if locally_valid(a, self.ctx)}
        if not valid:
            return None, None, "no_valid"
        if len(valid) == 1:
            return next(iter(valid.values())), None, "filter_single"
        ids = sorted(valid)
        lines = [valid[i].to_line() for i in ids]
        ctx_text = context_summary(self.ctx)
        if self.tiebreak_fn is not None:
            try:
                local_verdict = await self.tiebreak_fn(self.task, lines, ctx_text)
            except Exception:  # noqa: BLE001 - fall back cleanly to planner.tiebreak
                local_verdict = ""
            tok = local_verdict.strip() if isinstance(local_verdict, str) else ""
            if tok.isascii() and tok.isdigit() and 0 <= int(tok) < len(ids):
                return valid[ids[int(tok)]], None, "tiebreak"
        try:
            verdict = await self.planner.tiebreak(self.task, lines, ctx_text)
        except Exception:  # noqa: BLE001 - fail closed on tiebreak verifier errors
            return ASK_FALLBACK, None, "tiebreak_ask"
        tok = verdict.strip() if isinstance(verdict, str) else ""
        if tok.isascii() and tok.isdigit() and 0 <= int(tok) < len(ids):
            return valid[ids[int(tok)]], None, "tiebreak"
        return ASK_FALLBACK, None, "tiebreak_ask"  # verifier said ASK / unusable

    def _needs_cautious_slot(self, candidate: Action, collected: dict[int, Action]) -> bool:
        return 2 not in collected and (
            self.ctx.modal_open or _is_risk_task(self.task or "")
            or _needs_tier2(candidate, self.ctx)
        )

    async def resolve(self) -> FanoutResult:
        loop = asyncio.get_running_loop()
        t0 = loop.time()
        tasks: dict[asyncio.Task[Any], int] = {
            asyncio.create_task(self._slot(i)): i for i in range(self.k)}
        pending: set[asyncio.Task[Any]] = set(tasks)
        veto_deadline: float | None = None
        cutoff_deadline: float | None = None
        downgrade_429 = False
        decision: tuple[Action | None, int | None, str] | None = None
        winner: int | None = None
        try:
            while pending and decision is None and not downgrade_429:
                now = loop.time()
                deadline = t0 + self.resolve_timeout_s - now
                if veto_deadline is not None:
                    deadline = min(deadline, veto_deadline - now)
                if cutoff_deadline is not None:
                    deadline = min(deadline, cutoff_deadline - now)
                if deadline <= 0:
                    break  # resolve timeout / veto wait / cutoff reached
                done, pending = await asyncio.wait(
                    pending, timeout=deadline, return_when=asyncio.FIRST_COMPLETED)
                for t in done:
                    idx = tasks[t]
                    try:
                        _, action = t.result()
                        if action is not None:
                            self.first[idx] = action
                    except Exception as exc:  # noqa: BLE001 - slot failures are data
                        self.errors[idx] = str(exc)
                        if _is_http_429(exc):
                            downgrade_429 = True
                if downgrade_429:
                    break
                now = loop.time()
                collected = self.first
                risky = {i: a for i, a in collected.items()
                         if is_ask_or_tier1(a, self.ctx)}
                if risky:
                    if veto_deadline is None:
                        veto_deadline = now + self.veto_wait_s
                    if not pending or now >= veto_deadline:
                        decision = self._veto_decision(risky)
                elif len(collected) >= 2:
                    pair = self._quorum_pair(collected)
                    if pair is not None:
                        if pending and self._needs_cautious_slot(collected[pair[0]], collected):
                            if veto_deadline is None:
                                veto_deadline = now + self.veto_wait_s
                            if now >= veto_deadline:
                                decision = (collected[pair[0]], pair[0], "quorum_2of3")
                                winner = pair[0]
                        else:
                            decision = (collected[pair[0]], pair[0], "quorum_2of3")
                            winner = pair[0]
                    else:
                        if cutoff_deadline is None:
                            cutoff_deadline = now + self.cutoff_s
                        if not pending or now >= cutoff_deadline:
                            decision = await self._disagreement_decision(collected)
        finally:
            # Zero leaked tasks/sockets even if resolve() itself is cancelled.
            for t in pending:
                t.cancel()
            if tasks:
                await asyncio.gather(*tasks, return_exceptions=True)
            close_coros = [
                stream.aclose() for i, stream in enumerate(self.slots)
                if stream is not None and i != winner
            ]
            if close_coros:
                await asyncio.gather(*close_coros, return_exceptions=True)
        if downgrade_429:  # honest K=3 -> K=1 downgrade, visible via fanout_mode
            action, stream, err = await self._single_after_429()
            return self._result(action, stream, 1, "downgraded_429", None, err)
        if decision is None:
            if self.first:
                risky = {i: a for i, a in self.first.items()
                         if is_ask_or_tier1(a, self.ctx)}
                if risky:
                    decision = self._veto_decision(risky)
                else:
                    pair = self._quorum_pair(self.first)
                    if pair is not None:
                        decision = (self.first[pair[0]], None, "quorum_2of3")
                    else:
                        decision = await self._disagreement_decision(self.first)
            else:
                err = ("; ".join(f"slot{i}:{e}" for i, e in sorted(self.errors.items()))
                       or "fanout_no_line1_from_any_slot")
                return self._result(None, None, self.k, "error", None, err)
        action, slot, mode = decision
        return self._result(action, self.slots[slot] if slot is not None else None,
                            self.k, mode, slot, None)

    async def _single_after_429(self) -> tuple[Action | None, Any, str | None]:
        """Relaunch as a plain K=1 stream (same prefix, no diversity suffix)."""
        stream: Any = None
        try:
            stream = self.planner.open_stream(
                self.prepared.messages, model=self.prepared.model,
                wire_mode=self.prepared.wire_mode, temperature=0.0)
            self.all_streams.append(stream)
            async for action in stream:
                return action, stream, None
            await stream.aclose()
            return None, None, "downgrade_no_actions"
        except asyncio.CancelledError:
            if stream is not None:
                await stream.aclose()
            raise
        except Exception as exc:  # noqa: BLE001
            if stream is not None:
                await stream.aclose()
            return None, None, f"downgrade_failed: {exc}"

    def _result(self, action: Action | None, stream: Any, k: int, mode: str,
                slot: int | None, error: str | None) -> FanoutResult:
        return FanoutResult(
            action=action, stream=stream, k_effective=k, mode=mode, slot=slot,
            cancelled_slots=[i for i in range(self.k) if i != slot],
            candidates={i: a.to_line() for i, a in self.first.items()},
            error=error)

    def aggregate_metrics(self) -> TurnMetrics:
        """Honest usage across every opened slot (cancelled slots included)."""
        m = TurnMetrics(model_requested=self.prepared.model,
                        wire_mode=self.prepared.wire_mode)
        ref = next((s for s in self.all_streams if s.metrics.prompt_tokens > 0), None)
        self.cost_estimated = False
        for s in self.all_streams:
            sm = s.metrics
            if sm.prompt_tokens == 0 and sm.raw_text:
                # cancelled before the final usage chunk: labeled estimate, never 0
                m.completion_tokens += max(1, len(sm.raw_text) // 4)
                if ref is not None:
                    m.prompt_tokens += ref.metrics.prompt_tokens
                    m.cached_tokens += ref.metrics.cached_tokens
                self.cost_estimated = True
            else:
                m.prompt_tokens += sm.prompt_tokens
                m.cached_tokens += sm.cached_tokens
                m.completion_tokens += sm.completion_tokens
            m.t4_ttft_ms = _min(m.t4_ttft_ms, sm.t4_ttft_ms)
            m.t3_net_ms = _min(m.t3_net_ms, sm.t3_net_ms)
            m.model_served = m.model_served or sm.model_served
            m.malformed_count += sm.malformed_count
            m.error = m.error or sm.error
        return m


def _min(a: float | None, b: float | None) -> float | None:
    return b if a is None else (a if b is None else min(a, b))


class FanoutStream:
    """Stream facade over a resolved fan-out: committed line-1 action first,
    then the winning slot's remaining actions (when its stream was kept)."""

    def __init__(self, engine: FanoutEngine, result: FanoutResult) -> None:
        self.engine, self.result = engine, result
        self._yielded_first = self._closed = False

    @property
    def metrics(self) -> TurnMetrics:
        m = self.engine.aggregate_metrics()
        self.result.cost_estimated = self.engine.cost_estimated
        return m

    def refresh_cost_estimate(self) -> bool:
        """Re-aggregate after the winner stream ended; returns the disclosure flag."""
        self.engine.aggregate_metrics()
        self.result.cost_estimated = self.engine.cost_estimated
        return self.result.cost_estimated

    def __aiter__(self) -> FanoutStream:
        return self

    async def __anext__(self) -> Action:
        if self._closed:
            raise StopAsyncIteration
        if not self._yielded_first:
            self._yielded_first = True
            if self.result.action is None:
                if self.result.error:
                    raise PlannerError(self.result.error)
                raise StopAsyncIteration
            return self.result.action
        if self.result.stream is None:
            raise StopAsyncIteration
        return await self.result.stream.__anext__()

    async def aclose(self) -> None:
        self._closed = True
        if self.result.stream is not None:
            await self.result.stream.aclose()

    async def drain_usage(self, timeout: float = 0.25) -> None:
        if self.result.stream is not None:
            await self.result.stream.drain_usage(timeout)


async def open_fanout(
    planner: Any, prepared: PreparedTurn, *, task: str, ctx: SafetyContext, k: int = 3,
    tiebreak_fn: Callable[..., Awaitable[str]] | None = None,
    **kw: Any,
) -> FanoutStream:
    """Open K staggered speculative streams and resolve line 1 per Section 4."""
    engine = FanoutEngine(
        planner, prepared, task=task, ctx=ctx, k=k, tiebreak_fn=tiebreak_fn, **kw
    )
    result = await engine.resolve()
    return FanoutStream(engine, result)
