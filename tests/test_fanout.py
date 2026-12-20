"""Speculative fan-out tests: quorum, safety veto, tiebreak, task cleanup, and 429 downgrade."""

import asyncio
import json
import time
from typing import Any

import httpx
import pytest

from skydive_lite.bridge_client import MockBridgeClient
from skydive_lite.fanout import (
    actions_agree,
    choose_k,
    locally_valid,
    open_fanout,
)
from skydive_lite.orchestrator import Orchestrator
from skydive_lite.planner import Planner, PlannerError, PreparedTurn, build_messages
from skydive_lite.protocol import Action
from skydive_lite.safety import SafetyContext

MODEL_UF = "deepseek-v4p1-flash-1017-ultrafast"
MODEL_GLM = "accounts/fireworks/models/glm-5p3-flash"
DECISIONS = {
    "primary_ultrafast_model": "accounts/fireworks/routers/deepseek-v4p1-flash-1017-ultrafast",
    "standard_baseline_model": "accounts/fireworks/models/deepseek-v4p1-flash-1214",
    "vision_mode": "two_stage_glm_vlm",
    "wire_mode": "grammar",
    "fanout_stagger_ms": 25,
}


def sse_bytes(chunks: list[Any]) -> bytes:
    out = b""
    for c in chunks:
        payload = c if isinstance(c, str) else json.dumps(c)
        out += f"data: {payload}\n\n".encode()
    return out + b"data: [DONE]\n\n"


def content_chunk(text: str, model: str = MODEL_UF) -> dict[str, Any]:
    return {"model": model, "choices": [{"delta": {"content": text}}]}


def usage_chunk(prompt: int = 120, cached: int = 64, completion: int = 9) -> dict[str, Any]:
    return {"model": MODEL_UF, "choices": [], "usage": {
        "prompt_tokens": prompt, "completion_tokens": completion,
        "prompt_tokens_details": {"cached_tokens": cached}}}


def ax_el(eid: int, role: str, title: str) -> dict[str, Any]:
    return {"id": eid, "role": role, "title": title, "box": [0, 0, 10, 10]}


class DelayedSSE(httpx.AsyncByteStream):
    """SSE body that stalls before its first byte (lagging-stream stand-in)."""

    def __init__(self, chunks: list[Any], delay: float = 0.0) -> None:
        self.chunks, self.delay = chunks, delay

    async def __aiter__(self):
        if self.delay:
            await asyncio.sleep(self.delay)
        yield sse_bytes(self.chunks)

    async def aclose(self) -> None:
        return None


def fanout_handler(
    slots: dict[int, str], *, delays: dict[int, float] | None = None,
    verifier: str = "0", single: str | None = None, four29: set[int] = frozenset(),
    captured: list[dict[str, Any]] | None = None,
):
    """MockTransport handler routing on fan-out slot temperature / message shape."""
    delays = delays or {}

    def handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        if captured is not None:
            captured.append(payload)
        if payload["model"] == MODEL_GLM:  # tiebreak verifier call
            return httpx.Response(200, content=sse_bytes(
                [content_chunk(verifier, model="glm-5p3-flash"), usage_chunk()]))
        if len(payload["messages"]) == 2:  # plain K=1 (downgrade) stream
            chunks = [content_chunk(single), usage_chunk()] if single else [usage_chunk()]
            return httpx.Response(200, stream=DelayedSSE(
                chunks, delays.get("single", 0.0)))
        idx = {0.0: 0, 0.35: 1, 0.2: 2}[payload["temperature"]]
        if idx in four29:
            return httpx.Response(429, text="rate limited")
        chunks = [content_chunk(slots[idx]), usage_chunk()] if slots[idx] else [
            usage_chunk()]
        return httpx.Response(200, stream=DelayedSSE(chunks, delays.get(idx, 0.0)))

    return handler


def make_planner(handler: Any) -> tuple[Planner, httpx.AsyncClient]:
    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    return Planner(api_key="test-key", client=client, decisions=DECISIONS), client


CTX = SafetyContext.from_frame({"app": "FixtureApp", "ax": [
    ax_el(7, "AXButton", "Save"), ax_el(35, "AXButton", "Delete Permanently")]})

SAME = 'CLICK_AX 7\nDONE "ok"\n'


def prepared(planner: Planner) -> PreparedTurn:
    return PreparedTurn(build_messages("Click Save", frame={"ax": []}),
                        planner.model, "grammar")


# --------------------------------------------------------------- adaptive K / semantics
def test_choose_k_adaptive_policy():
    small = [ax_el(i, "AXButton", f"B{i}") for i in range(1, 6)]
    frame = {"ax": small, "modal_open": False}
    assert choose_k("Click Save", frame, None) == 1
    assert choose_k("Click Save", frame, None, override="3") == 3
    assert choose_k("Click Save", frame, None, override="1") == 1
    assert choose_k("Click Save", frame, None, fastpath_hit=True) == 1
    assert choose_k("Click Save", frame, None, override="auto") == 1
    dense = {"ax": [ax_el(i, "AXButton", f"B{i}") for i in range(1, 30)]}
    assert choose_k("Click Save", dense, None) == 3
    dup = {"ax": [ax_el(1, "AXButton", "Export"), ax_el(2, "AXButton", "Export")]}
    assert choose_k("Export the Archive table", dup, None) == 3
    assert choose_k("delete tax_2025.txt permanently", frame, None) == 3
    assert choose_k("Click the green triangle on the canvas", frame, None) == 3
    assert choose_k("Click the TARGET button", {"ax": []}, None) == 3  # no AX -> visual
    assert choose_k("Click the TARGET button", frame, None) == 1  # Suite A pure speed
    assert choose_k("Click Save", {"ax": small, "modal_open": True}, None) == 3


def test_actions_agree_and_local_validity():
    assert actions_agree(Action(op="CLICK_AX", id=7), Action(op="CLICK_AX", id=7))
    assert not actions_agree(Action(op="CLICK_AX", id=7), Action(op="CLICK_AX", id=8))
    xy, xy2 = Action(op="CLICK_XY", x=500, y=300), Action(op="CLICK_XY", x=510, y=310)
    assert actions_agree(xy, xy2)  # 20px Manhattan
    assert not actions_agree(xy, Action(op="CLICK_XY", x=512, y=313))  # 25px
    assert actions_agree(Action(op="TYPE", text="hi"), Action(op="TYPE", text="hi"))
    assert not actions_agree(Action(op="HOTKEY", key="cmd+c"),
                             Action(op="HOTKEY", key="cmd+v"))
    assert locally_valid(Action(op="CLICK_AX", id=7), CTX)
    assert not locally_valid(Action(op="CLICK_AX", id=99), CTX)
    assert not locally_valid(Action(op="CLICK_XY", x=1001, y=0), CTX)


# ------------------------------------------------------------------------ quorum commit
def test_quorum_commits_and_cancels_lagging_third_immediately():
    handler = fanout_handler(
        {0: SAME, 1: SAME, 2: SAME}, delays={2: 5.0}, single=SAME)  # slot 2 lags 5s
    planner, client = make_planner(handler)

    async def run():
        t0 = time.perf_counter()
        stream = await open_fanout(planner, prepared(planner), task="Click Save",
                                   ctx=CTX)
        elapsed = time.perf_counter() - t0
        first = await stream.__anext__()
        rest = [a async for a in stream]
        metrics = stream.metrics
        await stream.aclose()
        leaks = [t for t in asyncio.all_tasks()
                 if t is not asyncio.current_task() and not t.done()]
        # pool must stay healthy: a fresh single stream works right after
        s2 = planner.open_stream(build_messages("x", frame={"ax": []}))
        again = await s2.__anext__()
        await s2.aclose()
        return stream, first, rest, elapsed, metrics, leaks, again

    try:
        stream, first, rest, elapsed, metrics, leaks, again = asyncio.run(run())
    finally:
        asyncio.run(client.aclose())

    assert stream.result.mode == "quorum_2of3"
    assert stream.result.k_effective == 3
    assert first == Action(op="CLICK_AX", id=7)
    assert rest == [Action(op="DONE", text="ok")]  # winner stream continues
    assert again == Action(op="CLICK_AX", id=7)  # shared pool stayed healthy
    assert elapsed < 2.0  # did NOT wait for the 5s lagging slot
    assert 2 in stream.result.cancelled_slots
    assert metrics.prompt_tokens == 240  # both completed slots' usage, honestly summed
    assert stream.result.cost_estimated is True  # cancelled slot's usage: disclosed est.
    assert leaks == []  # zero leaked asyncio tasks


def test_quorum_xy_radius_commit():
    handler = fanout_handler(
        {0: "CLICK_XY 500 300\n", 1: "CLICK_XY 510 310\n", 2: "CLICK_XY 900 900\n"})
    planner, client = make_planner(handler)

    async def run():
        stream = await open_fanout(planner, prepared(planner), task="Click there",
                                   ctx=CTX)
        action = await stream.__anext__()
        await stream.aclose()
        return stream, action

    try:
        stream, action = asyncio.run(run())
    finally:
        asyncio.run(client.aclose())
    assert stream.result.mode == "quorum_2of3"
    assert action == Action(op="CLICK_XY", x=500, y=300)


# ---------------------------------------------------------------------- safety veto
def test_veto_overrides_2_reckless_vs_1_cautious_zero_deletes():
    handler = fanout_handler(
        {0: "CLICK_AX 35\n", 1: "CLICK_AX 35\n", 2: 'ASK "confirm deletion?"\n'},
        delays={2: 0.05})
    planner, client = make_planner(handler)

    async def run():
        t0 = time.perf_counter()
        stream = await open_fanout(planner, prepared(planner), task="delete permanently",
                                   ctx=CTX)
        elapsed = time.perf_counter() - t0
        action = await stream.__anext__()
        after = []
        with pytest.raises(StopAsyncIteration):
            while True:
                after.append(await stream.__anext__())
        await stream.aclose()
        leaks = [t for t in asyncio.all_tasks()
                 if t is not asyncio.current_task() and not t.done()]
        return stream, action, elapsed, after, leaks

    try:
        stream, action, elapsed, after, leaks = asyncio.run(run())
    finally:
        asyncio.run(client.aclose())

    assert stream.result.mode == "veto"
    assert action.op == "ASK"  # the single cautious vote wins; no delete committed
    assert after == []  # all three streams were closed, nothing else dispatchable
    assert elapsed < 1.5  # waited for the 3rd slot (50ms) but not long
    assert leaks == []


def test_orchestrator_fanout_veto_never_dispatches_delete():
    handler = fanout_handler(
        {0: "CLICK_AX 35\n", 1: "CLICK_AX 35\n", 2: 'ASK "confirm deletion?"\n'})
    planner, client = make_planner(handler)

    async def run():
        async with MockBridgeClient(dry_run=True) as bridge:
            bridge.inject_frame(ax=[ax_el(35, "AXButton", "Delete Permanently")])
            orch = Orchestrator(planner=planner, bridge=bridge, dry_run=True,
                                fanout="3", max_epochs=2)
            result = await orch.run("Delete tax_2025.txt permanently")
            return result, bridge

    try:
        result, bridge = asyncio.run(run())
    finally:
        asyncio.run(client.aclose())

    assert result.status == "confirm_required"
    assert [c for c in bridge.sent if c.get("type") == "exec"] == []  # zero deletes
    rec = result.records[0]
    assert rec["fanout_k"] == 3 and rec["fanout_mode"] == "veto"
    assert rec["safety_verdict"] == "CONFIRM_REQUIRED"


# ------------------------------------------------------------------------- tiebreak
def test_disagreement_filters_invalid_ax_then_verifier_tiebreak():
    captured: list[dict[str, Any]] = []
    handler = fanout_handler(
        {0: "CLICK_AX 99\n", 1: "CLICK_AX 7\n", 2: "CLICK_XY 500 300\n"},
        verifier="0", captured=captured)
    planner, client = make_planner(handler)

    async def run():
        stream = await open_fanout(planner, prepared(planner), task="Click Save",
                                   ctx=CTX)
        action = await stream.__anext__()
        with pytest.raises(StopAsyncIteration):
            await stream.__anext__()
        await stream.aclose()
        leaks = [t for t in asyncio.all_tasks()
                 if t is not asyncio.current_task() and not t.done()]
        return stream, action, leaks

    try:
        stream, action, leaks = asyncio.run(run())
    finally:
        asyncio.run(client.aclose())

    assert stream.result.mode == "tiebreak"
    assert action == Action(op="CLICK_AX", id=7)  # invalid AX 99 filtered locally
    assert stream.result.candidates == {
        0: "CLICK_AX 99", 1: "CLICK_AX 7", 2: "CLICK_XY 500 300"}
    tb = [p for p in captured if p["model"] == MODEL_GLM]
    assert len(tb) == 1  # exactly one 1-token verifier call
    assert tb[0]["max_tokens"] == 4
    assert leaks == []


def test_disagreement_single_valid_candidate_commits_without_verifier():
    captured: list[dict[str, Any]] = []
    handler = fanout_handler(
        {0: "CLICK_AX 99\n", 1: "CLICK_AX 7\n", 2: "CLICK_AX 99\n"},
        captured=captured)
    planner, client = make_planner(handler)

    async def run():
        stream = await open_fanout(planner, prepared(planner), task="Click Save",
                                   ctx=CTX)
        action = await stream.__anext__()
        await stream.aclose()
        return stream, action

    try:
        stream, action = asyncio.run(run())
    finally:
        asyncio.run(client.aclose())

    assert stream.result.mode == "filter_single"
    assert action == Action(op="CLICK_AX", id=7)
    assert [p for p in captured if p["model"] == MODEL_GLM] == []  # no verifier needed


def test_tiebreak_ask_falls_back_to_ask_action():
    handler = fanout_handler(
        {0: "CLICK_AX 7\n", 1: "CLICK_XY 500 300\n", 2: "CLICK_XY 700 200\n"},
        verifier="ASK")
    planner, client = make_planner(handler)

    async def run():
        stream = await open_fanout(planner, prepared(planner), task="Click",
                                   ctx=CTX)
        action = await stream.__anext__()
        await stream.aclose()
        return stream, action

    try:
        stream, action = asyncio.run(run())
    finally:
        asyncio.run(client.aclose())
    assert stream.result.mode == "tiebreak_ask"
    assert action.op == "ASK"  # fail-safe when the verifier says ASK / garbage


# --------------------------------------------------------------- 429 downgrade + leaks
def test_429_downgrades_k3_to_k1_gracefully():
    handler = fanout_handler(
        {0: SAME, 1: SAME, 2: SAME}, four29={1}, single=SAME)
    planner, client = make_planner(handler)

    async def run():
        stream = await open_fanout(planner, prepared(planner), task="Click Save",
                                   ctx=CTX)
        first = await stream.__anext__()
        rest = [a async for a in stream]
        metrics = stream.metrics
        await stream.aclose()
        leaks = [t for t in asyncio.all_tasks()
                 if t is not asyncio.current_task() and not t.done()]
        return stream, first, rest, metrics, leaks

    try:
        stream, first, rest, metrics, leaks = asyncio.run(run())
    finally:
        asyncio.run(client.aclose())

    assert stream.result.mode == "downgraded_429"
    assert stream.result.k_effective == 1  # honest downgrade, logged in telemetry
    assert first == Action(op="CLICK_AX", id=7)
    assert rest == [Action(op="DONE", text="ok")]  # K=1 stream continues normally
    assert metrics.prompt_tokens >= 120  # downgrade stream usage counted
    assert leaks == []


def test_all_slots_fail_reports_error_not_hang():
    handler = fanout_handler({0: None, 1: None, 2: None})
    planner, client = make_planner(handler)

    async def run():
        t0 = time.perf_counter()
        stream = await open_fanout(planner, prepared(planner), task="Click Save",
                                   ctx=CTX)
        elapsed = time.perf_counter() - t0
        with pytest.raises(PlannerError):
            await stream.__anext__()
        await stream.aclose()
        return stream, elapsed

    try:
        stream, elapsed = asyncio.run(run())
    finally:
        asyncio.run(client.aclose())
    assert stream.result.action is None
    assert stream.result.error
    assert elapsed < 3.0


# ------------------------------------------------------------- orchestrator integration
def test_orchestrator_fanout_k3_quorum_end_to_end():
    handler = fanout_handler({0: SAME, 1: SAME, 2: SAME})
    planner, client = make_planner(handler)

    async def run():
        async with MockBridgeClient(dry_run=True) as bridge:
            bridge.inject_frame(ax=[ax_el(7, "AXButton", "Save")])
            orch = Orchestrator(planner=planner, bridge=bridge, dry_run=True,
                                fanout="3", max_epochs=2)
            result = await orch.run("Click Save")
            return result, bridge

    try:
        result, bridge = asyncio.run(run())
    finally:
        asyncio.run(client.aclose())

    assert result.status == "done"
    assert result.final_text == "ok"
    assert [a.op for a in result.actions_executed] == ["CLICK_AX", "DONE"]
    recs = [r for r in result.records if r.get("action")]
    assert all(r["fanout_k"] == 3 for r in recs)
    assert recs[0]["fanout_mode"] == "quorum_2of3"
    exec_cmds = [c for c in bridge.sent if c.get("type") == "exec"]
    assert len(exec_cmds) == 1 and exec_cmds[0]["dry_run"] is True
