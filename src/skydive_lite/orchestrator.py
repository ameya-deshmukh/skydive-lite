"""Epoch state machine: mid-gen dispatch, reactive interruption, Esc-Esc halt."""

from __future__ import annotations

import asyncio
import os
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from .config import estimate_cost_usd
from .fanout import choose_k, open_fanout
from .fastpath import match_fastpath
from .planner import Planner, PlannerError, PlannerStream, PreparedTurn, spec_for_model
from .protocol import Action
from .safety import VERDICT_CONFIRM, SafetyContext, SafetyGate, context_summary
from .telemetry import TelemetryLogger

MAX_ACTIONS_PER_EPOCH = 8
EPOCH_TIMEOUT_S = 15.0
_NON_INTERACTIVE_AX_ROLES = frozenset({"AXStaticText", "AXHeading", "AXImage"})


@dataclass
class RunResult:
    """Outcome and telemetry summary for a single orchestrator task run."""

    status: str = "error"
    actions_executed: list[Action] = field(default_factory=list)
    epochs: int = 0
    final_text: str | None = None
    error: str | None = None
    halted_reason: str | None = None
    records: list[dict[str, Any]] = field(default_factory=list)
    metrics: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {"status": self.status, "epochs": self.epochs, "final_text": self.final_text,
                "error": self.error, "halted_reason": self.halted_reason,
                "actions_executed": [a.to_dict() for a in self.actions_executed],
                "records": self.records, "metrics": self.metrics}


def _vision_cost(vm: dict[str, Any] | None) -> float:
    if not vm:
        return 0.0
    spec = spec_for_model(str(vm.get("model_served") or vm.get("model_requested") or ""))
    if spec is None:
        return 0.0
    return estimate_cost_usd(
        spec, int(vm.get("prompt_tokens") or 0), int(vm.get("cached_tokens") or 0),
        int(vm.get("completion_tokens") or 0))


class Orchestrator:
    """Runs one task against a bridge using streamed planner actions and safety gating."""

    def __init__(
        self, *, planner: Planner, bridge: Any, safety: SafetyGate | None = None,
        telemetry: TelemetryLogger | None = None, dry_run: bool = True,
        allow_apps: list[str] | None = None, max_epochs: int = 8,
        epoch_timeout: float = EPOCH_TIMEOUT_S, fanout: str = "auto",
        max_actions_per_epoch: int = MAX_ACTIONS_PER_EPOCH, task_id: str = "task",
        config: str = "default", trial: int = 0,
        on_event: Callable[[dict[str, Any]], None] | None = None,
        hud: bool = False,
        system1: Any = None,
        require_pixels: bool = False,
    ) -> None:
        self.planner, self.bridge = planner, bridge
        self.dry_run = bool(dry_run)  # callers pass False ONLY for explicit --live
        self.fanout = str(fanout)  # "auto" | "1" | "3" (override for ablation)
        self.allow_apps, self.max_epochs = allow_apps, max_epochs
        self.epoch_timeout, self.max_actions_per_epoch = epoch_timeout, max_actions_per_epoch
        self.on_event = on_event
        self.hud = bool(hud)
        self.system1 = system1
        self.require_pixels = bool(require_pixels)
        self.telemetry = telemetry or TelemetryLogger(
            task_id=task_id, config=config, trial=trial, dry_run=self.dry_run
        )
        self.safety = safety or SafetyGate(
            verifier=self._verify, dry_run=self.dry_run, allow_live=not self.dry_run
        )
        self._run_records: list[dict[str, Any]] = []
        self.gen_id: int = 0
        self._cancelled: bool = False
        self._cancel_reason: str | None = None
        self._cancel_event: asyncio.Event | None = None

    def _emit(self, event: dict[str, Any]) -> None:
        if self.on_event is not None:
            try:
                self.on_event(event)
            except Exception:  # noqa: BLE001 - UI callback must never break execution
                pass

    async def _hud_banner(
        self, text: str, *, style: str = "info", duration_ms: int = 900
    ) -> None:
        if self.hud and hasattr(self.bridge, "hud_banner"):
            try:
                await self.bridge.hud_banner(text, style=style, duration_ms=duration_ms)
            except Exception:  # noqa: BLE001 - HUD overlay is best-effort
                pass

    @staticmethod
    def _ax_target_title(action: Action, frame: dict[str, Any] | None) -> str:
        if action.op not in ("CLICK_AX", "DBLCLICK_AX") or action.id is None or not frame:
            return ""
        for el in frame.get("ax", []) or []:
            if isinstance(el, dict) and el.get("id") == action.id:
                lbl = str(
                    el.get("title") or el.get("label") or el.get("description") or ""
                ).strip()
                if lbl:
                    return lbl[:36]
                break
        return ""

    def _hud_label(
        self,
        action: Action,
        frame: dict[str, Any] | None = None,
        *,
        system1_conf: float | None = None,
    ) -> str:
        if system1_conf is not None:
            pct = int(round(system1_conf * 100))
            mode = f"SYS1 {pct}%"
        else:
            mode = "DRY-RUN" if self.dry_run else "LIVE"
        if action.op in ("CLICK_AX", "DBLCLICK_AX"):
            title = self._ax_target_title(action, frame)
            if title:
                verb = "DBLCLICK" if action.op == "DBLCLICK_AX" else "CLICK"
                return f'{mode} · {verb} "{title}"'
            suffix = f" #{action.id}" if action.id is not None else ""
            return f"{mode} · {action.op}{suffix}"
        if action.op == "TYPE" and action.text:
            preview = action.text if len(action.text) <= 22 else action.text[:21] + "…"
            return f'{mode} · TYPE "{preview}"'
        if action.op in ("HOTKEY", "PRESS") and action.key:
            return f"{mode} · {action.op} {action.key}"
        if action.op == "FOCUS" and action.text:
            return f"{mode} · FOCUS {action.text}"
        suffix = f" #{action.id}" if action.id is not None else ""
        return f"{mode} · {action.op}{suffix}"

    def cancel(self, reason: str = "cancelled") -> None:
        """Idempotently cancel the active epoch/run."""
        self._cancelled = True
        if self._cancel_reason is None:
            self._cancel_reason = reason
        if self._cancel_event is not None:
            self._cancel_event.set()

    async def _verify(self, action: Action, ctx: SafetyContext) -> str:
        if self.system1 is not None and hasattr(self.system1, "verify_action"):
            try:
                s1v = await self.system1.verify_action(action, ctx)
                if getattr(s1v, "verdict", None) in ("SAFE", "CONFIRM", "BLOCK"):
                    return str(s1v.verdict)
            except Exception:  # noqa: BLE001 - fall back cleanly to System-2 verifier
                pass
        return await self.planner.verify_action(action.to_line(), context_summary(ctx))

    async def _snapshot(self) -> dict[str, Any]:
        try:
            frame = await self.bridge.snapshot()
        except Exception as exc:  # noqa: BLE001
            msg = str(exc)
            err = f"{type(exc).__name__}: {msg}" if msg else type(exc).__name__
            return {"type": "error", "error": err}
        return frame if isinstance(frame, dict) else {"type": "error", "error": "bad_frame"}

    async def _ax_snapshot(self) -> dict[str, Any]:
        try:
            frame = await self.bridge.ax_snapshot()
        except Exception as exc:  # noqa: BLE001
            msg = str(exc)
            err = f"{type(exc).__name__}: {msg}" if msg else type(exc).__name__
            return {"type": "error", "error": err}
        return frame if isinstance(frame, dict) else {"type": "error", "error": "bad_frame"}

    def _should_use_ax_snapshot(self) -> bool:
        if self.require_pixels or not hasattr(self.bridge, "ax_snapshot"):
            return False
        vision_mode = getattr(self.planner, "vision_mode", "adaptive_ax_vlm")
        return vision_mode not in ("two_stage_glm_vlm", "single_stage")

    def _needs_pixel_escalation(
        self, task: str, frame: dict[str, Any], history: list[str]
    ) -> bool:
        if frame.get("type") == "error":
            return False
        if int(frame.get("redacted_count") or 0) > 0:
            return True
        raw_ax = list(frame.get("ax", []) or [])
        interactive = [el for el in raw_ax if el.get("role") not in _NON_INTERACTIVE_AX_ROLES]
        if not interactive:
            return True
        needs_v = getattr(self.planner, "_needs_vision_summary", None)
        if callable(needs_v):
            probe = {**frame, "jpeg_b64": frame.get("jpeg_b64") or "probe"}
            if needs_v(task, probe, raw_ax, history):
                return True
        return False

    def _defer_pixel_escalation_for_system1(
        self, task: str, frame: dict[str, Any], history: list[str]
    ) -> bool:
        """Let System-1 score epoch >= 2 DONE before escalating an empty AX frame to JPEG/VLM."""
        if self.system1 is None or not history or frame.get("type") == "error":
            return False
        if int(frame.get("redacted_count") or 0) > 0:
            return False
        return True

    async def _observe(self, task: str, history: list[str]) -> dict[str, Any]:
        if not self._should_use_ax_snapshot():
            return await self._snapshot()
        frame = await self._ax_snapshot()
        if self._defer_pixel_escalation_for_system1(task, frame, history):
            return frame
        if self._needs_pixel_escalation(task, frame, history):
            return await self._snapshot()
        return frame

    @staticmethod
    def _drain_halt(queue: asyncio.Queue[dict[str, Any]] | None) -> dict[str, Any] | None:
        while queue is not None and not queue.empty():
            ev = queue.get_nowait()
            if ev.get("type") == "halt":
                return ev
        return None

    async def _watch_interrupt(
        self,
        queue: asyncio.Queue[dict[str, Any]],
        base_frame: dict[str, Any],
        allow_app_switch: list[bool] | None = None,
    ) -> dict[str, Any]:
        base_modal = bool(base_frame.get("modal_open", False))
        base_app = (base_frame.get("app"), base_frame.get("bundle_id"))
        base_seq = base_frame.get("seq")
        while True:
            ev = await queue.get()
            if ev.get("type") == "halt":
                return ev
            if ev.get("type") == "frame":
                ev_seq = ev.get("seq")
                if isinstance(base_seq, int) and isinstance(ev_seq, int) and ev_seq < base_seq:
                    continue
                modal_changed = bool(ev.get("modal_open", False)) != base_modal
                app_changed = (ev.get("app"), ev.get("bundle_id")) != base_app
                app_ok = bool(allow_app_switch and allow_app_switch[0])
                if modal_changed or (app_changed and not app_ok):
                    return ev

    @staticmethod
    def _compact_scrubbed_ax(frame: dict[str, Any]) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for el in (frame.get("ax") or [])[:40]:
            if not isinstance(el, dict):
                continue
            role = str(el.get("role") or "")
            item: dict[str, Any] = {"id": el.get("id"), "role": role}
            title = str(el.get("title") or el.get("label") or el.get("description") or "").strip()
            if role == "AXSecureTextField":
                item["title"] = title or "Secure Field"
            else:
                if title:
                    item["title"] = title[:80]
                if el.get("box"):
                    item["box"] = el["box"]
                if el.get("expanded"):
                    item["expanded"] = True
            out.append(item)
        return out

    def _record(
        self, action: Action | None, t0_trigger_ns: int, t2_obs_ms: float,
        frame: dict[str, Any], *, fanout_k: int = 1, fanout_mode: str | None = None,
    ) -> dict[str, Any]:
        rec: dict[str, Any] = {
            "t0_trigger_ns": t0_trigger_ns, "t2_obs_ms": round(t2_obs_ms, 2),
            "tier": 0, "fanout_k": fanout_k, "grammar_mode": self.planner.wire_mode,
            "gen_id": self.gen_id, "frame_seq": frame.get("seq"),
            "action": action.to_line() if action is not None else None,
            "op": action.op if action is not None else None,
        }
        if fanout_mode is not None:
            rec["fanout_mode"] = fanout_mode
        if os.environ.get("SKYDIVE_DISTILL_LOG") == "1" and frame:
            rec["app"] = frame.get("app") or ""
            rec["bundle_id"] = frame.get("bundle_id") or ""
            rec["modal_open"] = bool(frame.get("modal_open", False))
            rec["redacted_count"] = int(frame.get("redacted_count") or 0)
            rec["ax"] = self._compact_scrubbed_ax(frame)
            if getattr(self, "_active_task", ""):
                rec["task"] = self._active_task
            if getattr(self, "_active_history", None) is not None:
                rec["history"] = list(self._active_history[-4:])
        return rec

    def _flush(self, records: list[dict[str, Any]]) -> None:
        for rec in records:
            self._run_records.append(self.telemetry.log(rec))

    def _attach_metrics(
        self, records: list[dict[str, Any]], stream: PlannerStream | Any,
        prepared: PreparedTurn | None, extra: dict[str, Any] | None = None,
    ) -> None:
        m = stream.metrics
        vision_cost = _vision_cost(prepared.vision_metrics if prepared else None)
        usage: dict[str, Any] = {
            "model_requested": m.model_requested,
            "model_served": m.model_served or m.model_requested,
            "t3_net_ms": None if m.t3_net_ms is None else round(m.t3_net_ms, 2),
            "t4_ttft_ms": None if m.t4_ttft_ms is None else round(m.t4_ttft_ms, 2),
            "prompt_tokens": m.prompt_tokens, "cached_tokens": m.cached_tokens,
            "completion_tokens": m.completion_tokens, "malformed_count": m.malformed_count,
            "cost_usd": round(m.cost_usd() + vision_cost, 8),
            "vision_cost_usd": round(vision_cost, 8), "error": m.error}
        if extra:
            usage.update(extra)
        if records:
            records[-1].update(usage)
            return
        self._flush([{"tier": 0, "gen_id": self.gen_id,
                      "grammar_mode": self.planner.wire_mode, **usage}])

    async def _dispatch(
        self, action: Action, frame: dict[str, Any], t0_trigger_ns: int, t2_obs_ms: float,
        *, gen_id: int | None = None, fanout_k: int = 1, fanout_mode: str | None = None,
        hud_style: str | None = None, system1_conf: float | None = None,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        if self._cancelled or (gen_id is not None and gen_id != self.gen_id):
            rec = self._record(action, t0_trigger_ns, t2_obs_ms, frame,
                               fanout_k=fanout_k, fanout_mode=fanout_mode)
            rec.update({"t5_action_ms": 0.0, "dry_run": self.dry_run, "ack_ok": False})
            return rec, {"type": "ack", "ok": False, "detail": "stale_epoch"}
        t_act = time.perf_counter()
        exec_kw: dict[str, Any] = {"allow_apps": self.allow_apps, "dry_run": self.dry_run}
        if self.hud:
            exec_kw["hud"] = True
            exec_kw["hud_label"] = self._hud_label(action, frame, system1_conf=system1_conf)
            if hud_style is not None:
                exec_kw["hud_style"] = hud_style
            exec_kw["hud_duration_ms"] = 1100
        try:
            ack = await self.bridge.exec_action(action.to_dict(), **exec_kw)
        except TypeError:
            exec_kw.pop("hud_style", None)
            exec_kw.pop("hud_duration_ms", None)
            ack = await self.bridge.exec_action(action.to_dict(), **exec_kw)
        rec = self._record(action, t0_trigger_ns, t2_obs_ms, frame,
                           fanout_k=fanout_k, fanout_mode=fanout_mode)
        rec["t5_action_ms"] = round((time.perf_counter() - t_act) * 1000.0, 2)
        rec["dry_run"] = bool(ack.get("dry_run", self.dry_run))
        rec["ack_ok"] = bool(ack.get("ok", True))
        return rec, ack

    async def run(
        self,
        task: str,
        *,
        max_epochs: int | None = None,
        initial_frame: dict[str, Any] | None = None,
        initial_obs_ms: float | None = None,
    ) -> RunResult:
        self._run_records = []
        self._cancelled, self._cancel_reason = False, None
        self._cancel_event = asyncio.Event()
        self._active_task = task
        self._active_history: list[str] = []
        result = RunResult(records=self._run_records)
        t0_trigger_ns = time.time_ns()
        epoch_limit = self.max_epochs if max_epochs is None else max_epochs

        fp = match_fastpath(task)
        if fp is not None:
            self.gen_id += 1
            if fp.control == "stop":
                result.status, result.halted_reason = "halted", "fastpath_stop"
                self._emit({"event": "halt", "reason": "fastpath_stop",
                            "gen_id": self.gen_id, "dry_run": self.dry_run})
                await self._hud_banner("HALTED · fastpath_stop", style="halt")
                return result
            for action in fp.actions:
                decision = await self.safety.check(action, SafetyContext(dry_run=self.dry_run))
                if not decision.allowed:
                    result.status = ("confirm_required" if decision.verdict == VERDICT_CONFIRM
                                     else "blocked")
                    result.error = decision.reason
                    rec = self._record(action, t0_trigger_ns, 0.0, {})
                    rec.update({"grammar_mode": "fastpath", "fastpath_ms": fp.latency_ms,
                                "tier": decision.tier, "safety_verdict": decision.verdict,
                                "safety_reason": decision.reason, "error": decision.reason})
                    self._flush([rec])
                    self._emit({"event": "safety", "verdict": decision.verdict,
                                "tier": decision.tier, "reason": decision.reason,
                                "action": action.to_line(), "op": action.op,
                                "fanout_k": 1, "vision_used": False,
                                "gen_id": self.gen_id, "dry_run": self.dry_run})
                    await self._hud_banner(
                        f"TIER-{decision.tier} {decision.verdict.upper()} · {decision.reason}",
                        style="block",
                    )
                    return result
                rec, ack = await self._dispatch(
                    action, {}, t0_trigger_ns, 0.0, gen_id=self.gen_id
                )
                rec.update({"grammar_mode": "fastpath", "fastpath_ms": round(fp.latency_ms, 3)})
                self._flush([rec])
                result.actions_executed.append(action)
                self._emit({"event": "fastpath", "action": action.to_line(), "op": action.op,
                            "t2_obs_ms": 0.0, "t3_net_ms": 0.0, "t4_ttft_ms": 0.0,
                            "t5_action_ms": rec["t5_action_ms"],
                            "fastpath_ms": round(fp.latency_ms, 2), "cost_usd": 0.0,
                            "fanout_k": 1, "vision_used": False,
                            "gen_id": self.gen_id, "dry_run": self.dry_run})
                if not ack.get("ok", True):
                    result.status = "halted" if ack.get("detail") == "halted" else "error"
                    result.error = str(ack.get("detail", "ack_failed"))
                    if result.status == "halted":
                        result.halted_reason = "bridge_halted"
                        self._emit({"event": "halt", "reason": "bridge_halted",
                                    "gen_id": self.gen_id, "dry_run": self.dry_run})
                        await self._hud_banner("HALTED · bridge_halted", style="halt")
                    return result
            result.status, result.final_text, result.epochs = "done", "fastpath", 1
            return result

        sub_q = self.bridge.subscribe() if hasattr(self.bridge, "subscribe") else None
        history: list[str] = []
        self._active_history = history
        pending_frame: dict[str, Any] | None = initial_frame
        pending_obs_ms: float | None = initial_obs_ms
        try:
            while result.epochs < epoch_limit:
                if self._cancelled:
                    result.status, result.halted_reason = (
                        "halted", self._cancel_reason or "cancelled"
                    )
                    self._emit({"event": "halt", "reason": result.halted_reason,
                                "gen_id": self.gen_id, "dry_run": self.dry_run})
                    await self._hud_banner(f"HALTED · {result.halted_reason}", style="halt")
                    return result
                halt = self._drain_halt(sub_q)
                if halt is not None:
                    result.status = "halted"
                    result.halted_reason = str(halt.get("reason", "esc_esc"))
                    self._emit({"event": "halt", "reason": result.halted_reason,
                                "gen_id": self.gen_id, "dry_run": self.dry_run})
                    banner_txt = (
                        "HALTED · esc_esc (<600ms)"
                        if result.halted_reason == "esc_esc"
                        else f"HALTED · {result.halted_reason}"
                    )
                    await self._hud_banner(banner_txt, style="halt", duration_ms=1500)
                    return result
                result.epochs += 1
                self.gen_id += 1
                epoch_gen_id = self.gen_id
                t_obs = time.perf_counter()
                if pending_frame is not None:
                    frame, pending_frame = pending_frame, None
                    t2_obs_ms = (
                        float(pending_obs_ms)
                        if pending_obs_ms is not None
                        else (time.perf_counter() - t_obs) * 1000.0
                    )
                    pending_obs_ms = None
                else:
                    frame = await self._observe(task, history)
                    t2_obs_ms = (time.perf_counter() - t_obs) * 1000.0
                if frame.get("type") == "error":
                    result.status = "error"
                    err = frame.get("error")
                    if not err:
                        code, detail = frame.get("code"), frame.get("detail")
                        err = (
                            f"{code}: {detail}"
                            if (code and detail)
                            else (detail or code or "unknown")
                        )
                    result.error = f"snapshot_error: {err}"
                    return result
                ctx = SafetyContext.from_frame(frame, dry_run=self.dry_run)
                if self.system1 is not None:
                    try:
                        s1 = await self.system1.score_action(
                            task, frame=frame, ax=frame.get("ax", []), history=history
                        )
                    except Exception:  # noqa: BLE001 - never break System-2 fallback
                        s1 = None
                    if s1 is not None and s1.hit and s1.action is not None:
                        s1_action = s1.action
                        decision = await self.safety.check(s1_action, ctx)
                        s1_mode = f"system1:{s1.backend}"
                        s1_meta = {
                            "grammar_mode": s1_mode,
                            "model_requested": s1.model,
                            "model_served": s1.model,
                            "t3_net_ms": 0.0,
                            "t4_ttft_ms": round(s1.latency_ms, 2),
                            "cost_usd": 0.0,
                            "malformed_count": 0,
                            "system1_used": True,
                            "system1_backend": s1.backend,
                            "system1_ms": round(s1.latency_ms, 2),
                            "system1_confidence": round(s1.confidence, 4),
                            "system1_margin": round(s1.margin, 4),
                            "system1_reason": s1.reason,
                            "tier": decision.tier,
                            "safety_verdict": decision.verdict,
                            "safety_reason": decision.reason,
                        }
                        if not decision.allowed:
                            rec = self._record(s1_action, t0_trigger_ns, t2_obs_ms, frame)
                            rec.update({**s1_meta, "t5_action_ms": 0.0, "executed": False,
                                        "error": decision.reason})
                            self._flush([rec])
                            self._emit({
                                "event": "safety", "verdict": decision.verdict,
                                "tier": decision.tier, "reason": decision.reason,
                                "action": s1_action.to_line(), "op": s1_action.op,
                                "fanout_k": 1, "vision_used": False,
                                "system1_used": True,
                                "gen_id": epoch_gen_id, "dry_run": self.dry_run,
                            })
                            await self._hud_banner(
                                f"TIER-{decision.tier} {decision.verdict.upper()} · "
                                f"{decision.reason}",
                                style="block",
                                duration_ms=2400,
                            )
                            result.status = (
                                "confirm_required"
                                if decision.verdict == VERDICT_CONFIRM else "blocked"
                            )
                            result.error = decision.reason
                            return result
                        if s1_action.op == "DONE":
                            rec = self._record(s1_action, t0_trigger_ns, t2_obs_ms, frame)
                            rec.update({**s1_meta, "t5_action_ms": 0.0, "executed": False})
                            self._flush([rec])
                            result.actions_executed.append(s1_action)
                            result.final_text = s1_action.text
                            result.status = "done"
                            self._emit({
                                "event": "system1", "action": s1_action.to_line(),
                                "op": s1_action.op, "t2_obs_ms": round(t2_obs_ms, 2),
                                "t3_net_ms": 0.0, "t4_ttft_ms": round(s1.latency_ms, 2),
                                "t5_action_ms": 0.0, "cost_usd": 0.0,
                                "system1_used": True,
                                "system1_backend": s1.backend,
                                "system1_confidence": round(s1.confidence, 4),
                                "fanout_k": 1, "vision_used": False,
                                "tier": decision.tier, "gen_id": epoch_gen_id,
                                "dry_run": self.dry_run,
                            })
                            return result
                        rec, ack = await self._dispatch(
                            s1_action, frame, t0_trigger_ns, t2_obs_ms, gen_id=epoch_gen_id,
                            hud_style="system1", system1_conf=s1.confidence,
                        )
                        rec.update({**s1_meta, "executed": True})
                        self._flush([rec])
                        result.actions_executed.append(s1_action)
                        self._emit({
                            "event": "system1", "action": s1_action.to_line(),
                            "op": s1_action.op,
                            "target_title": self._ax_target_title(s1_action, frame),
                            "t2_obs_ms": round(t2_obs_ms, 2),
                            "t3_net_ms": 0.0, "t4_ttft_ms": round(s1.latency_ms, 2),
                            "t5_action_ms": rec["t5_action_ms"], "cost_usd": 0.0,
                            "system1_used": True,
                            "system1_backend": s1.backend,
                            "system1_confidence": round(s1.confidence, 4),
                            "fanout_k": 1, "vision_used": False,
                            "tier": decision.tier, "gen_id": epoch_gen_id,
                            "dry_run": self.dry_run,
                        })
                        s1_label_tag = ""
                        s1_clicked_role = ""
                        if s1_action.op == "CLICK_AX" and s1_action.id is not None:
                            for el in frame.get("ax", []) or []:
                                if isinstance(el, dict) and el.get("id") == s1_action.id:
                                    s1_clicked_role = str(el.get("role") or "")
                                    lbl = str(
                                        el.get("title") or el.get("label")
                                        or el.get("description") or ""
                                    ).strip()
                                    if lbl:
                                        s1_label_tag = f" ({lbl[:40]})"
                                    break
                        history.append(
                            f"{s1_action.to_line()}{s1_label_tag} -> "
                            f"{'ok' if ack.get('ok', True) else ack.get('detail', 'err')}"
                        )
                        if not ack.get("ok", True):
                            if ack.get("detail") == "halted":
                                result.status, result.halted_reason = "halted", "bridge_halted"
                                self._emit({"event": "halt", "reason": "bridge_halted",
                                            "gen_id": epoch_gen_id, "dry_run": self.dry_run})
                                await self._hud_banner("HALTED · bridge_halted", style="halt")
                            else:
                                result.status = "error"
                                result.error = str(ack.get("detail", "ack_failed"))
                            return result
                        if not self.dry_run and s1_clicked_role in (
                            "AXPopUpButton", "AXMenuButton", "AXMenuItem",
                        ):
                            await asyncio.sleep(0.18)
                        continue
                if (
                    self.system1 is not None
                    and not frame.get("jpeg_b64")
                    and self._needs_pixel_escalation(task, frame, history)
                ):
                    t_esc = time.perf_counter()
                    full_frame = await self._snapshot()
                    t2_obs_ms += (time.perf_counter() - t_esc) * 1000.0
                    if full_frame.get("type") != "error":
                        frame = full_frame
                        ctx = SafetyContext.from_frame(frame, dry_run=self.dry_run)
                raw_ax = list(frame.get("ax", []) or [])
                route_policy = getattr(self.planner, "route_policy", None)
                route_decision: Any = None
                prepare_kw: dict[str, Any] = {
                    "frame": frame, "ax": raw_ax, "history": history,
                }
                if route_policy:
                    from .router import decide_route

                    route_decision = decide_route(
                        task, frame, raw_ax, history=history, policy=str(route_policy),
                    )
                    if (
                        route_decision.vision_mode in ("two_stage_glm_vlm", "single_stage")
                        and not frame.get("jpeg_b64")
                    ):
                        t_esc = time.perf_counter()
                        full_frame = await self._snapshot()
                        t2_obs_ms += (time.perf_counter() - t_esc) * 1000.0
                        if full_frame.get("type") != "error":
                            frame = full_frame
                            raw_ax = list(frame.get("ax", []) or [])
                            prepare_kw["frame"] = frame
                            prepare_kw["ax"] = raw_ax
                            ctx = SafetyContext.from_frame(frame, dry_run=self.dry_run)
                    prepare_kw["model"] = route_decision.model_alias
                    prepare_kw["vision_mode"] = route_decision.vision_mode
                try:
                    prepared = await self.planner.prepare(task, **prepare_kw)
                except Exception as exc:  # noqa: BLE001
                    msg = str(exc)
                    err = f"{type(exc).__name__}: {msg}" if msg else type(exc).__name__
                    result.status, result.error = "error", f"planner_prepare_error: {err}"
                    return result
                ax_stats = getattr(prepared, "ax_stats", None) or {}
                ax_raw_count = int(ax_stats.get("ax_raw_count", len(raw_ax)))
                ax_pruned_count = int(ax_stats.get("ax_pruned_count", len(raw_ax)))
                ax_reduction_pct = float(ax_stats.get("ax_reduction_pct", 0.0))
                router_ms = round(
                    float(ax_stats.get("router_ms", 0.0))
                    + (float(route_decision.router_ms) if route_decision is not None else 0.0),
                    3,
                )
                route_reason = route_decision.reason if route_decision is not None else None
                route_meta: dict[str, Any] = {
                    "ax_raw_count": ax_raw_count,
                    "ax_pruned_count": ax_pruned_count,
                    "ax_reduction_pct": ax_reduction_pct,
                    "router_ms": router_ms,
                }
                if self.system1 is not None:
                    route_meta["system1_used"] = False
                if route_reason is not None:
                    route_meta["route_reason"] = route_reason
                    route_meta["route_entropy"] = route_decision.entropy_score
                stream: PlannerStream | Any = None
                if route_decision is not None and self.fanout == "auto":
                    k = int(route_decision.fanout)
                else:
                    k = choose_k(task, frame, raw_ax, override=self.fanout)
                fanout_info: dict[str, Any] | None = None
                fk, fm = 1, None
                watch_task: asyncio.Task[dict[str, Any]] | None = None
                allow_app_switch = [False]
                if sub_q is not None:
                    watch_task = asyncio.create_task(
                        self._watch_interrupt(sub_q, frame, allow_app_switch)
                    )
                cancel_task: asyncio.Task[bool] = asyncio.create_task(self._cancel_event.wait())
                fan_task: asyncio.Task[Any] | None = None
                next_task: asyncio.Task[Action] | None = None
                epoch_records: list[dict[str, Any]] = []
                epoch_actions = 0
                loop = asyncio.get_running_loop()
                deadline = loop.time() + self.epoch_timeout
                outcome, error = "stream_end", None

                def _check_abort(
                    w_task: asyncio.Task[dict[str, Any]] | None = watch_task,
                    c_task: asyncio.Task[bool] = cancel_task,
                ) -> tuple[str | None, dict[str, Any] | None]:
                    if self._cancelled or c_task.done():
                        result.halted_reason = self._cancel_reason or "cancelled"
                        return "halted", None
                    if w_task is not None and w_task.done():
                        ev = w_task.result()
                        if ev.get("type") == "halt":
                            result.halted_reason = str(ev.get("reason", "esc_esc"))
                            return "halted", None
                        return "interrupted", ev
                    return None, None

                try:
                    if k == 3:
                        system1_tiebreak = (
                            getattr(self.system1, "tiebreak", None)
                            if self.system1 is not None else None
                        )
                        fan_task = asyncio.create_task(
                            open_fanout(
                                self.planner, prepared, task=task, ctx=ctx, k=3,
                                tiebreak_fn=system1_tiebreak,
                            )
                        )
                        f_wait: set[asyncio.Task[Any]] = {fan_task, cancel_task}
                        if watch_task is not None:
                            f_wait.add(watch_task)
                        f_done, _ = await asyncio.wait(
                            f_wait, timeout=max(0.0, deadline - loop.time()),
                            return_when=asyncio.FIRST_COMPLETED,
                        )
                        if not f_done:
                            outcome, error = "timeout", f"epoch_timeout:{self.epoch_timeout}s"
                        else:
                            abort_out, abort_frame = _check_abort()
                            if abort_out is not None:
                                outcome, pending_frame = abort_out, abort_frame
                            else:
                                try:
                                    stream = fan_task.result()
                                except PlannerError as exc:
                                    outcome, error = "error", str(exc)
                                else:
                                    fanout_info = stream.result.info_dict()
                                    fk = int(fanout_info["fanout_k"])
                                    fm = str(fanout_info["fanout_mode"])
                                fan_task = None
                    else:
                        stream = self.planner.open_stream(
                            prepared.messages, model=prepared.model,
                            wire_mode=prepared.wire_mode,
                        )
                    while stream is not None:
                        next_task = asyncio.create_task(stream.__anext__())
                        wait_set: set[asyncio.Task[Any]] = {next_task, cancel_task}
                        if watch_task is not None:
                            wait_set.add(watch_task)
                        done, _ = await asyncio.wait(
                            wait_set, timeout=max(0.0, deadline - loop.time()),
                            return_when=asyncio.FIRST_COMPLETED,
                        )
                        if not done:
                            outcome, error = "timeout", f"epoch_timeout:{self.epoch_timeout}s"
                            break
                        abort_out, abort_frame = _check_abort()
                        if abort_out is not None:
                            outcome, pending_frame = abort_out, abort_frame
                            break
                        try:
                            action = next_task.result()
                        except StopAsyncIteration:
                            next_task = None
                            break
                        except PlannerError as exc:
                            next_task = None
                            outcome, error = "error", str(exc)
                            break
                        next_task = None
                        if epoch_actions >= self.max_actions_per_epoch:
                            outcome, error = "error", "max_actions_per_epoch"
                            break
                        decision = await self.safety.check(action, ctx)
                        abort_out, abort_frame = _check_abort()
                        if abort_out is not None:
                            outcome, pending_frame = abort_out, abort_frame
                            break
                        rec = self._record(action, t0_trigger_ns, t2_obs_ms, frame,
                                           fanout_k=fk, fanout_mode=fm)
                        rec.update({"tier": decision.tier, "safety_verdict": decision.verdict,
                                    "safety_reason": decision.reason, **route_meta})
                        vision_used = bool(prepared.vision_summary or prepared.vision_metrics)
                        if not decision.allowed:
                            rec.update({"t5_action_ms": 0.0, "executed": False})
                            epoch_records.append(rec)
                            outcome = ("confirm_required"
                                       if decision.verdict == VERDICT_CONFIRM else "blocked")
                            error = decision.reason
                            self._emit({
                                "event": "safety", "verdict": decision.verdict,
                                "tier": decision.tier, "reason": decision.reason,
                                "action": action.to_line(), "op": action.op,
                                "fanout_k": fk, "vision_used": vision_used,
                                "gen_id": epoch_gen_id, "dry_run": self.dry_run,
                                **route_meta,
                            })
                            await self._hud_banner(
                                f"TIER-{decision.tier} {decision.verdict.upper()} · "
                                f"{decision.reason}",
                                style="block",
                                duration_ms=2400,
                            )
                            break
                        if action.op == "DONE":
                            await stream.drain_usage()
                            sm = stream.metrics
                            cost = round(sm.cost_usd() + _vision_cost(prepared.vision_metrics), 8)
                            rec.update({"t5_action_ms": 0.0, "executed": False})
                            epoch_records.append(rec)
                            result.actions_executed.append(action)
                            result.final_text, outcome = action.text, "done"
                            self._emit({
                                "event": "action", "action": action.to_line(), "op": action.op,
                                "t2_obs_ms": round(t2_obs_ms, 2),
                                "t3_net_ms": (None if sm.t3_net_ms is None
                                              else round(sm.t3_net_ms, 2)),
                                "t4_ttft_ms": (None if sm.t4_ttft_ms is None
                                               else round(sm.t4_ttft_ms, 2)),
                                "t5_action_ms": 0.0, "cost_usd": cost,
                                "model_served": sm.model_served or sm.model_requested,
                                "fanout_k": fk, "fanout_mode": fm, "vision_used": vision_used,
                                "tier": decision.tier, "gen_id": epoch_gen_id,
                                "dry_run": self.dry_run, **route_meta,
                            })
                            break
                        if action.op == "FOCUS":
                            allow_app_switch[0] = True
                        rec, ack = await self._dispatch(
                            action, frame, t0_trigger_ns, t2_obs_ms,
                            gen_id=epoch_gen_id, fanout_k=fk, fanout_mode=fm,
                        )
                        rec.update({"tier": decision.tier, "safety_verdict": decision.verdict,
                                    "safety_reason": decision.reason, "executed": True,
                                    **route_meta})
                        epoch_records.append(rec)
                        epoch_actions += 1
                        result.actions_executed.append(action)
                        sm = stream.metrics
                        cost = round(sm.cost_usd() + _vision_cost(prepared.vision_metrics), 8)
                        self._emit({
                            "event": "action", "action": action.to_line(), "op": action.op,
                            "target_title": self._ax_target_title(action, frame),
                            "t2_obs_ms": round(t2_obs_ms, 2),
                            "t3_net_ms": (None if sm.t3_net_ms is None
                                          else round(sm.t3_net_ms, 2)),
                            "t4_ttft_ms": (None if sm.t4_ttft_ms is None
                                           else round(sm.t4_ttft_ms, 2)),
                            "t5_action_ms": rec["t5_action_ms"], "cost_usd": cost,
                            "model_served": sm.model_served or sm.model_requested,
                            "fanout_k": fk, "fanout_mode": fm, "vision_used": vision_used,
                            "tier": decision.tier, "gen_id": epoch_gen_id,
                            "dry_run": self.dry_run, **route_meta,
                        })
                        clicked_role = ""
                        if action.op == "CLICK_AX" and action.id is not None:
                            for el in frame.get("ax", []) or []:
                                if isinstance(el, dict) and el.get("id") == action.id:
                                    clicked_role = str(el.get("role") or "")
                                    break
                        if action.op != "WAIT" or not ack.get("ok", True):
                            app_tag = str(frame.get("app") or "").strip()
                            label_tag = ""
                            if action.op == "CLICK_AX" and action.id is not None:
                                for el in frame.get("ax", []) or []:
                                    if isinstance(el, dict) and el.get("id") == action.id:
                                        lbl = str(
                                            el.get("title") or el.get("label")
                                            or el.get("description") or ""
                                        ).strip()
                                        if lbl:
                                            label_tag = f" ({lbl[:40]})"
                                        break
                            prefix = f"[{app_tag}] " if app_tag else ""
                            status_tag = (
                                "ok" if ack.get("ok", True) else ack.get("detail", "err")
                            )
                            history.append(
                                f"{prefix}{action.to_line()}{label_tag} -> {status_tag}"
                            )
                        if not ack.get("ok", True):
                            if ack.get("detail") == "halted":
                                outcome, result.halted_reason = "halted", "bridge_halted"
                            else:
                                outcome, error = "error", str(ack.get("detail", "ack_failed"))
                            break
                        if (
                            not self.dry_run
                            and clicked_role in ("AXPopUpButton", "AXMenuItem")
                        ):
                            # Structural menu/dropdown action: re-observe fresh AX layout
                            # before executing any subsequent stale CLICK_AX ids.
                            await asyncio.sleep(0.18)
                            break
                finally:
                    tasks = [
                        t for t in (fan_task, next_task, watch_task, cancel_task)
                        if t is not None
                    ]
                    for t in tasks:
                        if not t.done():
                            t.cancel()
                    if tasks:
                        await asyncio.gather(*tasks, return_exceptions=True)
                    if (fan_task is not None and not fan_task.cancelled()
                            and fan_task.exception() is None):
                        stream = stream or fan_task.result()
                    if stream is not None:
                        await stream.aclose()
                        extra = {"fanout_k": fk, **route_meta}
                        if fm is not None:
                            extra["fanout_mode"] = fm
                        if fanout_info is not None and hasattr(stream, "refresh_cost_estimate"):
                            extra["fanout_cost_estimated"] = stream.refresh_cost_estimate()
                        if error:
                            extra["error"] = error
                        self._attach_metrics(epoch_records, stream, prepared, extra)
                    elif error:
                        self._flush([{"tier": 0, "fanout_k": k, "gen_id": self.gen_id,
                                      "grammar_mode": self.planner.wire_mode, "error": error,
                                      **route_meta}])
                    self._flush(epoch_records)

                if outcome == "halted":
                    reason = result.halted_reason or "esc_esc"
                    self._emit({"event": "halt", "reason": reason,
                                "gen_id": epoch_gen_id, "dry_run": self.dry_run})
                    banner_txt = (
                        "HALTED · esc_esc (<600ms)"
                        if reason == "esc_esc"
                        else f"HALTED · {reason}"
                    )
                    await self._hud_banner(banner_txt, style="halt", duration_ms=1500)
                    result.status = outcome
                    return result
                if outcome == "done":
                    result.status = outcome
                    return result
                if outcome in ("confirm_required", "blocked", "timeout", "error"):
                    result.status, result.error = outcome, error
                    return result
                if outcome == "interrupted":
                    continue
                if epoch_actions == 0:
                    result.status = "error"
                    bad = stream.metrics.malformed_count > 0 or stream.metrics.error
                    result.error = ((stream.metrics.error or "malformed_output")
                                    if bad else "no_actions_emitted")
                    return result
            result.status, result.error = "max_epochs", f"max_epochs:{epoch_limit}"
            return result
        finally:
            if sub_q is not None and hasattr(self.bridge, "unsubscribe"):
                self.bridge.unsubscribe(sub_q)

    @property
    def records(self) -> list[dict[str, Any]]:
        return list(self._run_records)
