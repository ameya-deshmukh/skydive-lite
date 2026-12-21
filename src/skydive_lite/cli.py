"""Command-line entry point for ``skydive-lite``."""

from __future__ import annotations

import argparse
import asyncio
import inspect
import json
import os
import sys
import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import Any

from .bridge_client import BridgeClient, MockBridgeClient, bridge_binary, run_bridge_doctor
from .orchestrator import Orchestrator
from .planner import VISION_MODES, WIRE_MODES, Planner
from .system1 import (
    DEFAULT_CONFIDENCE_THRESHOLD,
    SYSTEM1_MODES,
    create_system1,
    system1_status,
)
from .telemetry import TelemetryLogger

_ANSI = {
    "reset": "\x1b[0m",
    "dim": "\x1b[2m",
    "green": "\x1b[1;32m",
    "cyan": "\x1b[1;36m",
    "red": "\x1b[1;31m",
    "amber": "\x1b[1;33m",
    "blue": "\x1b[1;34m",
    "violet": "\x1b[1;35m",
}

_MODEL_HELP = "ultrafast|standard|kimi|auto|adaptive|cost-first|<id>"


def format_ansi_ticker(event: dict[str, Any], *, color: bool | None = None) -> str:
    """Format an orchestrator six-clock event into a single-line stderr ticker."""
    use_color = (not bool(os.environ.get("NO_COLOR"))) if color is None else bool(color)

    def _c(code: str, text: str) -> str:
        return f"{_ANSI[code]}{text}{_ANSI['reset']}" if use_color else text

    def _ms(val: Any) -> str:
        return "-" if val is None else f"{float(val):.0f}ms"

    kind = str(event.get("event") or "info")
    if kind == "info":
        msg = str(event.get("message") or "")
        return f"{_c('blue', '[INFO]')} {msg}".rstrip()
    if kind == "summary":
        status = str(event.get("status") or "done").upper()
        tone = "green" if status == "DONE" else ("amber" if "CONFIRM" in status else "red")
        detail = str(event.get("detail") or "")
        return f"{_c(tone, f'[{status}]')} {detail}".rstrip()
    if kind == "voice":
        text = str(event.get("transcript") or "")
        backend = str(event.get("backend") or "asr")
        asr_ms = _ms(event.get("t1_asr_ms"))
        return f"{_c('blue', '[VOICE]')} {text!r}  {_c('dim', f'asr={asr_ms} ({backend})')}"
    if kind == "halt":
        reason = str(event.get("reason") or "halted")
        return f"{_c('red', '[HALT]')} {reason}"
    if kind == "safety":
        tier = event.get("tier", 1)
        verdict = str(event.get("verdict") or "block").upper()
        action = str(event.get("action") or event.get("op") or "")
        reason = str(event.get("reason") or "")
        badge = _c("red", f"[TIER-{tier} {verdict}]")
        return f"{badge} {action}  {_c('dim', reason)}".rstrip()

    action = str(event.get("action") or event.get("op") or "")
    target_title = str(event.get("target_title") or "").strip()
    if target_title and action.startswith(("CLICK_AX ", "DBLCLICK_AX ")):
        action = f'{action} ("{target_title}")'
    dry = bool(event.get("dry_run", True))
    if kind == "fastpath":
        badge = _c("cyan", "[FASTPATH]")
    elif kind == "system1":
        conf = event.get("system1_confidence")
        pct = f" {int(round(float(conf) * 100))}%" if isinstance(conf, (int, float)) else ""
        badge = _c("cyan" if dry else "violet", f"[SYS1{pct}]")
    elif dry:
        badge = _c("cyan", "[DRY-RUN]")
    else:
        badge = _c("green", "[LIVE]")

    clocks = (
        f"obs={_ms(event.get('t2_obs_ms'))} "
        f"net={_ms(event.get('t3_net_ms'))} "
        f"ttft={_ms(event.get('t4_ttft_ms'))} "
        f"act={_ms(event.get('t5_action_ms'))}"
    )
    tags: list[str] = []
    if int(event.get("fanout_k") or 1) > 1:
        tags.append(_c("blue", f"K={int(event['fanout_k'])}"))
    if event.get("vision_used"):
        tags.append(_c("amber", "VLM"))
    raw_n = event.get("ax_raw_count")
    pruned_n = event.get("ax_pruned_count")
    if isinstance(raw_n, int) and isinstance(pruned_n, int) and raw_n > pruned_n:
        tags.append(_c("cyan", f"AX {raw_n}->{pruned_n}"))
    if event.get("route_reason"):
        tags.append(_c("blue", str(event["route_reason"])))
    model_served = str(event.get("model_served") or "").rsplit("/", 1)[-1]
    if model_served and kind == "action" and event.get("op") == "DONE":
        tags.append(_c("amber" if "ultrafast" in model_served else "dim", model_served))
    cost = event.get("cost_usd")
    cost_str = f"${float(cost):.5f}" if isinstance(cost, (int, float)) else ""
    parts = [badge, action, _c("dim", clocks), *tags]
    if cost_str:
        parts.append(_c("dim", cost_str))
    return "  ".join(p for p in parts if p)


def _make_ticker(args: argparse.Namespace) -> Callable[[dict[str, Any]], None] | None:
    pretty = getattr(args, "pretty", None)
    enabled = pretty is True or (pretty is None and sys.stderr.isatty())
    if not enabled:
        return None
    use_color = not bool(os.environ.get("NO_COLOR"))

    def _emit(event: dict[str, Any]) -> None:
        sys.stderr.write(format_ansi_ticker(event, color=use_color) + "\n")
        sys.stderr.flush()

    return _emit


def _supported_kwargs(fn: Any, kwargs: dict[str, Any]) -> dict[str, Any]:
    sig = inspect.signature(fn)
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()):
        return kwargs
    return {k: v for k, v in kwargs.items() if k in sig.parameters}


def _add_optics_flags(subparser: argparse.ArgumentParser) -> None:
    subparser.add_argument(
        "--hud", action="store_true", default=False,
        help="Show non-interactive click-through HUD target overlay (macOS)",
    )
    subparser.add_argument(
        "--pretty", action=argparse.BooleanOptionalAction, default=None,
        help="Emit live ANSI six-clock ticker on stderr (stdout stays pure JSON)",
    )


def _add_system1_flags(subparser: argparse.ArgumentParser) -> None:
    subparser.add_argument(
        "--system1", choices=SYSTEM1_MODES, default="off",
        help="Opt-in System-1 single-pass scorer / local SLM "
             "(off|auto|lexical|mlx|openai-compat; default: off)",
    )
    subparser.add_argument(
        "--system1-model", default=None,
        help="Open-weights model ID for --system1 mlx or openai-compat",
    )
    subparser.add_argument(
        "--system1-url", default=None,
        help="Localhost OpenAI-compatible URL for --system1 openai-compat",
    )
    subparser.add_argument(
        "--system1-adapter", default=None,
        help="Optional LoRA adapter path/directory for local --system1 mlx scorer",
    )
    subparser.add_argument(
        "--system1-threshold", type=float, default=DEFAULT_CONFIDENCE_THRESHOLD,
        help="Calibrated confidence threshold (0-1) required before System-1 dispatches",
    )


def _build_system1(args: argparse.Namespace) -> Any:
    kw = _supported_kwargs(create_system1, {
        "model": getattr(args, "system1_model", None),
        "base_url": getattr(args, "system1_url", None),
        "adapter_path": getattr(args, "system1_adapter", None),
        "threshold": float(getattr(args, "system1_threshold", DEFAULT_CONFIDENCE_THRESHOLD)),
    })
    return create_system1(getattr(args, "system1", "off"), **kw)


async def _doctor(binary: str | None = None) -> tuple[int, dict[str, Any]]:
    path = bridge_binary() if binary is None else Path(binary)
    from . import asr
    if not path.exists():
        return 1, {"ok": False, "error": "bridge_binary_missing", "path": str(path),
                   "asr": asr.asr_status(), "system1": system1_status()}
    try:
        info = await run_bridge_doctor(path)
    except Exception as exc:  # noqa: BLE001 - surface any doctor failure as JSON
        return 1, {"ok": False, "error": str(exc), "path": str(path),
                   "asr": asr.asr_status(), "system1": system1_status()}
    return 0, {"ok": True, "binary": str(path), "asr": asr.asr_status(),
               "system1": system1_status(), **info}


async def _execute_task(
    args: argparse.Namespace,
    task: str,
    *,
    ticker: Callable[[dict[str, Any]], None] | None = None,
    bridge: Any = None,
    system1: Any = None,
) -> tuple[int, dict[str, Any]]:
    # Dry-run is ALWAYS the default; only an explicit --live flag disables it.
    dry_run = not bool(args.live)
    hud = bool(args.hud)
    prune_ax = not bool(getattr(args, "no_prune_ax", False))
    emit = ticker if ticker is not None else _make_ticker(args)
    owns_system1 = system1 is None
    if owns_system1:
        try:
            system1 = _build_system1(args)
        except Exception as exc:  # noqa: BLE001
            return 2, {"ok": False, "error": str(exc)}
    planner = Planner(
        api_key=os.environ.get("FIREWORKS_API_KEY"), wire_mode=args.wire_mode,
        vision_mode=args.vision_mode, model=args.model, prune_ax=prune_ax,
    )
    telemetry = TelemetryLogger(
        args.jsonl, config=args.config, task_id=args.task_id or "cli",
        trial=args.trial, dry_run=dry_run,
    )
    owns_bridge = bridge is None
    if owns_bridge:
        if args.mock_bridge:
            bridge = await MockBridgeClient(dry_run=dry_run).start()
        else:
            b_kw = _supported_kwargs(BridgeClient.__init__, {"dry_run": dry_run, "hud": hud})
            bridge = await BridgeClient(**b_kw).start()
    try:
        if owns_system1 and system1 is not None and hasattr(system1, "warmup"):
            if emit is not None:
                emit({"event": "info", "message": f"Warming System-1 ({system1.backend})..."})
            await system1.warmup()
        orch = Orchestrator(
            planner=planner, bridge=bridge, telemetry=telemetry, dry_run=dry_run,
            allow_apps=args.allow_app, max_epochs=args.max_epochs, fanout=args.fanout,
            task_id=args.task_id or "cli", config=args.config, trial=args.trial,
            on_event=emit, hud=hud, system1=system1,
        )
        result = await orch.run(task)
        if emit is not None:
            s1_hits = sum(1 for r in result.records if r.get("system1_used"))
            total_cost = sum(float(r.get("cost_usd") or 0.0) for r in result.records)
            emit({
                "event": "summary",
                "status": result.status,
                "detail": (
                    f"actions={len(result.actions_executed)} epochs={result.epochs} "
                    f"sys1_hits={s1_hits} cost=${total_cost:.5f}"
                ),
            })
        if hud and not args.mock_bridge and owns_bridge:
            if result.status == "done" and hasattr(bridge, "hud_banner"):
                await bridge.hud_banner("DONE", style="live", duration_ms=700)
            await asyncio.sleep(0.45)
    finally:
        if owns_bridge:
            await bridge.close()
        await planner.aclose()
        if owns_system1 and system1 is not None:
            await system1.aclose()
    code = 0 if result.status == "done" else 1
    return code, {"ok": code == 0, "dry_run": dry_run, **result.to_dict()}


async def _run_task(args: argparse.Namespace) -> tuple[int, dict[str, Any]]:
    task = args.task or args.task_opt
    if not task:
        return 2, {"ok": False, "error": "missing task (pass positional or --task)"}
    return await _execute_task(args, task)


async def _run_voice(args: argparse.Namespace) -> tuple[int, dict[str, Any]]:
    from . import asr

    dry_run = not bool(args.live)
    hud = bool(args.hud)
    ticker = _make_ticker(args)
    tmpdir: tempfile.TemporaryDirectory[str] | None = None
    bridge: Any = None
    system1: Any = None
    try:
        try:
            system1 = _build_system1(args)
        except Exception as exc:  # noqa: BLE001
            return 2, {"ok": False, "dry_run": dry_run, "error": str(exc)}

        async def _warm_runtime() -> None:
            nonlocal bridge
            if args.mock_bridge:
                bridge = await MockBridgeClient(dry_run=dry_run).start()
            else:
                b_kw = _supported_kwargs(BridgeClient.__init__, {"dry_run": dry_run, "hud": hud})
                bridge = await BridgeClient(**b_kw).start()
            if hud and not args.wav and hasattr(bridge, "hud_banner"):
                await bridge.hud_banner(
                    f"LISTENING ({args.seconds:g}s)...",
                    style="info",
                    duration_ms=int(max(1000, args.seconds * 1000)),
                )
            if system1 is not None and hasattr(system1, "warmup"):
                await system1.warmup()

        if args.wav:
            wav_path = Path(args.wav)
            await _warm_runtime()
        else:
            tmpdir = tempfile.TemporaryDirectory(prefix="skydive-voice-")
            wav_path = Path(tmpdir.name) / "mic.wav"
            if ticker is not None:
                ticker({
                    "event": "info",
                    "message": f"Listening on microphone for {args.seconds:g}s...",
                })
            try:
                await asyncio.gather(
                    asyncio.to_thread(asr.record_mic_wav, wav_path, args.seconds),
                    _warm_runtime(),
                )
            except (RuntimeError, ValueError) as exc:
                return 2, {"ok": False, "dry_run": dry_run, "error": str(exc)}
        transcript = asr.transcribe_wav(wav_path, backend=args.backend)
        if transcript.error or not transcript.text.strip():
            return 1, {
                "ok": False, "dry_run": dry_run,
                "error": transcript.error or "empty_transcript",
                "transcript": transcript.to_dict(),
            }
        if hud and bridge is not None and hasattr(bridge, "hud_banner"):
            preview = transcript.text if len(transcript.text) <= 44 else transcript.text[:43] + "…"
            await bridge.hud_banner(
                f'VOICE ({transcript.latency_ms:.0f}ms): "{preview}"',
                style="info",
                duration_ms=1400,
            )
        if ticker is not None:
            ticker({
                "event": "voice", "transcript": transcript.text,
                "t1_asr_ms": transcript.latency_ms, "backend": transcript.backend,
                "dry_run": dry_run,
            })
        code, payload = await _execute_task(
            args, transcript.text, ticker=ticker, bridge=bridge, system1=system1
        )
        if hud and not args.mock_bridge and bridge is not None:
            if code == 0 and hasattr(bridge, "hud_banner"):
                await bridge.hud_banner("DONE", style="live", duration_ms=700)
            await asyncio.sleep(0.45)
        return code, {
            **payload,
            "t1_asr_ms": round(transcript.latency_ms, 2),
            "transcript": transcript.to_dict(),
        }
    finally:
        if bridge is not None:
            await bridge.close()
        if system1 is not None:
            await system1.aclose()
        if tmpdir is not None:
            tmpdir.cleanup()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="skydive-lite", description="Lean macOS open-weights computer-use agent.")
    sub = parser.add_subparsers(dest="command", required=True)
    p_doctor = sub.add_parser("doctor", help="Check native bridge and OS permissions")
    p_doctor.add_argument("--binary", default=None, help="Path to macos_bridge binary")

    p_run = sub.add_parser("run", help="Run the agent on a task")
    p_run.add_argument("task", nargs="?", default=None, help="Natural-language task")
    p_run.add_argument("--task", dest="task_opt", default=None, help="Task text")
    p_run.add_argument("--dry-run", action="store_true", default=False, help="Dry-run (default)")
    p_run.add_argument("--live", action="store_true", default=False, help="Enable live OS input")
    p_run.add_argument("--model", default="ultrafast", help=_MODEL_HELP)
    p_run.add_argument("--wire-mode", choices=WIRE_MODES, default=None)
    p_run.add_argument("--vision-mode", choices=VISION_MODES, default=None)
    p_run.add_argument("--fanout", choices=("auto", "1", "3"), default="auto",
                       help="Speculative fan-out K override (adaptive policy by default)")
    p_run.add_argument("--max-epochs", type=int, default=8)
    p_run.add_argument("--jsonl", default=None, help="Append telemetry JSONL to this path")
    p_run.add_argument("--mock-bridge", action="store_true", help="Use deterministic mock bridge")
    p_run.add_argument("--no-prune-ax", action="store_true", default=False,
                       help="Disable query-aware AX tree compression (send full AX table)")
    p_run.add_argument("--allow-app", action="append", default=None)
    p_run.add_argument("--config", default="cli")
    p_run.add_argument("--task-id", default=None)
    p_run.add_argument("--trial", type=int, default=0)
    _add_optics_flags(p_run)
    _add_system1_flags(p_run)

    p_voice = sub.add_parser("voice", help="Record or transcribe local audio and run the task")
    p_voice.add_argument("--wav", default=None, help="16 kHz WAV file (records mic if omitted)")
    p_voice.add_argument("--seconds", type=float, default=4.0,
                         help="Mic recording duration in seconds when --wav is omitted")
    p_voice.add_argument(
        "--backend",
        choices=("auto", "whisper_server", "parakeet_mlx", "whisper_cpp", "stub"),
        default="auto",
        help="Local ASR backend",
    )
    p_voice.add_argument("--dry-run", action="store_true", default=False, help="Dry-run (default)")
    p_voice.add_argument("--live", action="store_true", default=False, help="Enable live OS input")
    p_voice.add_argument("--model", default="ultrafast", help=_MODEL_HELP)
    p_voice.add_argument("--wire-mode", choices=WIRE_MODES, default=None)
    p_voice.add_argument("--vision-mode", choices=VISION_MODES, default=None)
    p_voice.add_argument("--fanout", choices=("auto", "1", "3"), default="auto")
    p_voice.add_argument("--max-epochs", type=int, default=8)
    p_voice.add_argument("--jsonl", default=None, help="Append telemetry JSONL to this path")
    p_voice.add_argument("--mock-bridge", action="store_true", help="Use deterministic mock bridge")
    p_voice.add_argument("--no-prune-ax", action="store_true", default=False,
                         help="Disable query-aware AX tree compression")
    p_voice.add_argument("--allow-app", action="append", default=None)
    p_voice.add_argument("--config", default="voice")
    p_voice.add_argument("--task-id", default="voice")
    p_voice.add_argument("--trial", type=int, default=0)
    _add_optics_flags(p_voice)
    _add_system1_flags(p_voice)

    p_bench = sub.add_parser("bench", help="Run the benchmark suite against FixtureApp")
    p_bench.add_argument("--suite", choices=("a", "b", "all"), default="b")
    p_bench.add_argument("--tasks", default=None,
                         help="Comma-separated task filter within the suite (T1,T2,S1...)")
    p_bench.add_argument("--config", default=None,
                         help="Config row name (default: dryrun-scripted|live-<model>)")
    p_bench.add_argument("--trials", type=int, default=None)
    p_bench.add_argument("--dry-run", action="store_true", default=False,
                         help="Dry-run via FixtureApp headless sim (default)")
    p_bench.add_argument("--live", action="store_true", default=False,
                         help="Live: real Fireworks planner + native bridge dispatch")
    p_bench.add_argument("--model", default="ultrafast",
                         help=f"Planner model for --live/--sim-display ({_MODEL_HELP})")
    p_bench.add_argument("--fanout", choices=("auto", "1", "3"), default="auto")
    p_bench.add_argument("--wire-mode", choices=WIRE_MODES, default=None)
    p_bench.add_argument("--vision-mode", choices=VISION_MODES, default=None,
                         help="Vision policy (adaptive_ax_vlm|two_stage_glm_vlm|single_stage)")
    p_bench.add_argument("--sim-display", action="store_true", default=False,
                         help="Real Fireworks planner through FixtureApp's simulated "
                              "bridge (model timings/costs real; display simulated)")
    p_bench.add_argument("--no-prune-ax", action="store_true", default=False,
                         help="Disable query-aware AX tree compression")
    p_bench.add_argument("--allow-app", action="append", default=None)
    p_bench.add_argument("--port", type=int, default=None)
    p_bench.add_argument("--seed", type=int, default=7)
    p_bench.add_argument("--out-dir", default=None, help="JSONL output directory")
    p_bench.add_argument("--report", action="store_true", default=False,
                         help="Also regenerate BENCHMARKS.md")
    _add_optics_flags(p_bench)
    _add_system1_flags(p_bench)

    p_sweep = sub.add_parser(
        "sweep", help="Benchmark sweep: SPECS.md config rows + report + SVG charts")
    p_sweep.add_argument("--live", action="store_true", default=False,
                         help="Live OS dispatch (only if doctor permissions are OK)")
    p_sweep.add_argument("--extensive", action="store_true", default=False,
                         help="Full 7-config sweep (Suite A N=30, Suite B 12x3, "
                              "incl. vlm2stage ablation & kimi, BENCHMARKS.md + SVGs)")
    p_sweep.add_argument("--include-kimi", action="store_true", default=False,
                         help="Include optional kimi-ultrafast-fan1 row")
    p_sweep.add_argument("--suite-a-trials", type=int, default=None,
                         help="Suite A trials (default: 30 with --extensive, else 15)")
    p_sweep.add_argument("--suite-b-trials", type=int, default=None,
                         help="Suite B repeats/task (default: 3 with --extensive, else 2)")
    p_sweep.add_argument("--out-dir", default=None)
    p_sweep.add_argument("--report-out", default=None, help="Output Markdown report path")
    p_sweep.add_argument("--charts-dir", default=None, help="Output SVG charts directory")
    p_sweep.add_argument("--seed", type=int, default=7)
    _add_optics_flags(p_sweep)
    _add_system1_flags(p_sweep)

    p_real = sub.add_parser(
        "real-bench", help="Run Suite C real native macOS app benchmarks (R1-R10)")
    p_real.add_argument("--tasks", default=None,
                        help="Comma-separated Suite C task filter (R1..R10)")
    p_real.add_argument("--trials", type=int, default=1)
    p_real.add_argument("--dry-run", action="store_true", default=False,
                        help="Dry-run via mock bridge (default)")
    p_real.add_argument("--live", action="store_true", default=False,
                        help="Live macOS app execution via native bridge")
    p_real.add_argument("--model", default="ultrafast", help=_MODEL_HELP)
    p_real.add_argument("--fanout", choices=("auto", "1", "3"), default="auto")
    p_real.add_argument("--vision-mode", choices=VISION_MODES, default=None)
    p_real.add_argument("--no-prune-ax", action="store_true", default=False,
                        help="Disable query-aware AX tree compression")
    p_real.add_argument("--save-redaction-proof", default=None,
                        help="Write annotated R6 BGRA redaction proof PNG to this path")
    p_real.add_argument("--config", default=None)
    p_real.add_argument("--out-dir", default=None, help="JSONL output directory")
    p_real.add_argument("--report", action="store_true", default=False,
                        help="Also regenerate BENCHMARKS.md")
    _add_optics_flags(p_real)
    _add_system1_flags(p_real)

    args = parser.parse_args(argv)

    if args.command == "doctor":
        code, result = asyncio.run(_doctor(args.binary))
        print(json.dumps(result, indent=2, sort_keys=True))
        return code
    if args.command == "run":
        code, result = asyncio.run(_run_task(args))
        print(json.dumps(result, indent=2, sort_keys=True, default=str))
        return code
    if args.command == "voice":
        code, result = asyncio.run(_run_voice(args))
        print(json.dumps(result, indent=2, sort_keys=True, default=str))
        return code
    if args.command == "bench":
        code, result = asyncio.run(_run_bench(args))
        print(json.dumps(result, indent=2, sort_keys=True, default=str))
        return code
    if args.command == "sweep":
        code, result = asyncio.run(_run_sweep(args))
        print(json.dumps(result, indent=2, sort_keys=True, default=str))
        return code
    if args.command == "real-bench":
        code, result = asyncio.run(_run_real_bench(args))
        print(json.dumps(result, indent=2, sort_keys=True, default=str))
        return code
    print(json.dumps({"ok": False, "error": f"{args.command} not implemented yet"}))
    return 2


async def _run_bench(args: argparse.Namespace) -> tuple[int, dict[str, Any]]:
    from bench.runner import run_bench

    # Dry-run is ALWAYS the default; only an explicit --live flag disables it.
    live = bool(args.live)
    sim_display = bool(args.sim_display) and not live
    dry_run = not live
    if (live or sim_display) and not os.environ.get("FIREWORKS_API_KEY"):
        return 2, {"ok": False, "error": "FIREWORKS_API_KEY is not set "
                                         "(--live/--sim-display need it)"}
    tasks = [t.strip().upper() for t in (args.tasks or "").split(",") if t.strip()] or None
    config = args.config or (f"live-{args.model}" if live else
                             (f"simdisplay-{args.model}" if sim_display
                              else "dryrun-scripted"))
    try:
        system1 = _build_system1(args)
    except Exception as exc:  # noqa: BLE001
        return 2, {"ok": False, "error": str(exc)}
    kw = _supported_kwargs(run_bench, {
        "suite": args.suite, "tasks": tasks, "trials": args.trials, "config": config,
        "dry_run": dry_run, "live": live, "sim_display": sim_display, "model": args.model,
        "fanout": args.fanout, "wire_mode": args.wire_mode, "vision_mode": args.vision_mode,
        "prune_ax": not bool(getattr(args, "no_prune_ax", False)),
        "out_dir": Path(args.out_dir) if args.out_dir else None,
        "port": args.port, "seed": args.seed, "report": args.report,
        "hud": bool(args.hud), "on_event": _make_ticker(args), "system1": system1,
    })
    try:
        if system1 is not None and hasattr(system1, "warmup"):
            await system1.warmup()
        result = await run_bench(**kw)
    except Exception as exc:  # noqa: BLE001 - surface any bench failure as JSON
        return 1, {"ok": False, "error": str(exc)}
    finally:
        if system1 is not None:
            await system1.aclose()
    return 0, {"ok": True, "dry_run": dry_run, **result}


async def _run_sweep(args: argparse.Namespace) -> tuple[int, dict[str, Any]]:
    from bench.runner import run_sweep

    from .bridge_client import bridge_binary

    if not os.environ.get("FIREWORKS_API_KEY"):
        return 2, {"ok": False, "error": "FIREWORKS_API_KEY is not set (sweep needs it)"}
    live, fallback = bool(args.live), None
    if live:
        # NEVER dispatch live OS events unless doctor confirms both permissions.
        path = bridge_binary()
        if not path.exists():
            return 2, {"ok": False, "error": "bridge_binary_missing", "path": str(path)}
        _, info = await _doctor()
        if not (info.get("screen_recording_ok") and info.get("accessibility_ok")):
            live, fallback = False, (
                f"doctor_not_ok: screen_recording_ok={info.get('screen_recording_ok')} "
                f"accessibility_ok={info.get('accessibility_ok')}")
    try:
        system1 = _build_system1(args)
    except Exception as exc:  # noqa: BLE001
        return 2, {"ok": False, "error": str(exc)}
    kw = _supported_kwargs(run_sweep, {
        "suite_a_trials": args.suite_a_trials, "suite_b_trials": args.suite_b_trials,
        "live": live, "include_kimi": bool(args.include_kimi),
        "extensive": bool(args.extensive),
        "out_dir": Path(args.out_dir) if args.out_dir else None,
        "report_out": Path(args.report_out) if args.report_out else None,
        "charts_dir": Path(args.charts_dir) if args.charts_dir else None,
        "seed": args.seed, "hud": bool(args.hud), "on_event": _make_ticker(args),
        "system1": system1,
    })
    try:
        if system1 is not None and hasattr(system1, "warmup"):
            await system1.warmup()
        result = await run_sweep(**kw)
    except Exception as exc:  # noqa: BLE001 - surface any sweep failure as JSON
        return 1, {"ok": False, "error": str(exc)}
    finally:
        if system1 is not None:
            await system1.aclose()
    out: dict[str, Any] = {"ok": True, "live": live,
                           "display_mode": "live" if live else "simulated",
                           "label": "[simulated-display]" if not live else "[live-display]"}
    if fallback:
        out["fallback_reason"] = fallback
    return 0, {**out, **{k: v for k, v in result.items() if k != "markdown"}}


async def _run_real_bench(args: argparse.Namespace) -> tuple[int, dict[str, Any]]:
    from bench.real_apps import run_real_bench

    # Dry-run is ALWAYS the default; only an explicit --live flag disables it.
    live = bool(args.live)
    dry_run = not live
    if live and not os.environ.get("FIREWORKS_API_KEY"):
        return 2, {"ok": False, "error": "FIREWORKS_API_KEY is not set (--live needs it)"}
    tasks = [t.strip().upper() for t in (args.tasks or "").split(",") if t.strip()] or None
    try:
        system1 = _build_system1(args)
    except Exception as exc:  # noqa: BLE001
        return 2, {"ok": False, "error": str(exc)}
    proof = Path(args.save_redaction_proof) if args.save_redaction_proof else None
    config = args.config or (f"real-apps-{args.model}" if live else "real-apps-dryrun")
    kw = _supported_kwargs(run_real_bench, {
        "tasks": tasks, "trials": args.trials, "config": config,
        "dry_run": dry_run, "live": live, "model": args.model, "fanout": args.fanout,
        "vision_mode": args.vision_mode, "hud": bool(args.hud),
        "prune_ax": not bool(getattr(args, "no_prune_ax", False)),
        "save_redaction_proof": proof,
        "on_event": _make_ticker(args), "system1": system1,
        "out_dir": Path(args.out_dir) if args.out_dir else None,
        "report": bool(getattr(args, "report", False)),
    })
    try:
        if system1 is not None and hasattr(system1, "warmup"):
            await system1.warmup()
        result = await run_real_bench(**kw)
    except Exception as exc:  # noqa: BLE001 - surface any real-bench failure as JSON
        return 1, {"ok": False, "error": str(exc)}
    finally:
        if system1 is not None:
            await system1.aclose()
    return 0, {"ok": True, "dry_run": dry_run, **result}


if __name__ == "__main__":
    raise SystemExit(main())
