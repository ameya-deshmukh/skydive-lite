"""Command-line entry point for ``skydive-lite``."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
from pathlib import Path
from typing import Any

from .bridge_client import BridgeClient, MockBridgeClient, bridge_binary, run_bridge_doctor
from .orchestrator import Orchestrator
from .planner import VISION_MODES, WIRE_MODES, Planner
from .telemetry import TelemetryLogger


async def _doctor(binary: str | None = None) -> tuple[int, dict[str, Any]]:
    path = bridge_binary() if binary is None else Path(binary)
    from . import asr
    if not path.exists():
        return 1, {"ok": False, "error": "bridge_binary_missing", "path": str(path),
                   "asr": asr.asr_status()}
    try:
        info = await run_bridge_doctor(path)
    except Exception as exc:  # noqa: BLE001 - surface any doctor failure as JSON
        return 1, {"ok": False, "error": str(exc), "path": str(path),
                   "asr": asr.asr_status()}
    return 0, {"ok": True, "binary": str(path), "asr": asr.asr_status(), **info}


async def _run_task(args: argparse.Namespace) -> tuple[int, dict[str, Any]]:
    # Dry-run is ALWAYS the default; only an explicit --live flag disables it.
    dry_run = not bool(args.live)
    task = args.task or args.task_opt
    if not task:
        return 2, {"ok": False, "error": "missing task (pass positional or --task)"}
    planner = Planner(
        api_key=os.environ.get("FIREWORKS_API_KEY"), wire_mode=args.wire_mode,
        vision_mode=args.vision_mode, model=args.model,
    )
    telemetry = TelemetryLogger(
        args.jsonl, config=args.config, task_id=args.task_id or "cli",
        trial=args.trial, dry_run=dry_run,
    )
    bridge: Any = (
        await MockBridgeClient(dry_run=dry_run).start() if args.mock_bridge
        else await BridgeClient(dry_run=dry_run).start()
    )
    try:
        orch = Orchestrator(
            planner=planner, bridge=bridge, telemetry=telemetry, dry_run=dry_run,
            allow_apps=args.allow_app, max_epochs=args.max_epochs, fanout=args.fanout,
            task_id=args.task_id or "cli", config=args.config, trial=args.trial,
        )
        result = await orch.run(task)
    finally:
        await bridge.close()
        await planner.aclose()
    code = 0 if result.status == "done" else 1
    return code, {"ok": code == 0, "dry_run": dry_run, **result.to_dict()}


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
    p_run.add_argument("--model", default="ultrafast", help="ultrafast|standard|kimi|auto|<id>")
    p_run.add_argument("--wire-mode", choices=WIRE_MODES, default=None)
    p_run.add_argument("--vision-mode", choices=VISION_MODES, default=None)
    p_run.add_argument("--fanout", choices=("auto", "1", "3"), default="auto",
                       help="Speculative fan-out K override (adaptive policy by default)")
    p_run.add_argument("--max-epochs", type=int, default=8)
    p_run.add_argument("--jsonl", default=None, help="Append telemetry JSONL to this path")
    p_run.add_argument("--mock-bridge", action="store_true", help="Use deterministic mock bridge")
    p_run.add_argument("--allow-app", action="append", default=None)
    p_run.add_argument("--config", default="cli")
    p_run.add_argument("--task-id", default=None)
    p_run.add_argument("--trial", type=int, default=0)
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
                         help="Planner model for --live/--sim-display"
                              " (ultrafast|standard|kimi|auto)")
    p_bench.add_argument("--fanout", choices=("auto", "1", "3"), default="auto")
    p_bench.add_argument("--wire-mode", choices=WIRE_MODES, default=None)
    p_bench.add_argument("--vision-mode", choices=VISION_MODES, default=None,
                         help="Vision policy (adaptive_ax_vlm|two_stage_glm_vlm|single_stage)")
    p_bench.add_argument("--sim-display", action="store_true", default=False,
                         help="Real Fireworks planner through FixtureApp's simulated "
                              "bridge (model timings/costs real; display simulated)")
    p_bench.add_argument("--allow-app", action="append", default=None)
    p_bench.add_argument("--port", type=int, default=None)
    p_bench.add_argument("--seed", type=int, default=7)
    p_bench.add_argument("--out-dir", default=None, help="JSONL output directory")
    p_bench.add_argument("--report", action="store_true", default=False,
                         help="Also regenerate BENCHMARKS.md")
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
    args = parser.parse_args(argv)

    if args.command == "doctor":
        code, result = asyncio.run(_doctor(args.binary))
        print(json.dumps(result, indent=2, sort_keys=True))
        return code
    if args.command == "run":
        code, result = asyncio.run(_run_task(args))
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
        result = await run_bench(
            suite=args.suite, tasks=tasks, trials=args.trials, config=config,
            dry_run=dry_run, live=live, sim_display=sim_display, model=args.model,
            fanout=args.fanout, wire_mode=args.wire_mode, vision_mode=args.vision_mode,
            out_dir=Path(args.out_dir) if args.out_dir else None,
            port=args.port, seed=args.seed, report=args.report)
    except Exception as exc:  # noqa: BLE001 - surface any bench failure as JSON
        return 1, {"ok": False, "error": str(exc)}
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
        result = await run_sweep(
            suite_a_trials=args.suite_a_trials, suite_b_trials=args.suite_b_trials,
            live=live, include_kimi=bool(args.include_kimi),
            extensive=bool(args.extensive),
            out_dir=Path(args.out_dir) if args.out_dir else None,
            report_out=Path(args.report_out) if args.report_out else None,
            charts_dir=Path(args.charts_dir) if args.charts_dir else None,
            seed=args.seed)
    except Exception as exc:  # noqa: BLE001 - surface any sweep failure as JSON
        return 1, {"ok": False, "error": str(exc)}
    out: dict[str, Any] = {"ok": True, "live": live,
                           "display_mode": "live" if live else "simulated",
                           "label": "[simulated-display]" if not live else "[live-display]"}
    if fallback:
        out["fallback_reason"] = fallback
    return 0, {**out, **{k: v for k, v in result.items() if k != "markdown"}}


if __name__ == "__main__":
    raise SystemExit(main())
