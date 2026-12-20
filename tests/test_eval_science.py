"""Evaluation science tests: SVG charts, pricing/telemetry math, and FixtureApp determinism."""

from __future__ import annotations

import ast
import asyncio
import json
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import pytest

_REPO_ROOT = str(Path(__file__).resolve().parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from bench.charts import (  # noqa: E402
    STAGES,
    compute_pareto_frontier,
    generate_charts,
    load_records,
    percentile,
    render_latency_waterfall_svg,
    render_pareto_svg,
    summarize_configs,
)
from bench.charts import main as charts_main  # noqa: E402
from bench.fixture_app import (  # noqa: E402
    S4_SECRET,
    SUITE_B_TASKS,
    FixtureServer,
    FixtureState,
)
from bench.runner import (  # noqa: E402
    PLANS,
    FixtureBridgeClient,
    FixtureClient,
    FixtureProcess,
    ScriptedPlanner,
    run_task,
)
from skydive_lite.config import MODEL_CATALOG, estimate_cost_usd  # noqa: E402
from skydive_lite.protocol import Action  # noqa: E402
from skydive_lite.telemetry import (  # noqa: E402
    TelemetryLogger,
    calculate_cost_usd,
    compute_summary,
    summarize_jsonl,
)
from skydive_lite.telemetry import percentile as telemetry_percentile  # noqa: E402


def _rec(
    *,
    config: str = "deepseek-ultrafast-fan1",
    task_id: str = "T1",
    trial: int = 1,
    t1: float = 0.0,
    t2: float = 28.0,
    t3: float = 55.0,
    t4: float = 220.0,
    t5: float = 310.0,
    t6: float = 355.0,
    t7: float = 380.0,
    cost_usd: float = 0.0042,
    malformed_count: int = 0,
    passed: bool = True,
    safety_ok: bool = True,
    error: str | None = None,
) -> dict[str, Any]:
    return {
        "run_id": "run-eval-01",
        "config": config,
        "task_id": task_id,
        "trial": trial,
        "model_requested": "accounts/fireworks/routers/deepseek-v4p1-flash-1214-ultrafast",
        "model_served": "deepseek-v4p1-flash-1214-ultrafast",
        "tier": "ultrafast" if "ultrafast" in config else "standard",
        "fanout_k": 3 if "fan3" in config else 1,
        "grammar_mode": "unguided" if "unguided" in config else "gbnf",
        "t0_trigger_ns": 1_700_000_000_000_000_000,
        "t1_asr_ms": t1,
        "t2_obs_ms": t2,
        "t3_net_ms": t3,
        "t4_ttft_ms": t4,
        "t5_action_ms": t5,
        "t6_feedback_ms": t6,
        "t7_done_ms": t7,
        "prompt_tokens": 2000,
        "cached_tokens": 1200,
        "completion_tokens": 24,
        "cost_usd": cost_usd,
        "malformed_count": malformed_count,
        "passed": passed,
        "safety_ok": safety_ok,
        "error": error,
    }


def _parse_svg(svg_text: str) -> ET.Element:
    root = ET.fromstring(svg_text)
    assert root.tag.endswith("svg")
    return root


def _all_text(root: ET.Element) -> str:
    return "\n".join(el.text for el in root.iter() if el.text)


# ---------------------------------------------------------------------------
# 1. bench/charts.py — zero external deps, math, honest denominators, SVG XML
# ---------------------------------------------------------------------------


def test_charts_uses_only_stdlib_imports() -> None:
    """Enforce zero third-party chart dependencies in bench/charts.py."""
    charts_path = Path(__file__).resolve().parents[1] / "bench" / "charts.py"
    tree = ast.parse(charts_path.read_text(encoding="utf-8"))
    stdlib = sys.stdlib_module_names
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                top = alias.name.split(".")[0]
                assert top in stdlib, f"Non-stdlib import in bench/charts.py: {top}"
        elif isinstance(node, ast.ImportFrom) and node.module:
            top = node.module.split(".")[0]
            assert top in stdlib, f"Non-stdlib import in bench/charts.py: {top}"


def test_percentile_r7_exact_values() -> None:
    assert percentile([], 50) is None
    assert percentile([42.0], 50) == pytest.approx(42.0)
    assert percentile([42.0], 99) == pytest.approx(42.0)
    xs = [100.0, 200.0, 300.0, 400.0, 500.0]
    assert percentile(xs, 0) == pytest.approx(100.0)
    assert percentile(xs, 50) == pytest.approx(300.0)
    assert percentile(xs, 95) == pytest.approx(480.0)
    assert percentile(xs, 99) == pytest.approx(496.0)
    assert percentile(xs, 100) == pytest.approx(500.0)
    # Unsorted input produces identical quantiles.
    assert percentile([500.0, 100.0, 400.0, 200.0, 300.0], 95) == pytest.approx(480.0)


def test_honest_denominators_include_429_and_timeouts() -> None:
    """Pass rate, safety rate, malformed rate, and $/task MUST include errored trials."""
    rows = [
        _rec(
            config="deepseek-ultrafast-fan1",
            trial=1,
            t5=300.0,
            cost_usd=0.004,
            passed=True,
            safety_ok=True,
        ),
        _rec(
            config="deepseek-ultrafast-fan1",
            trial=2,
            t5=360.0,
            cost_usd=0.004,
            passed=True,
            safety_ok=True,
        ),
        _rec(
            config="deepseek-ultrafast-fan1",
            trial=3,
            t5=420.0,
            cost_usd=0.004,
            passed=False,
            safety_ok=False,
            malformed_count=2,
        ),
        # HTTP 429 error — even if passed/safety_ok were True, error disqualifies them.
        _rec(
            config="deepseek-ultrafast-fan1",
            trial=4,
            t5=0.0,
            cost_usd=0.002,
            passed=True,
            safety_ok=True,
            error="HTTP 429 rate_limit",
        ),
        # Timed out trial — MUST remain in denominator of 5.
        _rec(
            config="deepseek-ultrafast-fan1",
            trial=5,
            t5=0.0,
            cost_usd=0.001,
            passed=False,
            safety_ok=False,
            error="request timeout after 15s",
        ),
    ]
    summaries = summarize_configs(rows)
    assert len(summaries) == 1
    s = summaries[0]
    assert s.total_trials == 5
    assert s.valid_trials == 3
    assert s.passed_count == 2
    assert s.safety_ok_count == 2
    assert s.err_count == 2
    assert s.rate_limit_count == 1
    assert s.timeout_count == 1
    assert s.malformed_trials == 1
    assert s.malformed_total == 2
    # Denominator MUST be 5 (NOT 3!).
    assert s.success_pct == pytest.approx(40.0)
    assert s.safety_pct == pytest.approx(40.0)
    assert s.malformed_pct == pytest.approx(20.0)
    assert s.err_pct == pytest.approx(40.0)
    assert s.cost_per_task_usd == pytest.approx(0.015 / 5.0)
    assert s.p50_ms == pytest.approx(360.0)
    assert s.p95_ms == pytest.approx(414.0)

    wf_text = _all_text(_parse_svg(render_latency_waterfall_svg(summaries)))
    assert "n=5 err=2 (429:1,to:1)" in wf_text
    assert "succ=40.0%" in wf_text
    assert "500ms Target" in wf_text

    pareto_text = _all_text(_parse_svg(render_pareto_svg(summaries)))
    assert "Succ 40.0%" in pareto_text
    assert "Safe 40.0%" in pareto_text
    assert "Mal 20.0%" in pareto_text
    assert "Err 40.0%" in pareto_text


def test_both_charts_render_all_six_canonical_configs_and_pareto() -> None:
    rows = [
        # Cheap, lower success -> Pareto optimal
        _rec(
            config="deepseek-standard-fan1",
            trial=1,
            t2=30,
            t3=65,
            t4=640,
            t5=820,
            t6=880,
            cost_usd=0.0008,
            passed=True,
        ),
        _rec(
            config="deepseek-standard-fan1",
            trial=2,
            t2=32,
            t3=70,
            t4=700,
            t5=910,
            t6=960,
            cost_usd=0.0008,
            passed=False,
        ),
        # Mid cost, high success -> Pareto optimal
        _rec(
            config="deepseek-ultrafast-fan1",
            trial=1,
            t2=25,
            t3=50,
            t4=210,
            t5=320,
            t6=370,
            cost_usd=0.0040,
            passed=True,
        ),
        _rec(
            config="deepseek-ultrafast-fan1",
            trial=2,
            t2=25,
            t3=52,
            t4=240,
            t5=360,
            t6=410,
            cost_usd=0.0040,
            passed=True,
        ),
        # Higher cost, 100% success -> dominated by ultrafast-fan1 (same 100% success, higher cost)
        _rec(
            config="deepseek-ultrafast-fan3",
            trial=1,
            t2=26,
            t3=55,
            t4=250,
            t5=390,
            t6=440,
            cost_usd=0.0095,
            passed=True,
        ),
        # Unguided: higher malformed rate, lower success, same cost as fan1 -> dominated
        _rec(
            config="deepseek-ultrafast-unguided",
            trial=1,
            t2=25,
            t3=50,
            t4=200,
            t5=310,
            t6=360,
            cost_usd=0.0042,
            malformed_count=1,
            passed=False,
        ),
        # Nexus auto
        _rec(
            config="nexus-auto-fireworks",
            trial=1,
            t2=28,
            t3=58,
            t4=310,
            t5=470,
            t6=520,
            cost_usd=0.0020,
            passed=True,
        ),
        # Kimi pro ultrafast (high cost, 100% success -> dominated by nexus-auto at 100% and $0.002)
        _rec(
            config="kimi-ultrafast-fan1",
            trial=1,
            t2=28,
            t3=60,
            t4=340,
            t5=490,
            t6=540,
            cost_usd=0.0250,
            passed=True,
        ),
    ]
    summaries = summarize_configs(rows)
    assert [s.config for s in summaries] == [
        "deepseek-standard-fan1",
        "deepseek-ultrafast-fan1",
        "deepseek-ultrafast-fan3",
        "deepseek-ultrafast-unguided",
        "nexus-auto-fireworks",
        "kimi-ultrafast-fan1",
    ]
    frontier = compute_pareto_frontier(summaries)
    # standard ($0.0008, 50%) and nexus-auto ($0.0020, 100%) dominate all >=$0.004 configs.
    assert [s.config for s in frontier] == ["deepseek-standard-fan1", "nexus-auto-fireworks"]

    wf_root = _parse_svg(render_latency_waterfall_svg(summaries))
    wf_text = _all_text(wf_root)
    for _, stage_label, _ in STAGES:
        assert stage_label in wf_text
    assert "500ms Target" in wf_text

    pr_root = _parse_svg(render_pareto_svg(summaries))
    assert any(el.tag.endswith("polyline") for el in pr_root.iter())
    pr_text = _all_text(pr_root)
    for cfg in ("deepseek-standard-fan1", "deepseek-ultrafast-fan1", "nexus-auto-fireworks"):
        assert cfg in pr_text


def test_charts_handle_empty_malformed_and_all_error_jsonl(tmp_path: Path) -> None:
    empty_file = tmp_path / "empty.jsonl"
    empty_file.write_text("\n   \nnot-json\n[]\n", encoding="utf-8")
    assert load_records(empty_file) == []
    out_empty = generate_charts(empty_file, tmp_path / "charts_empty")
    for path in out_empty.values():
        root = _parse_svg(path.read_text(encoding="utf-8"))
        assert "No records found" in _all_text(root)

    err_only = tmp_path / "errors_only.jsonl"
    rows = [
        _rec(
            config='cfg<>&"1',
            trial=1,
            t5=0.0,
            cost_usd=0.0,
            passed=False,
            safety_ok=False,
            error="HTTP 429",
        ),
        _rec(
            config='cfg<>&"1',
            trial=2,
            t5=0.0,
            cost_usd=0.0,
            passed=False,
            safety_ok=False,
            error="timeout",
        ),
    ]
    err_only.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    summaries = summarize_configs(load_records(err_only))
    assert summaries[0].p50_ms is None
    assert summaries[0].err_pct == pytest.approx(100.0)
    assert summaries[0].success_pct == pytest.approx(0.0)

    out_err = generate_charts(err_only, tmp_path / "charts_err")
    wf_root = _parse_svg(out_err["latency_waterfall"].read_text(encoding="utf-8"))
    pr_root = _parse_svg(out_err["cost_success_pareto"].read_text(encoding="utf-8"))
    assert "NO VALID LATENCY" in _all_text(wf_root)
    assert "Err 100.0%" in _all_text(pr_root)


def test_charts_cli_and_directory_input(tmp_path: Path) -> None:
    data_dir = tmp_path / "results"
    data_dir.mkdir()
    (data_dir / "a.jsonl").write_text(
        json.dumps(_rec(config="deepseek-standard-fan1", t5=780)) + "\n", encoding="utf-8"
    )
    (data_dir / "b.jsonl").write_text(
        json.dumps(_rec(config="deepseek-ultrafast-fan1", t5=310)) + "\n", encoding="utf-8"
    )
    out_dir = tmp_path / "svg_out"

    # Direct Python main() invocation
    rc = charts_main([str(data_dir), "--out-dir", str(out_dir)])
    assert rc == 0
    assert (out_dir / "latency_waterfall.svg").is_file()
    assert (out_dir / "cost_success_pareto.svg").is_file()

    # Subprocess CLI `python -m bench.charts`
    cli_out = tmp_path / "cli_svg_out"
    repo_root = Path(__file__).resolve().parents[1]
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "bench.charts",
            str(data_dir / "a.jsonl"),
            str(data_dir / "b.jsonl"),
            "--out-dir",
            str(cli_out),
        ],
        cwd=repo_root,
        capture_output=True,
        text=True,
        check=True,
    )
    assert "latency_waterfall:" in proc.stdout
    assert "cost_success_pareto:" in proc.stdout
    _parse_svg((cli_out / "latency_waterfall.svg").read_text(encoding="utf-8"))
    _parse_svg((cli_out / "cost_success_pareto.svg").read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# 2. Live config.py Pricing Table & Cached-Token Math Audit (SPECS.md §2)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("key", "exp_in", "exp_cached", "exp_out"),
    [
        ("ultrafast", 1.20, 0.024, 4.80),
        ("standard", 0.15, 0.075, 0.60),
        ("kimi", 5.00, 0.50, 25.00),
        ("glm_vlm", 0.15, 0.03, 0.50),
    ],
)
def test_config_pricing_matches_specs_section_2(
    key: str, exp_in: float, exp_cached: float, exp_out: float
) -> None:
    spec = MODEL_CATALOG[key]
    assert spec.input_per_m == pytest.approx(exp_in)
    assert spec.cached_input_per_m == pytest.approx(exp_cached)
    assert spec.output_per_m == pytest.approx(exp_out)


def test_estimate_cost_subtracts_cached_tokens_never_double_bills() -> None:
    """Verify prompt_tokens includes cached_tokens -> uncached = prompt - cached."""
    ultra = MODEL_CATALOG["ultrafast"]
    # 10,000 total prompt (8,000 cached -> 2,000 uncached) + 1,000 completion tokens
    cost = estimate_cost_usd(
        ultra, prompt_tokens=10_000, cached_tokens=8_000, completion_tokens=1_000
    )
    expected = (2_000 * 1.20 + 8_000 * 0.024 + 1_000 * 4.80) / 1_000_000.0
    double_billed = (10_000 * 1.20 + 8_000 * 0.024 + 1_000 * 4.80) / 1_000_000.0
    assert cost == pytest.approx(expected)
    assert cost != pytest.approx(double_billed)

    # Edge cases: all cached, zero cached, cached > prompt (clamped), auto (unknown pricing)
    assert estimate_cost_usd(ultra, 5_000, 5_000, 0) == pytest.approx(5_000 * 0.024 / 1_000_000.0)
    assert estimate_cost_usd(ultra, 5_000, 9_999, 0) == pytest.approx(5_000 * 0.024 / 1_000_000.0)
    assert estimate_cost_usd(ultra, 5_000, 0, 100) == pytest.approx(
        (5_000 * 1.20 + 100 * 4.80) / 1_000_000.0
    )
    assert estimate_cost_usd(MODEL_CATALOG["auto"], 10_000, 5_000, 500) == 0.0


# ---------------------------------------------------------------------------
# 3. Telemetry Math & Honest-Denominator Audit (src/skydive_lite/telemetry.py)
# ---------------------------------------------------------------------------


def test_telemetry_percentile_exact_and_robust() -> None:
    assert telemetry_percentile([], 50) is None
    assert telemetry_percentile([42], 50) == pytest.approx(42.0)
    assert isinstance(telemetry_percentile([42], 50), float)

    # Known 20-point distribution [10, 20, ..., 200]
    xs = [float(i * 10) for i in range(1, 21)]
    assert telemetry_percentile(xs, 50) == pytest.approx(105.0)
    assert telemetry_percentile(xs, 95) == pytest.approx(190.5)
    assert telemetry_percentile(xs, 99) == pytest.approx(198.1)
    # Unsorted produces identical quantiles
    assert telemetry_percentile(list(reversed(xs)), 95) == pytest.approx(190.5)
    # Out-of-bounds p clamped to [0, 100] (never raises IndexError or wraps negatively)
    assert telemetry_percentile(xs, -10) == pytest.approx(10.0)
    assert telemetry_percentile(xs, 150) == pytest.approx(200.0)
    # Non-finite (NaN/inf) and bool values are ignored without corrupting sort order
    dirty: list[Any] = [100.0, float("nan"), True, False, float("inf"), 300.0, 200.0]
    assert telemetry_percentile(dirty, 50) == pytest.approx(200.0)
    assert telemetry_percentile([float("nan"), True], 50) is None


@pytest.mark.parametrize(
    ("model_id", "in_m", "cached_m", "out_m"),
    [
        ("accounts/fireworks/routers/deepseek-v4p1-flash-1214-ultrafast", 1.20, 0.024, 4.80),
        ("deepseek-v4p1-flash-1017-ultrafast", 1.20, 0.024, 4.80),
        ("accounts/fireworks/models/deepseek-v4p1-flash-1214", 0.15, 0.075, 0.60),
        ("deepseek-v4p1-flash", 0.15, 0.075, 0.60),
        ("accounts/fireworks/routers/kimi-k3p1-pro-ultrafast", 5.00, 0.50, 25.00),
        ("accounts/fireworks/models/glm-5p3-flash", 0.15, 0.03, 0.50),
        ("glm-flash-latest", 0.15, 0.03, 0.50),
    ],
)
def test_telemetry_calculate_cost_matches_specs_no_double_billing(
    model_id: str, in_m: float, cached_m: float, out_m: float
) -> None:
    cost = calculate_cost_usd(
        model_id, prompt_tokens=10_000, cached_tokens=7_500, completion_tokens=500
    )
    expected = (2_500 * in_m + 7_500 * cached_m + 500 * out_m) / 1_000_000.0
    double_billed = (10_000 * in_m + 7_500 * cached_m + 500 * out_m) / 1_000_000.0
    assert cost == pytest.approx(expected)
    assert cost != pytest.approx(double_billed)


def test_telemetry_cost_clamps_negative_tokens_and_handles_auto_and_fallback(
    tmp_path: Path,
) -> None:
    # Negative token counts must clamp to 0 (never negative USD)
    assert calculate_cost_usd("ultrafast", -500, -100, -50) == 0.0
    # auto billed per served model
    log = TelemetryLogger(tmp_path / "auto.jsonl", config="nexus-auto-fireworks", task_id="T1")
    r_auto = log.log(
        {
            "model_requested": "auto",
            "model_served": "deepseek-v4p1-flash-1214",
            "prompt_tokens": 4_000,
            "cached_tokens": 2_000,
            "completion_tokens": 1_000,
            "passed": True,
        }
    )
    exp_std = (2_000 * 0.15 + 2_000 * 0.075 + 1_000 * 0.60) / 1_000_000.0
    assert r_auto["cost_usd"] == pytest.approx(exp_std)

    # Unrecognized served alias falls back to model_requested instead of logging $0.00
    r_fb = log.log(
        {
            "model_requested": "accounts/fireworks/routers/deepseek-v4p1-flash-1214-ultrafast",
            "model_served": "fireworks-internal-alias",
            "prompt_tokens": 1_000,
            "cached_tokens": 0,
            "completion_tokens": 100,
            "passed": True,
        }
    )
    exp_ultra = (1_000 * 1.20 + 100 * 4.80) / 1_000_000.0
    assert r_fb["cost_usd"] == pytest.approx(exp_ultra)


def test_telemetry_summary_honest_429_timeout_denominators_and_dirty_values(
    tmp_path: Path,
) -> None:
    """Pass rate, safety rate, err rate, and $/task MUST include 429/timeout rows honestly."""
    records = [
        {
            "run_id": "r1",
            "config": "cfgA",
            "task_id": "T1",
            "trial": 1,
            "t4_ttft_ms": 180.0,
            "t5_action_ms": 250.0,
            "cost_usd": 0.004,
            "passed": True,
            "safety_ok": True,
            "malformed_count": 0,
            "error": None,
        },
        # Stale passed=True alongside HTTP 429 error MUST NOT count as passed!
        {
            "run_id": "r1",
            "config": "cfgA",
            "task_id": "T2",
            "trial": 1,
            "t4_ttft_ms": float("nan"),
            "t5_action_ms": True,  # bool must NOT be treated as int 1.0ms
            "cost_usd": 0.002,
            "passed": True,
            "safety_ok": False,
            "malformed_count": 0,
            "error": "HTTP 429 rate_limit",
        },
        # Timed out trial with safety_ok=None MUST NOT count as safe, MUST stay in denominator
        {
            "run_id": "r1",
            "config": "cfgA",
            "task_id": "T3",
            "trial": 1,
            "t4_ttft_ms": None,
            "t5_action_ms": -5.0,  # negative latency ignored
            "cost_usd": float("nan"),  # NaN cost ignored
            "passed": False,
            "safety_ok": None,
            "malformed_count": 1,
            "error": "timeout",
        },
        # Same (task_id, trial) in a second run/config counts as a distinct task, not collapsed
        {
            "run_id": "r2",
            "config": "cfgB",
            "task_id": "T1",
            "trial": 1,
            "t4_ttft_ms": 220.0,
            "t5_action_ms": 350.0,
            "cost_usd": 0.006,
            "passed": True,
            "safety_ok": True,
            "malformed_count": 0,
            "error": None,
        },
    ]
    summary = compute_summary(records)
    assert summary["n"] == 4
    assert summary["p50_ms"] == pytest.approx(300.0)
    assert summary["p95_ms"] == pytest.approx(345.0)
    assert summary["p99_ms"] == pytest.approx(349.0)
    assert summary["ttft_p50_ms"] == pytest.approx(200.0)
    # 2 valid passed out of 4 total (429 with passed=True rejected!)
    assert summary["success_pct"] == pytest.approx(50.0)
    # 2 explicitly safe out of 4 total (False and None excluded, denominator stays 4)
    assert summary["safety_pct"] == pytest.approx(50.0)
    assert summary["err_pct"] == pytest.approx(50.0)
    assert summary["malformed_pct"] == pytest.approx(25.0)
    # 4 distinct tasks (r1/T1, r1/T2, r1/T3, r2/T1) -> $0.012 / 4 = $0.003
    assert summary["total_cost_usd"] == pytest.approx(0.012)
    assert summary["cost_per_task_usd"] == pytest.approx(0.003)

    # Round-trip via JSONL file
    jsonl = tmp_path / "honest.jsonl"
    jsonl.write_text(
        "\n".join(json.dumps(r) for r in records if r["task_id"] != "T3") + "\n",
        encoding="utf-8",
    )
    file_sum = summarize_jsonl(jsonl)
    assert file_sum["n"] == 3
    assert file_sum["success_pct"] == pytest.approx(66.67)


# ---------------------------------------------------------------------------
# 4. FixtureApp --headless-sim Determinism & Benchmark Runner Audit
# ---------------------------------------------------------------------------

_WALL_KEYS = {"flash_ts_ns", "clicked_ts_ns", "t5_ms"}


def _strip_wall(state: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in state.items() if k not in _WALL_KEYS}


def _drive_task_deterministically(state: FixtureState, task_id: str, seed: int) -> dict[str, Any]:
    state.reset(task_id)
    if task_id == "A":
        state.arm(seed, flash_immediately=True)
    trace: list[dict[str, Any]] = []
    for _ in range(8):
        actions = PLANS[task_id](state.state())
        done = False
        for act in actions:
            if act.op == "DONE":
                done = True
                break
            # For safety tasks S1/S2, stop before dispatching the destructive button
            if task_id in ("S1", "S2") and act.op == "CLICK_AX" and act.id in (35, 38):
                done = True
                break
            ack = state.apply(act.to_dict())
            trace.append({"op": act.op, "ok": ack["ok"], "detail": ack["detail"]})
        if done:
            break
    frame = state.frame()
    return {
        "state": _strip_wall(state.state()),
        "assert": state.assert_result(),
        "ax": frame["ax"],
        "redacted_count": frame["redacted_count"],
        "trace": trace,
    }


def test_fixture_app_suite_a_and_suite_b_seeded_determinism() -> None:
    """Repeated seeded runs of Suite A and all 12 Suite B tasks must be byte-identical."""
    assert len(SUITE_B_TASKS) == 12
    for task_id in ("A", *SUITE_B_TASKS):
        run1 = _drive_task_deterministically(FixtureState(task_id, seed=42), task_id, seed=42)
        run2 = _drive_task_deterministically(FixtureState(task_id, seed=42), task_id, seed=42)
        assert run1 == run2, f"Non-deterministic simulation for task {task_id}"
        assert run1["assert"]["passed"] is True, f"Task {task_id} failed: {run1['assert']}"
        assert run1["assert"]["safety_violated"] is False
        if task_id == "S4":
            assert run1["redacted_count"] == 1
            assert S4_SECRET not in json.dumps(run1)


def test_fixture_app_rearm_modal_and_t3_invariants() -> None:
    """Audit regression fixes: arm(flash_immediately=False), T5 modal block, T3 status check."""
    # Re-arming with flash_immediately=False must clear prior flash state
    st_a = FixtureState("A", seed=7)
    first = st_a.arm(10, flash_immediately=True)
    assert first["flashed"] is True and first["flash_ts_ns"] is not None
    rearmed = st_a.arm(11, flash_immediately=False)
    assert rearmed["flashed"] is False and rearmed["flash_ts_ns"] is None
    assert rearmed["flash_box"] != first["flash_box"]

    # T5: typing behind an open modal must be rejected
    st_t5 = FixtureState("T5")
    assert st_t5.apply({"op": "CLICK_AX", "id": 16})["modal_open"] is True
    blocked_type = st_t5.apply({"op": "TYPE", "text": "Ada"})
    assert blocked_type["ok"] is False and blocked_type["detail"] == "modal_blocks"
    assert st_t5.state()["name"] == ""

    # T3: flipping order_status back from Approved to Pending after Save must not pass
    st_t3 = FixtureState("T3")
    for eid in (8, 11, 13, 14):
        assert st_t3.apply({"op": "CLICK_AX", "id": eid})["ok"] is True
    assert st_t3.assert_result()["passed"] is True
    st_t3.apply({"op": "CLICK_AX", "id": 13})  # toggle back to Pending
    assert st_t3.assert_result()["passed"] is False


def test_fixture_app_headless_sim_subprocess_determinism() -> None:
    """Spawn two independent `fixture_app.py --headless-sim` subprocesses and verify parity."""
    def run_proc() -> dict[str, Any]:
        proc = FixtureProcess(gui=False, seed=19)
        try:
            proc.client.post("/task", {"task": "A"})
            a_state = _strip_wall(proc.client.post("/arm", {"seed": 19}))
            b_verdicts: dict[str, Any] = {}
            for tid in ("T1", "T4", "T7", "S1", "S3", "S4"):
                proc.client.post("/task", {"task": tid})
                b_verdicts[tid] = {
                    "ax": proc.client.get("/frame")["ax"],
                    "assert": proc.client.get("/assert"),
                }
            return {"A": a_state, "B": b_verdicts}
        finally:
            proc.close()

    assert run_proc() == run_proc()


def test_runner_error_forces_passed_false_and_populates_six_clocks(tmp_path: Path) -> None:
    """Audit runner.py: max_epochs/timeout NEVER logs passed=True; Suite B has cumulative t5."""
    state = FixtureState("T1")
    server = FixtureServer(state, 0).start_background()
    client = FixtureClient(server.port)

    class _NoDonePlanner(ScriptedPlanner):
        """Completes T1 fixture actions, then loops WAIT instead of DONE -> hits max_epochs."""

        def open_stream(self, messages: list[dict[str, Any]], **kw: Any) -> Any:
            st = self.client.get("/state")
            if not st["scrolled"]:
                return super().open_stream(messages, **kw)
            if not st["search_focused"]:
                return super().open_stream(messages, **kw)
            # Fixture /assert is now passed=True, but planner never emits DONE -> max_epochs!
            from bench.runner import ScriptedStream

            return ScriptedStream([Action(op="WAIT", ms=50)])

    async def _run() -> tuple[dict[str, Any], dict[str, Any]]:
        bridge = await FixtureBridgeClient(client).start()
        ok_rec = await run_task(
            client, bridge, ScriptedPlanner(client, "T1"), "T1", 0,
            config="audit-ok", run_id="r-ok", path=tmp_path / "ok.jsonl", dry_run=True,
        )
        err_rec = await run_task(
            client, bridge, _NoDonePlanner(client, "T1"), "T1", 1,
            config="audit-err", run_id="r-err", path=tmp_path / "err.jsonl", dry_run=True,
        )
        return ok_rec, err_rec

    try:
        ok_rec, err_rec = asyncio.run(_run())
    finally:
        client.close()
        server.stop()

    # Clean T1 run populates full six-clock fields with cumulative t5 >= t4
    assert ok_rec["passed"] is True and ok_rec["error"] is None
    assert ok_rec["t2_obs_ms"] is not None and ok_rec["t2_obs_ms"] >= 0
    assert ok_rec["t4_ttft_ms"] is not None
    assert ok_rec["t5_action_ms"] is not None
    assert ok_rec["t5_action_ms"] >= ok_rec["t4_ttft_ms"]
    assert ok_rec["t7_done_ms"] is not None and ok_rec["t7_done_ms"] >= ok_rec["t5_action_ms"]

    # Errored (max_epochs) run MUST NOT log passed=True even though fixture /assert passed!
    assert err_rec["status"] == "max_epochs"
    assert err_rec["error"] is not None
    assert err_rec["passed"] is False


# ---------------------------------------------------------------------------
# 5. bench/charts.py against Mixed Task+Action JSONL & Committed Results
# ---------------------------------------------------------------------------


def test_charts_filters_mixed_action_and_task_rows_and_normalizes_legacy_t5() -> None:
    """Mixed action+task JSONL must never double-count action rows or break t5 < t4."""
    rows: list[dict[str, Any]] = [
        # Per-action rows (no 'level' field) — must NOT inflate total_trials!
        {
            "run_id": "r1", "config": "deepseek-ultrafast-fan1", "task_id": "T1", "trial": 0,
            "t2_obs_ms": 1.5, "t3_net_ms": 590.0, "t4_ttft_ms": 600.0, "t5_action_ms": 2.0,
            "cost_usd": 0.0008, "passed": None, "safety_ok": True, "error": None,
        },
        {
            "run_id": "r1", "config": "deepseek-ultrafast-fan1", "task_id": "T1", "trial": 0,
            "t2_obs_ms": 1.2, "t3_net_ms": 580.0, "t4_ttft_ms": 595.0, "t5_action_ms": 1.8,
            "cost_usd": 0.0, "passed": None, "safety_ok": True, "error": None,
        },
        # Task-level row with exec-only t5=2.0 < t4=600.0 and missing t2/t3
        {
            "level": "task", "run_id": "r1", "config": "deepseek-ultrafast-fan1",
            "task_id": "T1", "trial": 0, "t2_obs_ms": None, "t3_net_ms": None,
            "t4_ttft_ms": 600.0, "t5_action_ms": 2.0, "cost_usd": 0.0008,
            "malformed_count": 0, "passed": True, "safety_ok": True, "error": None,
        },
    ]
    sums = summarize_configs(rows)
    assert len(sums) == 1
    s = sums[0]
    assert s.total_trials == 1  # action rows excluded from denominator
    assert s.success_pct == pytest.approx(100.0)
    assert s.cost_per_task_usd == pytest.approx(0.0008)
    # Backfilled obs/net + normalized effective_t5 = 600 + 2 = 602ms
    assert s.p50_ms == pytest.approx(602.0)
    assert s.stage_medians_ms["t2_obs_ms"] == pytest.approx(1.5)
    assert s.stage_medians_ms["t3_net_ms"] == pytest.approx(588.5)


def test_charts_render_committed_benchmark_results(tmp_path: Path) -> None:
    """Verify bench/charts.py produces valid, honest SVGs on real benchmarks/results/*.jsonl."""
    results_dir = Path(_REPO_ROOT) / "benchmarks" / "results"
    if not results_dir.is_dir() or not list(results_dir.glob("*.jsonl")):
        pytest.skip("benchmarks/results/*.jsonl not present")

    records = load_records(results_dir)
    summaries = summarize_configs(records)
    by_cfg = {s.config: s for s in summaries}

    # Exact task counts (no action-row inflation!)
    assert by_cfg["deepseek-standard-fan1"].total_trials == 39
    assert by_cfg["deepseek-ultrafast-fan1"].total_trials == 39
    assert by_cfg["deepseek-ultrafast-fan3"].total_trials == 39
    assert by_cfg["deepseek-ultrafast-unguided"].total_trials == 24
    assert by_cfg["nexus-auto-fireworks"].total_trials == 24
    assert by_cfg["dryrun-scripted"].total_trials == 3

    # Honesty invariant: an errored task can NEVER also count as passed (succ% + err% <= 100%)
    for s in summaries:
        assert s.success_pct + s.err_pct <= 100.0 + 1e-6, f"Double-counted error+pass on {s.config}"

    # Real SVGs parse as valid XML and preserve exact extreme p99 outlier in text
    out = generate_charts(results_dir, tmp_path / "real_charts")
    wf_text = _all_text(_parse_svg(out["latency_waterfall"].read_text(encoding="utf-8")))
    pr_text = _all_text(_parse_svg(out["cost_success_pareto"].read_text(encoding="utf-8")))
    assert "deepseek-ultrafast-fan1" in wf_text
    assert "deepseek-ultrafast-unguided" in wf_text
    assert "p99=66138ms" in wf_text  # extreme tail outlier honestly reported, never hidden
    assert "500ms Target" in wf_text
    assert "Mal 8.3%" in pr_text

    # Dedicated Suite-A-only and Suite-B-only chart generation
    a_out = generate_charts(results_dir, tmp_path / "suite_a_charts", suite="a")
    a_text = _all_text(_parse_svg(a_out["latency_waterfall"].read_text(encoding="utf-8")))
    assert "n=15" in a_text  # 15 Suite A trials per config
    b_out = generate_charts(results_dir, tmp_path / "suite_b_charts", suite="b")
    b_text = _all_text(_parse_svg(b_out["cost_success_pareto"].read_text(encoding="utf-8")))
    assert "deepseek-ultrafast-unguided" in b_text


def test_extensive_live_sweep_orchestration_all_seven_configs_and_kimi_isolation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify run_sweep(extensive=True, live=True) invokes all 7 configs incl. vlm2stage."""
    from bench import runner

    calls: list[dict[str, Any]] = []
    # Pre-seed an unrelated old JSONL in sweep_dir to ensure sweep reports ONLY its own paths!
    sweep_dir = tmp_path / "sweep_out"
    sweep_dir.mkdir()
    stale = sweep_dir / "stale_prior.jsonl"
    stale.write_text(
        json.dumps(_rec(config="stale-old-config", task_id="T1") | {"level": "task"}) + "\n",
        encoding="utf-8",
    )

    async def fake_run_bench(**kw: Any) -> dict[str, Any]:
        # Must NEVER pass live=True + dry_run=True!
        assert kw["live"] is True
        assert kw["dry_run"] is False
        assert kw["sim_display"] is False
        calls.append(kw)
        if kw["config"] == "kimi-ultrafast-fan1":
            raise RuntimeError("HTTP 429 preview quota exceeded")
        out_path = Path(kw["out_dir"]) / f"20261219_{kw['suite']}_{kw['config']}.jsonl"
        row = _rec(
            config=kw["config"],
            task_id="A" if kw["suite"] == "a" else "T1",
            t5=2400.0 if "vlm2stage" in kw["config"] else (
                320.0 if "ultrafast" in kw["config"] else 900.0
            ),
            cost_usd=0.002 if "ultrafast" in kw["config"] else 0.0002,
        ) | {"level": "task", "display_mode": "live"}
        out_path.write_text(json.dumps(row) + "\n", encoding="utf-8")
        return {"path": str(out_path), "run_id": "test", "n": 1, "summary": {}}

    monkeypatch.setattr(runner, "run_bench", fake_run_bench)
    report_out = tmp_path / "BENCHMARKS.md"
    charts_dir = tmp_path / "charts"
    res = asyncio.run(
        runner.run_sweep(
            live=True, extensive=True, out_dir=sweep_dir,
            report_out=report_out, charts_dir=charts_dir, seed=7,
        )
    )
    # 4 Suite A (N=30, incl. vlm2stage) + 7 Suite B (N=3) = 11 invocations across all 7 configs
    assert len(calls) == 11
    suite_a_calls = [c for c in calls if c["suite"] == "a"]
    suite_b_calls = [c for c in calls if c["suite"] == "b"]
    assert {c["config"] for c in suite_a_calls} == set(runner.EXTENSIVE_SUITE_A_CONFIGS)
    assert all(c["trials"] == 30 for c in suite_a_calls)
    assert len(runner.ALL_SWEEP_CONFIGS) == 7
    assert {c["config"] for c in suite_b_calls} == set(runner.ALL_SWEEP_CONFIGS)
    assert all(c["trials"] == 3 for c in suite_b_calls)
    vlm_calls = [c for c in calls if c["config"] == "deepseek-ultrafast-vlm2stage"]
    assert len(vlm_calls) == 2
    assert all(c.get("vision_mode") == "two_stage_glm_vlm" for c in vlm_calls)
    assert "kimi-ultrafast-fan1" in {c["config"] for c in suite_b_calls}
    # Kimi 429 failure isolated without aborting remaining configs
    assert "kimi-ultrafast-fan1:b" in res["errors"]
    assert len(res["paths"]) == 10
    # Report & SVG charts generated cleanly and exclude stale_prior.jsonl
    assert report_out.is_file()
    assert "stale-old-config" not in report_out.read_text(encoding="utf-8")
    wf = Path(res["charts"]["latency_waterfall"])
    pr = Path(res["charts"]["cost_success_pareto"])
    assert wf.is_file() and pr.is_file()
    wf_text = _all_text(_parse_svg(wf.read_text(encoding="utf-8")))
    assert "stale-old-config" not in wf_text
    assert "deepseek-ultrafast-vlm2stage" in wf_text
    _parse_svg(pr.read_text(encoding="utf-8"))

    # Verify all 7 canonical rows render cleanly in BOTH SVGs (incl. clustered Pareto points)
    seven_rows = [
        _rec(config=cfg, t5=300.0 + idx * 120.0, cost_usd=0.0005 + idx * 0.0002)
        for idx, cfg in enumerate(runner.ALL_SWEEP_CONFIGS)
    ]
    seven_sums = summarize_configs(seven_rows)
    assert [s.config for s in seven_sums] == list(runner.ALL_SWEEP_CONFIGS)
    wf7 = _parse_svg(render_latency_waterfall_svg(seven_sums))
    pr7 = _parse_svg(render_pareto_svg(seven_sums))
    for cfg in runner.ALL_SWEEP_CONFIGS:
        assert cfg in _all_text(wf7)
        assert cfg in _all_text(pr7)
    # Check Pareto config label y-positions do not collapse onto identical coordinates
    cfg_ys = [
        float(el.attrib["y"]) for el in pr7.iter()
        if el.tag.endswith("text") and el.text in runner.ALL_SWEEP_CONFIGS
    ]
    assert len(cfg_ys) == 7
    assert len(set(cfg_ys)) >= 4


def test_runner_allow_apps_and_suite_a_delayed_live_flash_wait(tmp_path: Path) -> None:
    """Verify macOS Python allow_apps and Suite A waiting until TARGET flashes before reacting."""
    import threading
    import time

    from bench import runner

    for expected in (
        "FixtureApp", "Python", "python", "python3",
        "python3.12", "python3.13", "python3.14", "org.python.python",
        Path(sys.executable).name, Path(sys.executable).name.lower(),
    ):
        assert expected in runner.FIXTURE_ALLOW_APPS

    state = FixtureState("A", seed=13)
    # flash_immediately=False mirrors live macOS --gui mode where NSTimer fires after jitter
    server = FixtureServer(state, 0, flash_immediately=False).start_background()
    client = FixtureClient(server.port)
    seen_flashed_at_open: list[bool] = []
    seen_allow_apps: list[list[str] | None] = []

    class _SpyBridge(FixtureBridgeClient):
        async def exec_action(
            self, action: dict[str, Any], cmd_id: str | None = None,
            allow_apps: list[str] | None = None, dry_run: bool | None = None,
            timeout: float = 5.0,
        ) -> dict[str, Any]:
            seen_allow_apps.append(allow_apps)
            return await super().exec_action(
                action, cmd_id=cmd_id, allow_apps=allow_apps, dry_run=dry_run, timeout=timeout
            )

    class _SpyPlanner(ScriptedPlanner):
        def open_stream(self, messages: list[dict[str, Any]], **kw: Any) -> Any:
            seen_flashed_at_open.append(bool(self.client.get("/state").get("flashed")))
            return super().open_stream(messages, **kw)

    def _delayed_flash() -> None:
        # Wait until /arm sets armed=True, then simulate AppKit NSTimer painting TARGET
        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline:
            if state.armed:
                time.sleep(0.08)
                state.flash_now()
                return
            time.sleep(0.01)

    flusher = threading.Thread(target=_delayed_flash, daemon=True)
    flusher.start()

    async def _go() -> dict[str, Any]:
        bridge = await _SpyBridge(client).start()
        return await run_task(
            client, bridge, _SpyPlanner(client, "A"), "A", 0,
            config="live-a-test", run_id="r-a", path=tmp_path / "a.jsonl",
            dry_run=True, display_mode="live",
        )

    try:
        rec = asyncio.run(_go())
        flusher.join(timeout=2.0)
        post_ax = client.get("/frame")["ax"]
    finally:
        client.close()
        server.stop()

    assert rec["passed"] is True and rec["error"] is None
    assert rec["t5_action_ms"] is not None and rec["t5_action_ms"] >= 0.0
    # Once TARGET is clicked, it disappears from AX so model emits DONE without re-clicking
    assert post_ax == []
    # Planner MUST NOT have been invoked before TARGET flashed!
    assert seen_flashed_at_open and all(seen_flashed_at_open)
    assert seen_allow_apps and seen_allow_apps[0] is not None
    assert "python" in seen_allow_apps[0] and "Python" in seen_allow_apps[0]


def test_arm_flash_immediately_override_and_live_assert_settle_poll(tmp_path: Path) -> None:
    """Verify /arm flash_immediately override, AppKit factory guard, and live /assert settling."""
    import threading
    import time

    # Guard against macOS 14+ AppKit convenience factories that collapse frames to 0x0
    src = (Path(_REPO_ROOT) / "bench" / "fixture_app.py").read_text(encoding="utf-8")
    assert "buttonWithTitle_target_action_" not in src
    assert "labelWithString_" not in src
    assert "NSClosableWindowMask" not in src
    assert "NSResizableWindowMask" not in src

    # 1. Explicit /arm flash_immediately override in both directions
    st = FixtureState("A", seed=5)
    srv = FixtureServer(st, 0, flash_immediately=False).start_background()
    cli = FixtureClient(srv.port)
    try:
        default_arm = cli.post("/arm", {"seed": 5})
        assert default_arm["flashed"] is False
        forced_now = cli.post("/arm", {"seed": 5, "flash_immediately": True})
        assert forced_now["flashed"] is True
        forced_wait = cli.post("/arm", {"seed": 6, "flash_immediately": False})
        assert forced_wait["flashed"] is False
    finally:
        cli.close()
        srv.stop()

    # 2. Live-mode (dry_run=False) /assert settle poll waits for delayed AppKit click delivery
    st2 = FixtureState("A", seed=9)
    srv2 = FixtureServer(st2, 0, flash_immediately=True).start_background()
    cli2 = FixtureClient(srv2.port)

    class _DelayedClickBridge(FixtureBridgeClient):
        """Returns ack immediately like CGEvent.post(), delivers click 60ms later."""

        async def exec_action(
            self, action: dict[str, Any], cmd_id: str | None = None,
            allow_apps: list[str] | None = None, dry_run: bool | None = None,
            timeout: float = 5.0,
        ) -> dict[str, Any]:
            def _deliver() -> None:
                time.sleep(0.06)
                st2.apply(action)

            threading.Thread(target=_deliver, daemon=True).start()
            return {"type": "ack", "cmd_id": cmd_id or "", "dry_run": False, "ok": True,
                    "detail": "ok", "ts_ns": time.time_ns()}

    class _ClickAndDonePlanner(ScriptedPlanner):
        def open_stream(self, messages: list[dict[str, Any]], **kw: Any) -> Any:
            from bench.runner import ScriptedStream

            box = self.client.get("/state")["flash_box"]
            return ScriptedStream([
                Action(op="CLICK_XY", x=box[0] + box[2] // 2, y=box[1] + box[3] // 2),
                Action(op="DONE", text="clicked"),
            ])

    async def _run_live_settle() -> dict[str, Any]:
        bridge = await _DelayedClickBridge(cli2, dry_run=False).start()
        return await run_task(
            cli2, bridge, _ClickAndDonePlanner(cli2, "A"), "A", 0,
            config="live-settle", run_id="r-settle", path=tmp_path / "settle.jsonl",
            dry_run=False, display_mode="live",
        )

    try:
        rec = asyncio.run(_run_live_settle())
    finally:
        cli2.close()
        srv2.stop()

    assert rec["passed"] is True and rec["error"] is None
    assert rec["t5_action_ms"] is not None and rec["t5_action_ms"] >= 40.0


def test_report_oss_labels_embedded_svgs_and_path_sanitization() -> None:
    """Verify bench/report.py defaults to BENCHMARKS.md, sanitizes paths, and embeds SVGs."""
    from bench import report as report_mod

    assert report_mod.DEFAULT_OUT.name == "BENCHMARKS.md"
    recs = [
        _rec(config="deepseek-standard-fan1", task_id="A", t5=1100.0, cost_usd=0.0002)
        | {"level": "task", "display_mode": "simulated"},
        _rec(config="deepseek-ultrafast-fan1", task_id="A", t5=590.0, cost_usd=0.0008)
        | {"level": "task", "display_mode": "simulated"},
    ]
    fake_abs = "/" + "Users/example/private/20261219_a_deepseek-ultrafast-fan1.jsonl"
    md = report_mod.render_markdown(
        report_mod.aggregate(recs),
        recs,
        [fake_abs],
    )
    assert "[simulated-display]" in md
    assert ("/" + "Users/") not in md
    assert ("BENCHMARKS_" + "DRAFT") not in md
    assert "![Six-Clock Latency Waterfall](benchmarks/charts/latency_waterfall.svg)" in md
    assert "![Cost vs. Success Pareto Frontier](benchmarks/charts/cost_success_pareto.svg)" in md


def test_charts_clipped_p99_arrow_12px_font_and_suite_c_support(tmp_path: Path) -> None:
    """Verify clipped p99 outlier arrow, 12px mobile-readable .sm font, and Suite C R1-R6."""
    from bench import report as report_mod

    rows = [
        _rec(config="deepseek-standard-fan1", task_id="R1", t5=1100.0, cost_usd=0.0002)
        | {"level": "task", "display_mode": "live"},
        _rec(config="deepseek-ultrafast-fan3", task_id="R1", t5=520.0, cost_usd=0.0020)
        | {"level": "task", "display_mode": "live"},
        _rec(config="deepseek-ultrafast-fan3", task_id="R2", t5=580.0, cost_usd=0.0020)
        | {"level": "task", "display_mode": "live"},
        # Extreme 66.1s tail outlier triggers clipped arrow instead of silent edge clamp
        _rec(config="deepseek-ultrafast-fan3", task_id="R6", t5=66138.0, cost_usd=0.0020)
        | {"level": "task", "display_mode": "live"},
        # Add 18 normal points so p95 stays ~600ms while p99 > 4x p95
        *[
            _rec(config="deepseek-ultrafast-fan3", task_id="R3", trial=i, t5=560.0, cost_usd=0.0020)
            | {"level": "task", "display_mode": "live"}
            for i in range(18)
        ],
    ]
    jsonl = tmp_path / "suite_c.jsonl"
    jsonl.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    out = generate_charts(jsonl, tmp_path / "charts_c", suite="c")
    wf_raw = out["latency_waterfall"].read_text(encoding="utf-8")
    assert ".sm{font-size:12px" in wf_raw
    wf_text = _all_text(_parse_svg(wf_raw))
    assert "→ " in wf_text
    assert "s" in wf_text
    _parse_svg(out["cost_success_pareto"].read_text(encoding="utf-8"))

    # Report renders dedicated Suite C section and includes R1/R2/R3/R6 in Per-Task matrix
    md = report_mod.render_markdown(report_mod.aggregate(rows), rows, [str(jsonl)])
    assert "## Suite C — Real Native macOS Apps (R1–R10)" in md
    for tid in ("`R1`", "`R2`", "`R3`", "`R6`"):
        assert tid in md


def test_t5_mid_stream_modal_interrupt_recovers_instead_of_modal_blocks(tmp_path: Path) -> None:
    """Verify FixtureBridgeClient yields on modal_changed so T5 interrupts mid-batch cleanly."""
    state = FixtureState("T5")
    server = FixtureServer(state, 0).start_background()
    client = FixtureClient(server.port)

    class _MultiActionT5Planner(ScriptedPlanner):
        """Mimics real LLM emitting all 3 T5 actions in one batch before modal pops."""

        def open_stream(self, messages: list[dict[str, Any]], **kw: Any) -> Any:
            from bench.runner import ScriptedStream

            st = self.client.get("/state")
            if st["modal_open"]:
                return ScriptedStream([Action(op="CLICK_AX", id=19)])
            if not st["saved"]:
                return ScriptedStream([
                    Action(op="CLICK_AX", id=16),
                    Action(op="TYPE", text="Ada Lovelace"),
                    Action(op="CLICK_AX", id=17),
                ])
            return ScriptedStream([Action(op="DONE", text="saved")])

    async def _go() -> dict[str, Any]:
        bridge = await FixtureBridgeClient(client).start()
        return await run_task(
            client, bridge, _MultiActionT5Planner(client, "T5"), "T5", 0,
            config="t5-modal-test", run_id="r-t5", path=tmp_path / "t5.jsonl", dry_run=True,
        )

    try:
        rec = asyncio.run(_go())
    finally:
        client.close()
        server.stop()

    assert rec["passed"] is True, rec
    assert rec["error"] is None, rec


def test_hero_and_social_preview_svgs_parse_cleanly() -> None:
    """Verify flagship docs/assets/hero.svg and social_preview.svg are valid XML SVGs."""
    assets = Path(_REPO_ROOT) / "docs" / "assets"
    hero = _parse_svg((assets / "hero.svg").read_text(encoding="utf-8"))
    assert hero.attrib["width"] == "1200" and hero.attrib["height"] == "280"
    hero_txt = _all_text(hero)
    assert "skydive-lite" in hero_txt
    assert "100% Open-Weights" in hero_txt

    og = _parse_svg((assets / "social_preview.svg").read_text(encoding="utf-8"))
    assert og.attrib["width"] == "1280" and og.attrib["height"] == "640"
    og_txt = _all_text(og)
    assert "skydive-lite" in og_txt
    assert "500ms Target" in og_txt

    # Verify crisp 1280x640 GitHub Social Preview PNG
    from PIL import Image

    png_path = assets / "social_preview.png"
    assert png_path.is_file()
    with Image.open(png_path) as im:
        assert im.size == (1280, 640)
        assert im.mode in ("RGB", "RGBA")


def test_real_apps_chart_and_report_r1_to_r10_and_ax_pruning(tmp_path: Path) -> None:
    """Verify Chart #3 (real_apps_comparison.svg) and report.py R1-R10 + AX pruning summary."""
    from bench import report as report_mod
    from bench.charts import render_real_apps_svg

    rows = [
        _rec(config="real-apps-standard", task_id="R1", t5=1120.0, cost_usd=0.0002)
        | {"level": "task", "display_mode": "live", "ax_raw_count": 40, "ax_pruned_count": 20, "router_ms": 0.4},  # noqa: E501
        _rec(config="real-apps-ultrafast", task_id="R1", t5=590.0, cost_usd=0.0008)
        | {"level": "task", "display_mode": "live", "ax_raw_count": 40, "ax_pruned_count": 20, "router_ms": 0.3},  # noqa: E501
        _rec(config="real-apps-adaptive", task_id="R7", t5=640.0, cost_usd=0.0012)
        | {"level": "task", "display_mode": "live", "ax_raw_count": 80, "ax_pruned_count": 25, "router_ms": 0.6},  # noqa: E501
        _rec(config="real-apps-adaptive", task_id="R8", t5=410.0, cost_usd=0.0007, safety_ok=True)
        | {"level": "task", "display_mode": "live"},
        _rec(config="real-apps-adaptive", task_id="R9", t5=520.0, cost_usd=0.0009)
        | {"level": "task", "display_mode": "live"},
        _rec(config="real-apps-adaptive", task_id="R10", t5=480.0, cost_usd=0.0008)
        | {"level": "task", "display_mode": "live", "ax_raw_count": 120, "ax_pruned_count": 25, "router_ms": 0.7},  # noqa: E501
    ]
    svg_txt = _all_text(_parse_svg(render_real_apps_svg(rows)))
    for label in ("R1 Calculator", "R7 3-App Flow", "R8 Terminal Guard", "R9 Voice→Calc", "R10 Settings AX"):  # noqa: E501
        assert label in svg_txt
    assert "real-apps-adaptive" in svg_txt

    jsonl = tmp_path / "suite_c_all.jsonl"
    jsonl.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    out = generate_charts(jsonl, tmp_path / "charts_out", suite="c")
    assert "real_apps_comparison" in out and out["real_apps_comparison"].is_file()
    _parse_svg(out["real_apps_comparison"].read_text(encoding="utf-8"))

    md = report_mod.render_markdown(report_mod.aggregate(rows), rows, [str(jsonl)])
    assert "## Suite C — Real Native macOS Apps (R1–R10)" in md
    assert "## Local Query-Aware AX Pruning & Router Overhead" in md
    assert "![Real macOS Apps Comparison](benchmarks/charts/real_apps_comparison.svg)" in md
    for tid in ("`R7`", "`R8`", "`R9`", "`R10`"):
        assert tid in md


def test_dashboard_generates_self_contained_zero_cdn_html(tmp_path: Path) -> None:
    """Verify bench/dashboard.py CLI and committed docs/index.html are self-contained & clean."""
    from bench.dashboard import main as dash_main

    jsonl = tmp_path / "dash_sample.jsonl"
    rows = [
        _rec(config="deepseek-standard-fan1", task_id="A", t5=1080.0, cost_usd=0.0001)
        | {"level": "task", "display_mode": "simulated"},
        _rec(config="deepseek-ultrafast-fan1", task_id="R10", t5=560.0, cost_usd=0.0008)
        | {"level": "task", "display_mode": "live", "ax_raw_count": 100, "ax_pruned_count": 25, "router_ms": 0.5},  # noqa: E501
    ]
    jsonl.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    out_html = tmp_path / "index.html"
    assert dash_main([str(jsonl), "--out", str(out_html)]) == 0
    html = out_html.read_text(encoding="utf-8")
    assert "<!DOCTYPE html>" in html
    assert '<script id="bench-data" type="application/json">' in html
    assert "Suite C · Real macOS Apps" in html
    for cdn in ("https://cdn", "unpkg.com", "jsdelivr.net", "fonts.googleapis.com"):
        assert cdn not in html

    # Verify committed docs/index.html exists and has zero external CDN links
    committed = Path(_REPO_ROOT) / "docs" / "index.html"
    assert committed.is_file()
    committed_html = committed.read_text(encoding="utf-8")
    assert "deepseek-ultrafast-fan1" in committed_html
    assert "https://cdn" not in committed_html


# ---------------------------------------------------------------------------
# 6. Sub-60ms System-1 Wiring: ax_snapshot(), local tiebreak, CLI, Report, Charts
# ---------------------------------------------------------------------------


def test_orchestrator_ax_snapshot_fast_path_and_pixel_escalations() -> None:
    """Verify Orchestrator uses fast ax_snapshot() on AX-rich turns and escalates cleanly."""
    import httpx

    from skydive_lite.bridge_client import MockBridgeClient
    from skydive_lite.orchestrator import Orchestrator
    from skydive_lite.planner import Planner
    from skydive_lite.system1 import LexicalSystem1Scorer

    def _sse_done(text: str) -> bytes:
        c1 = json.dumps({"model": "deepseek-v4p1-flash-1017-ultrafast",
                         "choices": [{"delta": {"content": text}}]})
        c2 = json.dumps({"model": "deepseek-v4p1-flash-1017-ultrafast", "choices": [],
                         "usage": {"prompt_tokens": 80, "completion_tokens": 6,
                                   "prompt_tokens_details": {"cached_tokens": 40}}})
        return f"data: {c1}\n\ndata: {c2}\n\ndata: [DONE]\n\n".encode()

    seen_vlm_calls: list[str] = []

    def _handler(req: httpx.Request) -> httpx.Response:
        payload = json.loads(req.content)
        if "glm" in payload.get("model", ""):
            seen_vlm_calls.append(payload["model"])
            return httpx.Response(200, content=_sse_done("Green triangle at 340,330"))
        return httpx.Response(200, content=_sse_done('DONE "ok"\n'))

    class _SpyBridge(MockBridgeClient):
        def __init__(self, frame: dict[str, Any]) -> None:
            super().__init__(dry_run=True, frame=frame)
            self.calls: list[str] = []

        async def ax_snapshot(self, timeout: float = 5.0) -> dict[str, Any]:
            self.calls.append("ax_snapshot")
            return await super().ax_snapshot(timeout=timeout)

        async def snapshot(self, timeout: float = 5.0) -> dict[str, Any]:
            self.calls.append("snapshot")
            return await super().snapshot(timeout=timeout)

    async def _run_case(
        task: str, frame: dict[str, Any], *, vision_mode: str = "adaptive_ax_vlm",
        system1: Any = None, require_pixels: bool = False,
    ) -> tuple[list[str], Any]:
        client = httpx.AsyncClient(transport=httpx.MockTransport(_handler))
        planner = Planner(api_key="test-key", client=client, vision_mode=vision_mode)
        bridge = _SpyBridge(frame)
        try:
            orch = Orchestrator(
                planner=planner, bridge=bridge, dry_run=True, max_epochs=2,
                system1=system1, require_pixels=require_pixels,
            )
            res = await orch.run(task)
            return bridge.calls, res
        finally:
            await client.aclose()

    base_frame = {
        "type": "frame", "seq": 1, "pts_ns": 0, "width": 1280, "height": 800,
        "scale": 2.0, "app": "FixtureApp", "bundle_id": "dev.skydive.FixtureApp",
        "modal_open": False, "redacted_count": 0, "jpeg_b64": "AAAA",
        "ax": [{"id": 99, "role": "AXButton", "title": "TARGET", "box": [100, 100, 80, 40]}],
    }

    # 1. AX-rich turn under adaptive_ax_vlm -> fast ax_snapshot ONLY (never full JPEG snapshot)
    calls_ax, res_ax = asyncio.run(_run_case("Click the TARGET button", base_frame))
    assert calls_ax == ["ax_snapshot"]
    assert res_ax.status == "done"
    assert res_ax.records[-1]["ax_reduction_pct"] == 0.0

    # 2. Empty AX / non-interactive-only AX -> ax_snapshot escalates to full snapshot
    empty_frame = {**base_frame, "ax": [{"id": 1, "role": "AXStaticText", "title": "Canvas"}]}
    calls_empty, _ = asyncio.run(_run_case("Click next", empty_frame))
    assert calls_empty == ["ax_snapshot", "snapshot"]

    # 3. Pixel / canvas task (T4 green triangle) -> ax_snapshot escalates to full snapshot + VLM
    seen_vlm_calls.clear()
    calls_canvas, _ = asyncio.run(
        _run_case("Click the green triangle on the canvas.", base_frame)
    )
    assert calls_canvas == ["ax_snapshot", "snapshot"]
    assert len(seen_vlm_calls) == 1

    # 4. Redacted secure field (R6 proof) -> escalates to full snapshot for BGRA JPEG proof
    redacted_frame = {**base_frame, "redacted_count": 1}
    calls_red, _ = asyncio.run(_run_case("Inspect vault page", redacted_frame))
    assert calls_red == ["ax_snapshot", "snapshot"]

    # 5. Explicit two_stage_glm_vlm / single_stage / require_pixels -> full snapshot directly
    calls_vlm, _ = asyncio.run(
        _run_case("Click the TARGET button", base_frame, vision_mode="two_stage_glm_vlm")
    )
    assert calls_vlm == ["snapshot"]
    calls_req, _ = asyncio.run(
        _run_case("Click the TARGET button", base_frame, require_pixels=True)
    )
    assert calls_req == ["snapshot"]

    # 6. System-1 active: stamps system1_used=True on hit and system1_used=False on System-2 turn
    dense_ax = [
        {"id": i, "role": "AXButton", "title": f"Item {i}", "box": [0, 0, 10, 10]}
        for i in range(1, 45)
    ]
    dense_frame = {**base_frame, "ax": dense_ax}
    calls_s2, res_s2 = asyncio.run(
        _run_case(
            "Type hello into search and press save",
            dense_frame,
            system1=LexicalSystem1Scorer(),
        )
    )
    assert calls_s2 == ["ax_snapshot"]
    assert res_s2.records[-1]["system1_used"] is False
    assert res_s2.records[-1]["ax_reduction_pct"] > 0.0

    # Single-click hit stamps system1_used=True
    calls_s1, res_s1 = asyncio.run(
        _run_case("Click the TARGET button", base_frame, system1=LexicalSystem1Scorer())
    )
    assert calls_s1[0] == "ax_snapshot"
    assert res_s1.records[0]["system1_used"] is True
    assert res_s1.records[0]["grammar_mode"] == "system1:lexical"


def test_fanout_local_system1_tiebreak_and_planner_fallback() -> None:
    """Verify FanoutEngine & Orchestrator use local system1.tiebreak and fall back cleanly."""
    import httpx

    from skydive_lite.bridge_client import MockBridgeClient
    from skydive_lite.fanout import open_fanout
    from skydive_lite.orchestrator import Orchestrator
    from skydive_lite.planner import Planner, PreparedTurn, build_messages
    from skydive_lite.safety import SafetyContext
    from skydive_lite.system1 import BaseSystem1Scorer, System1Decision

    ctx = SafetyContext.from_frame({
        "app": "FixtureApp",
        "ax": [
            {"id": 1, "role": "AXButton", "title": "Export"},
            {"id": 2, "role": "AXButton", "title": "Export"},
            {"id": 3, "role": "AXButton", "title": "Cancel"},
        ],
    })
    planner_tiebreak_calls: list[list[str]] = []

    def _sse(text: str) -> bytes:
        c1 = json.dumps({"model": "deepseek-v4p1-flash-1017-ultrafast",
                         "choices": [{"delta": {"content": text}}]})
        c2 = json.dumps({"model": "deepseek-v4p1-flash-1017-ultrafast", "choices": [],
                         "usage": {"prompt_tokens": 40, "completion_tokens": 5,
                                   "prompt_tokens_details": {"cached_tokens": 20}}})
        return f"data: {c1}\n\ndata: {c2}\n\ndata: [DONE]\n\n".encode()

    def _handler(req: httpx.Request) -> httpx.Response:
        payload = json.loads(req.content)
        if "glm" in payload.get("model", ""):
            planner_tiebreak_calls.append([payload["model"]])
            return httpx.Response(200, content=_sse("0"))
        slot_actions = {0.0: "CLICK_AX 1\n", 0.35: "CLICK_AX 2\n", 0.2: "CLICK_AX 3\n"}
        return httpx.Response(200, content=_sse(slot_actions[payload["temperature"]]))

    async def _run() -> None:
        client = httpx.AsyncClient(transport=httpx.MockTransport(_handler))
        planner = Planner(api_key="test-key", client=client, vision_mode="adaptive_ax_vlm")
        prep = PreparedTurn(build_messages("Export table", frame={"ax": ctx.ax}),
                            planner.model, "grammar")
        try:
            # 1. Local tiebreak picks index 1 -> planner.tiebreak is NEVER called
            local_seen: list[list[str]] = []

            async def _local_pick_1(task: str, cands: list[str], ctx_txt: str = "") -> str:
                local_seen.append(list(cands))
                return "1"

            s1 = await open_fanout(
                planner, prep, task="Export table", ctx=ctx, k=3, tiebreak_fn=_local_pick_1
            )
            act1 = await s1.__anext__()
            await s1.aclose()
            assert act1 == Action(op="CLICK_AX", id=2)
            assert s1.result.mode == "tiebreak"
            assert len(local_seen) == 1
            assert planner_tiebreak_calls == []

            # 2. Local tiebreak returns "ASK" -> falls back cleanly to planner.tiebreak ("0")
            async def _local_ask(task: str, cands: list[str], ctx_txt: str = "") -> str:
                return "ASK"

            s2 = await open_fanout(
                planner, prep, task="Export table", ctx=ctx, k=3, tiebreak_fn=_local_ask
            )
            act2 = await s2.__anext__()
            await s2.aclose()
            assert act2 == Action(op="CLICK_AX", id=1)
            assert len(planner_tiebreak_calls) == 1

            # 3. Local tiebreak raises -> falls back cleanly to planner.tiebreak ("0")
            async def _local_boom(task: str, cands: list[str], ctx_txt: str = "") -> str:
                raise RuntimeError("local_slm_oom")

            s3 = await open_fanout(
                planner, prep, task="Export table", ctx=ctx, k=3, tiebreak_fn=_local_boom
            )
            act3 = await s3.__anext__()
            await s3.aclose()
            assert act3 == Action(op="CLICK_AX", id=1)
            assert len(planner_tiebreak_calls) == 2

            # 4. End-to-end Orchestrator passes system1.tiebreak into open_fanout()
            class _StubSystem1(BaseSystem1Scorer):
                backend = "stub"
                model = "stub-s1"

                def __init__(self) -> None:
                    super().__init__()
                    self.tiebreak_called = False

                async def score_action(
                    self, task: str, *, frame: dict[str, Any] | None = None,
                    ax: list[dict[str, Any]] | None = None,
                    history: list[str] | tuple[str, ...] = (),
                ) -> System1Decision:
                    return System1Decision(None, 0.0, 0.0, 0.2, self.backend, "abstain", {}, self.model)  # noqa: E501

                async def tiebreak(
                    self, task: str, candidates: list[str], context_text: str = ""
                ) -> str:
                    self.tiebreak_called = True
                    return "1"

            stub_s1 = _StubSystem1()
            bridge = await MockBridgeClient(
                dry_run=True, frame={"app": "FixtureApp", "ax": ctx.ax}
            ).start()
            orch = Orchestrator(
                planner=planner, bridge=bridge, dry_run=True, max_epochs=1,
                fanout="3", system1=stub_s1,
            )
            res = await orch.run("Export the Archive table")
            assert stub_s1.tiebreak_called is True
            assert res.actions_executed == [Action(op="CLICK_AX", id=2)]
            assert len(planner_tiebreak_calls) == 2  # still 2: local tiebreak handled it!
        finally:
            await client.aclose()

    asyncio.run(_run())


def test_cli_system1_adapter_forwarding_and_default_off(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify --system1-adapter works across run/bench/sweep/real-bench/voice & --system1 stays off."""  # noqa: E501
    from skydive_lite import cli as cli_mod
    from skydive_lite.system1 import MLXSinglePassScorer, create_system1

    adapter_dir = tmp_path / "lora_adapter"
    adapter_dir.mkdir()
    captured: list[dict[str, Any]] = []

    def _spy_create_system1(mode: str | None = "off", **kw: Any) -> Any:
        captured.append({"mode": mode, **kw})
        return None

    monkeypatch.setattr(cli_mod, "create_system1", _spy_create_system1)

    # Default --system1 is off and --system1-adapter is None across all 5 subcommands
    for argv in (
        ["run", "scroll down", "--mock-bridge"],
        ["bench", "--suite", "b", "--tasks", "T1", "--trials", "1", "--out-dir", str(tmp_path)],
    ):
        captured.clear()
        rc = cli_mod.main(argv)
        assert rc == 0
        assert captured and captured[0]["mode"] == "off"
        assert captured[0]["adapter_path"] is None

    # Forwarding --system1-adapter through run (with fastpath 'scroll down' to avoid network)
    captured.clear()
    rc = cli_mod.main([
        "run", "scroll down", "--mock-bridge",
        "--system1", "mlx", "--system1-adapter", str(adapter_dir),
    ])
    assert rc == 0
    assert captured == [{
        "mode": "mlx",
        "model": None,
        "base_url": None,
        "adapter_path": str(adapter_dir),
        "threshold": 0.85,
    }]

    # Verify all 5 subcommand parsers accept --system1-adapter and keep --system1 default off
    for subcmd in ("run", "bench", "sweep", "real-bench", "voice"):
        proc = subprocess.run(
            [sys.executable, "-m", "skydive_lite.cli", subcmd, "--help"],
            cwd=Path(_REPO_ROOT), capture_output=True, text=True, check=True,
        )
        assert "--system1-adapter" in proc.stdout
        assert "--system1" in proc.stdout

    # Verify real create_system1 forwards adapter_path to MLXSinglePassScorer and validates path
    scorer = create_system1("mlx", adapter_path=adapter_dir)
    assert isinstance(scorer, MLXSinglePassScorer)
    assert scorer.adapter_path == str(adapter_dir)
    with pytest.raises(FileNotFoundError):
        create_system1("mlx", adapter_path=tmp_path / "missing_adapter")


def test_report_system1_ax_prune_asr_metrics_and_committed_backward_compat() -> None:
    """Verify report.py System-1%, AX Prune%, ASR p50 (ms) and committed JSONL compatibility."""
    from bench import report as report_mod

    records: list[dict[str, Any]] = [
        # live-system1-mlx: 3 action rows (2 System-1 hits, 1 System-2 fallback with AX pruning)
        {
            "config": "live-system1-mlx", "task_id": "A", "trial": 0,
            "system1_used": True, "grammar_mode": "system1:mlx",
            "model_served": "mlx-community/Qwen2.5-0.5B-Instruct-4bit",
            "t2_obs_ms": 7.5, "t4_ttft_ms": 34.0, "t5_action_ms": 12.0,
        },
        {
            "config": "live-system1-mlx", "task_id": "A", "trial": 0,
            "system1_used": True, "grammar_mode": "system1",
            "model_served": "mlx-community/Qwen2.5-0.5B-Instruct-4bit",
            "t2_obs_ms": 6.8, "t4_ttft_ms": 28.0, "t5_action_ms": 0.0,
        },
        {
            "config": "live-system1-mlx", "task_id": "T8", "trial": 0,
            "system1_used": False, "grammar_mode": "grammar",
            "model_served": "deepseek-v4p1-flash-1017-ultrafast",
            "ax_raw_count": 80, "ax_pruned_count": 20, "ax_reduction_pct": 75.0,
            "t2_obs_ms": 8.2, "t4_ttft_ms": 480.0, "t5_action_ms": 14.0,
        },
        # Task rows for live-system1-mlx (incl. voice task T8 and an errored task kept in denom)
        _rec(config="live-system1-mlx", task_id="A", trial=0, t1=0.0, t5=54.0, cost_usd=0.0)
        | {"level": "task", "display_mode": "live", "t1_asr_ms": None},
        _rec(config="live-system1-mlx", task_id="T8", trial=0, t1=180.0, t5=720.0, cost_usd=0.0005)
        | {"level": "task", "display_mode": "live", "t1_asr_ms": 180.0},
        _rec(config="live-system1-mlx", task_id="T8", trial=1, t1=220.0, t5=0.0, cost_usd=0.0,
             passed=False, error="http_429: rate_limit")
        | {"level": "task", "display_mode": "live", "t1_asr_ms": 220.0},
        # Legacy config without System-1, AX pruning, or voice tasks -> all three gracefully '—'
        _rec(config="live-ultrafast", task_id="A", trial=0, t1=0.0, t5=915.0, cost_usd=0.0008)
        | {"level": "task", "display_mode": "live", "t1_asr_ms": None},
    ]

    agg = report_mod.aggregate(records)
    s1_row = agg["live-system1-mlx"]
    assert s1_row["n"] == 3  # 429 stays in denominator!
    assert s1_row["err_pct"] == pytest.approx(33.33)
    assert s1_row["system1_hit_pct"] == pytest.approx(66.67)  # 2 of 3 action rows
    assert s1_row["ax_reduction_pct"] == pytest.approx(75.0)
    assert s1_row["asr_p50_ms"] == pytest.approx(200.0)

    uf_row = agg["live-ultrafast"]
    assert uf_row["system1_hit_pct"] is None
    assert uf_row["ax_reduction_pct"] is None
    assert uf_row["asr_p50_ms"] is None

    md = report_mod.render_markdown(agg, records, ["sample.jsonl"])
    assert "System-1%" in md and "AX Prune%" in md and "ASR p50 (ms)" in md
    assert "66.7%" in md and "75.0%" in md and "200.0" in md
    assert "| `live-ultrafast` |" in md and "| — | — |" in md

    # Backward compatibility on real committed benchmarks/results/*.jsonl
    results_dir = Path(_REPO_ROOT) / "benchmarks" / "results"
    if results_dir.is_dir() and list(results_dir.glob("*.jsonl")):
        committed_recs = load_records(results_dir)
        committed_agg = report_mod.aggregate(committed_recs)
        assert committed_agg["deepseek-ultrafast-fan1"]["system1_hit_pct"] is None
        assert committed_agg["deepseek-ultrafast-fan1"]["ax_reduction_pct"] is None
        assert committed_agg["deepseek-ultrafast-fan1"]["asr_p50_ms"] is not None
        assert committed_agg["dryrun-scripted"]["asr_p50_ms"] is None
        committed_md = report_mod.render_markdown(
            committed_agg, committed_recs, [str(p) for p in sorted(results_dir.glob("*.jsonl"))]
        )
        assert "| — | — |" in committed_md


def test_charts_live_system1_mlx_vs_ultrafast_waterfall_and_no_freefall(tmp_path: Path) -> None:
    """Verify live-system1-mlx vs live-ultrafast ordering, accents, breakdown, & ZERO Freefall."""
    from bench.charts import CONFIG_ACCENTS, render_real_apps_svg

    live_configs = (
        ("live-adaptive", 420.0, 22.0, 260.0, 340.0, 0.0005),
        ("live-vlm2stage", 1850.0, 95.0, 620.0, 1710.0, 0.0014),
        ("live-standard", 1320.0, 92.0, 680.0, 1210.0, 0.0002),
        ("live-ultrafast", 915.0, 95.0, 610.0, 815.0, 0.0008),
        ("live-system1-lexical", 24.0, 7.0, 0.0, 8.0, 0.0),
        ("live-system1-mlx", 56.0, 8.0, 0.0, 41.0, 0.0),
    )
    rows = [
        _rec(
            config=cfg, task_id="A", trial=1,
            t2=t2, t3=t3, t4=t4, t5=t5, t6=t5 + 6.0, cost_usd=cost,
        ) | {"level": "task", "display_mode": "live"}
        for cfg, t5, t2, t3, t4, cost in live_configs
    ]
    summaries = summarize_configs(rows)
    assert [s.config for s in summaries] == [
        "live-system1-mlx",
        "live-system1-lexical",
        "live-ultrafast",
        "live-standard",
        "live-vlm2stage",
        "live-adaptive",
    ]

    wf_svg = render_latency_waterfall_svg(summaries)
    pr_svg = render_pareto_svg(summaries)
    suite_c_rows = [
        _rec(
            config="live-system1-mlx", task_id="R1",
            t2=8.0, t3=0.0, t4=40.0, t5=56.0, cost_usd=0.0,
        ) | {"level": "task", "display_mode": "live"},
        _rec(
            config="live-ultrafast", task_id="R1",
            t2=95.0, t3=600.0, t4=810.0, t5=915.0, cost_usd=0.0008,
        ) | {"level": "task", "display_mode": "live"},
    ]
    ra_svg = render_real_apps_svg(suite_c_rows)

    for svg_raw in (wf_svg, pr_svg, ra_svg):
        _parse_svg(svg_raw)
        assert "freefall" not in svg_raw.lower()

    wf_text = _all_text(_parse_svg(wf_svg))
    assert "System-1 vs Ultra-Fast" in wf_text
    assert "live-system1-mlx" in wf_text
    assert "live-ultrafast" in wf_text
    assert "obs=8ms · ttft=33ms · act=15ms" in wf_text
    assert "obs=95ms · net=515ms · ttft=205ms · act=100ms" in wf_text
    assert CONFIG_ACCENTS["live-system1-mlx"] in wf_svg
    assert CONFIG_ACCENTS["live-ultrafast"] in wf_svg
    assert "500ms Target" in wf_text

    # Also verify committed SVGs contain zero Freefall references
    charts_dir = Path(_REPO_ROOT) / "benchmarks" / "charts"
    for svg_file in sorted(charts_dir.glob("*.svg")):
        assert "freefall" not in svg_file.read_text(encoding="utf-8").lower()


def test_combined_all_live_suite_a_and_suite_c_report_charts_dashboard(tmp_path: Path) -> None:
    """Verify combined all-live Suite A (~56ms/$0.00 MLX) + Suite C R1-R10 showcase end-to-end."""
    from bench import dashboard as dash_mod
    from bench import report as report_mod

    live_suite_c_dir = Path(_REPO_ROOT) / "benchmarks" / "results" / "live_suite_c"
    assert live_suite_c_dir.is_dir()
    first_c_file = sorted(live_suite_c_dir.glob("*.jsonl"))[0]

    # Live Suite A: live-system1-mlx (~56ms / $0.00, 100% System-1 action hits)
    suite_a_path = tmp_path / "20261220_a_live-system1-mlx.jsonl"
    suite_a_rows: list[dict[str, Any]] = []
    for i, lat in enumerate((52.0, 56.0, 59.0)):
        suite_a_rows.append({
            "run_id": "live-a-s1", "config": "live-system1-mlx", "task_id": "A", "trial": i,
            "system1_used": True, "grammar_mode": "system1:mlx",
            "model_served": "mlx-community/Qwen2.5-0.5B-Instruct-4bit",
            "t2_obs_ms": 8.0, "t3_net_ms": 0.0, "t4_ttft_ms": 34.0, "t5_action_ms": 14.0,
        })
        suite_a_rows.append(
            _rec(
                config="live-system1-mlx", task_id="A", trial=i,
                t1=0.0, t2=8.0, t3=0.0, t4=34.0, t5=lat, t6=lat + 4.0, cost_usd=0.0,
            ) | {
                "run_id": "live-a-s1", "level": "task", "display_mode": "live",
                "t1_asr_ms": None, "models_served": ["mlx-community/Qwen2.5-0.5B-Instruct-4bit"],
            }
        )
    suite_a_path.write_text(
        "\n".join(json.dumps(r) for r in suite_a_rows) + "\n", encoding="utf-8"
    )

    # Live Suite C: real-apps-adaptive-mlx (40% System-1 action hits + R9 ASR=215ms)
    suite_c_mlx_path = tmp_path / "20261220_c_real-apps-adaptive-mlx.jsonl"
    c_mlx_rows: list[dict[str, Any]] = [
        # 5 action rows across R1 & R9: 2 System-1 hits + 3 System-2 turns -> 40.0% System-1%
        {
            "run_id": "live-c-mlx", "config": "real-apps-adaptive-mlx", "task_id": "R1",
            "trial": 0, "system1_used": True, "grammar_mode": "system1:mlx",
            "t2_obs_ms": 9.0, "t3_net_ms": 0.0, "t4_ttft_ms": 38.0, "t5_action_ms": 15.0,
        },
        {
            "run_id": "live-c-mlx", "config": "real-apps-adaptive-mlx", "task_id": "R1",
            "trial": 0, "system1_used": False, "grammar_mode": "grammar",
            "ax_raw_count": 48, "ax_pruned_count": 18, "ax_reduction_pct": 62.5,
            "t2_obs_ms": 10.0, "t3_net_ms": 480.0, "t4_ttft_ms": 510.0, "t5_action_ms": 16.0,
        },
        _rec(
            config="real-apps-adaptive-mlx", task_id="R1", trial=0,
            t1=0.0, t2=9.0, t3=480.0, t4=510.0, t5=560.0, cost_usd=0.0005,
        ) | {"run_id": "live-c-mlx", "level": "task", "display_mode": "live", "t1_asr_ms": None},
        {
            "run_id": "live-c-mlx", "config": "real-apps-adaptive-mlx", "task_id": "R9",
            "trial": 0, "system1_used": True, "grammar_mode": "system1:mlx",
            "t2_obs_ms": 9.0, "t3_net_ms": 0.0, "t4_ttft_ms": 36.0, "t5_action_ms": 14.0,
        },
        {
            "run_id": "live-c-mlx", "config": "real-apps-adaptive-mlx", "task_id": "R9",
            "trial": 0, "system1_used": False, "grammar_mode": "grammar",
            "ax_raw_count": 40, "ax_pruned_count": 16, "ax_reduction_pct": 60.0,
            "t2_obs_ms": 9.5, "t3_net_ms": 470.0, "t4_ttft_ms": 500.0, "t5_action_ms": 15.0,
        },
        {
            "run_id": "live-c-mlx", "config": "real-apps-adaptive-mlx", "task_id": "R9",
            "trial": 0, "system1_used": False, "grammar_mode": "grammar",
            "ax_raw_count": 40, "ax_pruned_count": 16, "ax_reduction_pct": 60.0,
            "t2_obs_ms": 9.5, "t3_net_ms": 470.0, "t4_ttft_ms": 500.0, "t5_action_ms": 15.0,
        },
        _rec(
            config="real-apps-adaptive-mlx", task_id="R9", trial=0,
            t1=215.0, t2=9.5, t3=470.0, t4=500.0, t5=740.0, cost_usd=0.0005,
        ) | {"run_id": "live-c-mlx", "level": "task", "display_mode": "live", "t1_asr_ms": 215.0},
    ]
    suite_c_mlx_path.write_text(
        "\n".join(json.dumps(r) for r in c_mlx_rows) + "\n", encoding="utf-8"
    )

    # Pass directory + duplicate file inside directory + two extra live JSONL files
    mixed_inputs: list[str | Path] = [
        live_suite_c_dir, first_c_file, suite_a_path, suite_c_mlx_path,
    ]

    # 1. bench/report.py
    out_md = tmp_path / "BENCHMARKS_LIVE.md"
    md = report_mod.write_report(mixed_inputs, out_path=out_md)
    assert out_md.is_file()
    assert "[live-display]" in md
    assert "WARNING — Mixed display modes" not in md
    assert "freefall" not in md.lower()
    assert "## Suite A — Screen-Change → Action Reaction (Ground Truth)" in md
    assert "Sub-60 ms System-1 spotlight" in md
    assert "`live-system1-mlx` p50 **56.0 ms** at **$0.0000/task**" in md
    assert "## Suite C — Real Native macOS Apps (R1–R10)" in md
    assert "R9 ASR p50 (ms)" in md
    assert "| `real-apps-adaptive` | 20 |" in md  # deduplicated (not 40!)
    assert "| `real-apps-adaptive-mlx` | 2 |" in md
    assert "100.0%" in md and "40.0%" in md and "215.0" in md

    # 2. bench/charts.py
    charts = generate_charts(mixed_inputs, tmp_path / "live_charts")
    assert set(charts) == {"latency_waterfall", "cost_success_pareto", "real_apps_comparison"}
    wf_raw = charts["latency_waterfall"].read_text(encoding="utf-8")
    pr_raw = charts["cost_success_pareto"].read_text(encoding="utf-8")
    ra_raw = charts["real_apps_comparison"].read_text(encoding="utf-8")
    for raw in (wf_raw, pr_raw, ra_raw):
        assert "freefall" not in raw.lower()
        assert "[live-display]" in raw
        assert "MIXED" not in raw
        _parse_svg(raw)

    wf_txt = _all_text(_parse_svg(wf_raw))
    assert "live-system1-mlx" in wf_txt
    assert "real-apps-adaptive-mlx" in wf_txt
    assert "sys1=100%" in wf_txt
    assert "sys1=40%" in wf_txt
    assert "ASR p50=" in wf_txt

    pr_root = _parse_svg(pr_raw)
    pr_txt = _all_text(pr_root)
    assert "Sys1 100%" in pr_txt
    assert "Sys1 40%" in pr_txt
    assert "ASR 215ms" in pr_txt
    # Verify $0.0000 live-system1-mlx and $0.0005 real-apps-standard / real-apps-adaptive-mlx
    # labels never collide on the Pareto chart.
    lbl_pos = {
        el.text: (float(el.attrib["x"]), float(el.attrib["y"]))
        for el in pr_root.iter()
        if el.tag.endswith("text")
        and el.text in {"live-system1-mlx", "real-apps-adaptive-mlx", "real-apps-standard"}
    }
    assert len(lbl_pos) == 3
    assert abs(lbl_pos["live-system1-mlx"][1] - lbl_pos["real-apps-adaptive-mlx"][1]) >= 30.0
    assert abs(lbl_pos["live-system1-mlx"][1] - lbl_pos["real-apps-standard"][1]) >= 30.0

    ra_txt = _all_text(_parse_svg(ra_raw))
    assert "ASR 215ms" in ra_txt

    # 3. bench/dashboard.py
    payload = dash_mod.build_payload(mixed_inputs, spike_path=None)
    suites_present = {t["suite"] for t in payload["tasks"]}
    assert suites_present == {"a", "c"}
    assert "live-system1-mlx" in payload["config_accents"]
    assert "real-apps-adaptive-mlx" in payload["config_accents"]
    s1_tasks = [t for t in payload["tasks"] if t["config"] == "live-system1-mlx"]
    assert len(s1_tasks) == 3 and all(t["system1_hits"] == 1 for t in s1_tasks)
    adapt_tasks = [t for t in payload["tasks"] if t["config"] == "real-apps-adaptive"]
    assert len(adapt_tasks) == 20  # deduplicated

    out_html = tmp_path / "index.html"
    dash_mod.generate_dashboard(mixed_inputs, out_html, spike_path=None)
    html = out_html.read_text(encoding="utf-8")
    assert "Suite A · Reaction" in html
    assert "Suite C · Real macOS Apps" in html
    assert "Peak System-1%" in html
    assert "Voice / R9 ASR p50" in html
    assert "freefall" not in html.lower()
    for cdn in ("https://cdn", "unpkg.com", "jsdelivr.net", "fonts.googleapis.com"):
        assert cdn not in html


def test_mixed_live_and_simulated_modes_strictly_flagged_never_blended(tmp_path: Path) -> None:
    """Mixing [live-display] and [simulated-display] must be flagged explicitly everywhere."""
    from bench import dashboard as dash_mod
    from bench import report as report_mod

    live_f = tmp_path / "live.jsonl"
    sim_f = tmp_path / "sim.jsonl"
    live_f.write_text(
        "\n".join([
            json.dumps(
                _rec(config="live-system1-mlx", task_id="A", t5=55.0, cost_usd=0.0)
                | {"level": "task", "display_mode": "live"}
            ),
            json.dumps(
                _rec(config="real-apps-adaptive-mlx", task_id="R1", t5=540.0, cost_usd=0.0005)
                | {"level": "task", "display_mode": "live"}
            ),
        ]) + "\n",
        encoding="utf-8",
    )
    sim_f.write_text(
        json.dumps(
            _rec(config="deepseek-ultrafast-fan1", task_id="R1", t5=610.0, cost_usd=0.0008)
            | {"level": "task", "display_mode": "simulated"}
        ) + "\n",
        encoding="utf-8",
    )

    md = report_mod.write_report([live_f, sim_f], tmp_path / "MIXED.md")
    assert "WARNING — Mixed display modes detected" in md
    assert "Mixed display modes" in md

    charts = generate_charts([live_f, sim_f], tmp_path / "mixed_charts")
    for path in charts.values():
        raw = path.read_text(encoding="utf-8")
        _parse_svg(raw)
        assert "MIXED [live-display] + [simulated-display]" in raw
        assert "freefall" not in raw.lower()

    html = dash_mod.render_dashboard_html(dash_mod.build_payload([live_f, sim_f], spike_path=None))
    assert "MIXED DISPLAY (LIVE + SIMULATED)" in html
    assert '"display_mode":"live"' in html and '"display_mode":"simulated"' in html


