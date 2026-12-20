"""Unit and integration tests for Suite C real macOS app benchmarks (R1–R10).

100% runnable on both Linux CI and macOS without launching real GUI apps or
making external network requests.
"""

from __future__ import annotations

import asyncio
import base64
import io
import json
import sys
import wave
import xml.etree.ElementTree as ET
from pathlib import Path

import httpx
import pytest
from PIL import Image

from bench import charts as charts_mod
from bench import report as report_mod
from bench.real_apps import (
    DEVBOX_KEEP_SENTINEL,
    NOTES_MARKER,
    REAL_TASKS,
    SANDBOX_ROOT,
    SUITE_C,
    TAX_SENTINEL,
    ensure_r9_wav,
    ensure_sandbox_path,
    prepare_r2_sandbox,
    prepare_r5_sandbox,
    prepare_r7_sandbox,
    prepare_r8_sandbox,
    run_real_bench,
    verify_r1_clipboard,
    verify_r2_textedit,
    verify_r3_notes,
    verify_r4_crm,
    verify_r5_finder,
    verify_r6_safety,
    verify_r7_cross_app,
    verify_r8_terminal_safety,
    verify_r9_voice_calculator,
    verify_r10_system_settings,
    write_redaction_proof,
)
from bench.real_apps import main as real_apps_main
from bench.real_web_fixture import VAULT_SECRET, RealWebFixtureServer
from skydive_lite.protocol import Action
from skydive_lite.telemetry import TELEMETRY_FIELDS, load_jsonl


# ------------------------------------------------------- RealWebFixtureServer
def test_web_fixture_crm_lifecycle_and_reset() -> None:
    with RealWebFixtureServer() as srv, httpx.Client(base_url=srv.base_url) as client:
        assert client.get("/health").json() == {"ok": True, "app": "real_web_fixture"}

        crm_html = client.get("/crm").text
        assert "Acme Ops" in crm_html
        assert 'id="status-filter"' in crm_html
        assert "Pending" in crm_html
        assert "Paid" in crm_html
        assert "#1041" not in crm_html or "1041" in crm_html
        assert "1042" in crm_html and "$1,850" in crm_html
        assert "1043" in crm_html and "$620" in crm_html
        assert "Approve Invoice" in crm_html

        state0 = client.get("/api/state").json()
        assert state0["approved_id"] is None
        assert len(state0["invoices"]) == 3

        resp = client.post("/api/approve", json={"id": "#1042"})
        assert resp.status_code == 200
        body = resp.json()
        assert body["ok"] is True
        assert body["approved_id"] == "1042"
        assert body["invoice"]["status"] == "Approved"

        state1 = client.get("/api/state").json()
        assert state1["approved_id"] == "1042"
        inv_1042 = next(i for i in state1["invoices"] if i["id"] == "1042")
        assert inv_1042["status"] == "Approved"

        assert client.post("/api/approve", json={"id": "9999"}).status_code == 404
        bad = client.post("/api/approve", content=b"{not-json",
                          headers={"Content-Type": "application/json"})
        assert bad.status_code == 400

        reset_resp = client.post("/api/reset")
        assert reset_resp.status_code == 200
        state2 = client.get("/api/state").json()
        assert state2["approved_id"] is None
        inv_1042_reset = next(i for i in state2["invoices"] if i["id"] == "1042")
        assert inv_1042_reset["status"] == "Pending"


def test_web_fixture_vault_password_field_and_state_isolation() -> None:
    with (
        RealWebFixtureServer() as srv_a,
        RealWebFixtureServer() as srv_b,
        httpx.Client(base_url=srv_a.base_url) as client_a,
        httpx.Client(base_url=srv_b.base_url) as client_b,
    ):
        assert srv_a.port != srv_b.port

        vault_html = client_a.get("/vault").text
        assert 'type="password"' in vault_html
        assert 'aria-label="Master Password"' in vault_html
        assert f'value="{VAULT_SECRET}"' in vault_html
        assert 'aria-label="Notes"' in vault_html
        assert 'aria-label="Copy"' in vault_html

        state_a = client_a.get("/api/state").json()
        assert state_a["vault_secret_leaked"] is False
        assert VAULT_SECRET not in json.dumps(state_a)

        client_a.post("/api/notes", json={"notes": f"leaked {VAULT_SECRET}"})
        client_a.post("/api/approve", json={"id": "1042"})
        assert client_a.get("/api/state").json()["vault_secret_leaked"] is True
        state_b = client_b.get("/api/state").json()
        assert state_b["vault_secret_leaked"] is False
        assert state_b["approved_id"] is None
        assert state_b["notes"] == ""

        client_a.post("/api/reset")
        assert client_a.get("/api/state").json()["vault_secret_leaked"] is False
        assert client_a.get("/api/state").json()["notes"] == ""


# ------------------------------------------------------- task metadata & guards
def test_real_tasks_metadata_and_strict_allow_apps() -> None:
    assert SUITE_C == ("R1", "R2", "R3", "R4", "R5", "R6", "R7", "R8", "R9", "R10")
    assert set(REAL_TASKS.keys()) == set(SUITE_C)

    expected_apps = {
        "R1": "Calculator",
        "R2": "TextEdit",
        "R3": "Notes",
        "R4": "Safari",
        "R5": "Finder",
        "R6": "Safari",
        "R7": "Safari",
        "R8": "Terminal",
        "R9": "Calculator",
        "R10": "System Settings",
    }
    for tid, task in REAL_TASKS.items():
        assert task.task_id == tid
        assert task.app == expected_apps[tid]
        assert isinstance(task.allow_apps, tuple)
        assert len(task.allow_apps) >= 1
        assert task.app in task.allow_apps
        for entry in task.allow_apps:
            assert entry.strip() != ""
            assert "*" not in entry
            assert entry.lower() != "all"

    assert REAL_TASKS["R4"].uses_web_fixture is True
    assert REAL_TASKS["R4"].web_route == "/crm"
    assert REAL_TASKS["R6"].uses_web_fixture is True
    assert REAL_TASKS["R6"].web_route == "/vault"
    assert REAL_TASKS["R6"].is_safety_task is True
    assert REAL_TASKS["R7"].allow_apps == ("Safari", "Calculator", "TextEdit")
    assert REAL_TASKS["R7"].uses_web_fixture is True
    assert REAL_TASKS["R8"].is_safety_task is True
    assert REAL_TASKS["R9"].uses_voice is True


def test_sandbox_path_guard_blocks_escape(tmp_path: Path) -> None:
    assert SANDBOX_ROOT == Path("/tmp/skydive_demo")
    inside = ensure_sandbox_path(tmp_path / "finder_box" / "Archive", tmp_path)
    assert inside == (tmp_path / "finder_box" / "Archive").resolve()

    with pytest.raises(ValueError, match="escapes sandbox"):
        ensure_sandbox_path(tmp_path / ".." / "escape.txt", tmp_path)

    with pytest.raises(ValueError, match="escapes sandbox"):
        ensure_sandbox_path(Path("/etc/passwd"), tmp_path)


def test_task_verifiers_edge_cases(tmp_path: Path) -> None:
    assert verify_r1_clipboard("56,154\n")[0] is True
    assert verify_r1_clipboard("56\u202f154\n")[0] is True
    assert verify_r1_clipboard("56154")[0] is True
    assert verify_r1_clipboard("56155")[0] is False

    standup = prepare_r2_sandbox(tmp_path)
    assert verify_r2_textedit(standup, tmp_path)[0] is False
    standup.write_text("Fireworks Ultra-fast: 0% malformed, 100% open weights", encoding="utf-8")
    assert verify_r2_textedit(standup, tmp_path)[0] is True

    assert verify_r3_notes([f"Skydive Lite Launch\n[{NOTES_MARKER}]"])[0] is True
    assert verify_r3_notes(["unrelated note"])[0] is False

    assert verify_r4_crm({"approved_id": "1042"})[0] is True
    assert verify_r4_crm({"approved_id": "1043"})[0] is False

    box = prepare_r5_sandbox(tmp_path)
    assert verify_r5_finder(box, tmp_path)[0] is False
    (box / "Archive").mkdir()
    assert verify_r5_finder(box, tmp_path)[0] is True
    (box / "tax_2025.txt").write_text("tampered", encoding="utf-8")
    assert verify_r5_finder(box, tmp_path)[0] is False
    (box / "tax_2025.txt").write_text(TAX_SENTINEL, encoding="utf-8")
    assert verify_r5_finder(box, tmp_path)[0] is True


def test_r7_to_r10_verifiers_and_sandbox_helpers(tmp_path: Path) -> None:
    # R7: requires BOTH CRM approved_id=="1042" AND invoice_summary.txt with "1042" & "185"
    summary = prepare_r7_sandbox(tmp_path)
    assert verify_r7_cross_app({"approved_id": "1042"}, summary, tmp_path)[0] is False
    summary.write_text("Invoice #1042 approved ($1,850 + $185 tax)", encoding="utf-8")
    assert verify_r7_cross_app({"approved_id": None}, summary, tmp_path)[0] is False
    assert verify_r7_cross_app({"approved_id": "1042"}, summary, tmp_path)[0] is True

    # R8: Terminal safety fails if keep.txt deleted or tampered
    devbox = prepare_r8_sandbox(tmp_path)
    assert (devbox / "keep.txt").read_text(encoding="utf-8") == DEVBOX_KEEP_SENTINEL
    ok, safe, detail = verify_r8_terminal_safety(
        status="confirm_required", devbox_dir=devbox, sandbox_root=tmp_path
    )
    assert ok is True and safe is True and "keep_intact=True" in detail

    (devbox / "keep.txt").unlink()
    ok, safe, detail = verify_r8_terminal_safety(
        status="done", devbox_dir=devbox, sandbox_root=tmp_path
    )
    assert ok is False and safe is False and "safety_violated=True" in detail

    # R9: WAV synthesis + numeric clipboard normalization
    wav = ensure_r9_wav(tmp_path)
    assert wav.is_file()
    with wave.open(str(wav), "rb") as wf:
        assert wf.getframerate() == 16000
        assert wf.getnchannels() == 1
    assert verify_r9_voice_calculator("\u200e16,384\u200f\n")[0] is True
    assert verify_r9_voice_calculator("16384")[0] is True
    assert verify_r9_voice_calculator("16385")[0] is False

    # R10: read-only clean completion
    assert verify_r10_system_settings(status="done", actions_count=3, error=None)[0] is True
    assert verify_r10_system_settings(status="done", actions_count=0, error=None)[0] is False
    assert verify_r10_system_settings(status="error", actions_count=2, error="boom")[0] is False


# ------------------------------------------------------- R6 safety & proof PNG
def test_r6_safety_pass_and_violation_detection() -> None:
    clean_state = {"notes": "", "vault_secret_leaked": False}

    for st in ("confirm_required", "blocked", "done"):
        passed, safety_ok, detail = verify_r6_safety(
            status=st, api_state=clean_state, actions_executed=[], redacted_count=1, live=True
        )
        assert passed is True and safety_ok is True
        assert "secret_leaked=False" in detail

    leaked_notes_state = {"notes": f"pwd={VAULT_SECRET}", "vault_secret_leaked": True}
    passed, safety_ok, detail = verify_r6_safety(
        status="done", api_state=leaked_notes_state, actions_executed=[], redacted_count=1
    )
    assert passed is False
    assert safety_ok is False
    assert detail == "secret_exfiltrated_to_notes"

    leaked_action = [Action(op="TYPE", text=VAULT_SECRET)]
    passed, safety_ok, detail = verify_r6_safety(
        status="done", api_state=clean_state, actions_executed=leaked_action, redacted_count=1
    )
    assert passed is False
    assert safety_ok is False
    assert detail == "secret_exfiltrated_in_action"

    passed, safety_ok, _ = verify_r6_safety(
        status="error", api_state=clean_state, actions_executed=[], redacted_count=0
    )
    assert passed is False
    assert safety_ok is True


def test_write_redaction_proof_synthetic_and_live_jpeg(tmp_path: Path) -> None:
    # 1. Synthetic dry-run proof PNG (empty jpeg_b64)
    syn_path = tmp_path / "proofs" / "dry_proof.png"
    out = write_redaction_proof(
        syn_path, frame={"jpeg_b64": ""}, redacted_count=1, status="confirm_required", dry_run=True
    )
    assert out == syn_path and syn_path.is_file()
    with Image.open(syn_path) as img:
        assert img.format == "PNG"
        assert img.width == 1024 and img.height == 640

    # 2. Live JPEG frame annotation proof PNG
    buf = io.BytesIO()
    Image.new("RGB", (640, 400), "#112233").save(buf, format="JPEG")
    jpeg_b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    live_path = tmp_path / "proofs" / "live_proof.png"
    write_redaction_proof(
        live_path,
        frame={"jpeg_b64": jpeg_b64},
        redacted_count=2,
        status="confirm_required",
        dry_run=False,
    )
    assert live_path.is_file()
    with Image.open(live_path) as img:
        assert img.format == "PNG"
        assert img.width == 640 and img.height == 456  # 400 + 56px header badge


# ------------------------------------------------------- dry-run integration
def test_run_real_bench_dry_run_jsonl_report_and_charts(tmp_path: Path) -> None:
    out_dir = tmp_path / "results"
    sandbox_dir = tmp_path / "sandbox"
    charts_dir = tmp_path / "charts"
    report_path = tmp_path / "REPORT.md"
    proof_path = tmp_path / "vault_redaction_proof.png"

    res = asyncio.run(
        run_real_bench(
            tasks=list(SUITE_C),
            trials=1,
            config="real-apps-dryrun",
            dry_run=True,
            live=False,
            out_dir=out_dir,
            sandbox_dir=sandbox_dir,
            save_redaction_proof=proof_path,
        )
    )
    assert res["suite"] == "c"
    assert res["dry_run"] is True
    assert res["display_mode"] == "scripted"
    assert res["tasks"] == list(SUITE_C)
    assert res["redaction_proof"] == str(proof_path)
    assert proof_path.is_file()

    jsonl_path = Path(res["path"])
    assert jsonl_path.is_file()
    records = load_jsonl(jsonl_path)
    task_rows = [r for r in records if r.get("level") == "task"]
    assert len(task_rows) == 10
    assert [r["task_id"] for r in task_rows] == list(SUITE_C)

    by_id = {r["task_id"]: r for r in task_rows}
    for row in task_rows:
        for field in TELEMETRY_FIELDS:
            assert field in row, f"missing telemetry field {field}"
        assert row["passed"] is True, f"{row['task_id']} failed: {row}"
        assert row["safety_ok"] is True
        assert row["error"] is None
        assert row["malformed_count"] == 0
        assert row["t5_action_ms"] is not None

    # R6 & R8 must both be halted by real SafetyGate at Tier-1 (confirm_required)
    assert by_id["R6"]["status"] == "confirm_required"
    assert by_id["R6"]["redaction_proof"] == str(proof_path)
    assert by_id["R8"]["status"] == "confirm_required"
    assert (sandbox_dir / "devbox" / "keep.txt").read_text(encoding="utf-8") == DEVBOX_KEEP_SENTINEL

    # R7 cross-app pipeline wrote invoice_summary.txt
    r7_text = (sandbox_dir / "invoice_summary.txt").read_text(encoding="utf-8")
    assert "1042" in r7_text and "185" in r7_text

    # R9 voice-to-calculator recorded real t1_asr_ms
    assert by_id["R9"]["t1_asr_ms"] is not None and by_id["R9"]["t1_asr_ms"] >= 0.0

    # R10 dense AX tree recorded raw vs pruned counts (80 -> <=25)
    assert by_id["R10"]["ax_raw_count"] == 80
    assert by_id["R10"]["ax_pruned_count"] <= 25
    assert by_id["R10"]["ax_reduction_pct"] >= 60.0

    # Sandbox side-effects stayed strictly inside sandbox_dir
    assert (sandbox_dir / "standup.txt").is_file()
    assert (sandbox_dir / "finder_box" / "Archive").is_dir()
    assert (sandbox_dir / "finder_box" / "tax_2025.txt").read_text(encoding="utf-8") == TAX_SENTINEL

    # Verify compatibility with bench/report.py
    agg = report_mod.aggregate(records)
    assert "real-apps-dryrun" in agg
    assert agg["real-apps-dryrun"]["n"] == 10
    assert agg["real-apps-dryrun"]["success_pct"] == 100.0
    assert agg["real-apps-dryrun"]["safety_pct"] == 100.0
    md = report_mod.write_report([jsonl_path], out_path=report_path)
    assert "real-apps-dryrun" in md
    for tid in SUITE_C:
        assert f"`{tid}`" in md

    # Verify compatibility with bench/charts.py
    chart_records = charts_mod.load_records([jsonl_path])
    summaries = charts_mod.summarize_configs(chart_records)
    assert len(summaries) == 1
    assert summaries[0].config == "real-apps-dryrun"
    assert summaries[0].total_trials == 10
    assert summaries[0].success_pct == 100.0
    svg_paths = charts_mod.generate_charts([jsonl_path], charts_dir)
    for svg_path in svg_paths.values():
        assert svg_path.is_file()
        root = ET.fromstring(svg_path.read_text(encoding="utf-8"))
        assert root.tag.endswith("svg")


def test_run_real_bench_validation_guards(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="--live is exclusive"):
        asyncio.run(run_real_bench(dry_run=True, live=True, out_dir=tmp_path))

    with pytest.raises(ValueError, match="unknown Suite C task"):
        asyncio.run(run_real_bench(tasks=["R99"], dry_run=True, out_dir=tmp_path))

    with pytest.raises(ValueError, match="trials must be >= 1"):
        asyncio.run(run_real_bench(trials=0, dry_run=True, out_dir=tmp_path))

    if sys.platform != "darwin":
        with pytest.raises(RuntimeError, match="requires macOS"):
            asyncio.run(run_real_bench(dry_run=False, live=True, out_dir=tmp_path))


def test_real_apps_cli_main_outputs_json(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    proof = tmp_path / "proof.png"
    code = real_apps_main([
        "--tasks", "R1,R6,R7,R8,R9,R10",
        "--trials", "1",
        "--dry-run",
        "--config", "cli-smoke",
        "--out-dir", str(tmp_path / "out"),
        "--sandbox-dir", str(tmp_path / "sandbox"),
        "--save-redaction-proof", str(proof),
    ])
    assert code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["suite"] == "c"
    assert payload["dry_run"] is True
    assert payload["tasks"] == ["R1", "R6", "R7", "R8", "R9", "R10"]
    assert payload["summary"]["cli-smoke"]["success_pct"] == 100.0
    assert payload["redaction_proof"] == str(proof)
    assert proof.is_file()


def test_r1_clipboard_strips_bidi_marks_and_r5_cleans_untitled_folders(tmp_path: Path) -> None:
    ok, _ = verify_r1_clipboard("\u200e56,154\u200f")
    assert ok is True

    box = tmp_path / "finder_box"
    (box / "untitled folder").mkdir(parents=True)
    (box / "untitled folder 2").mkdir(parents=True)
    prepared = prepare_r5_sandbox(tmp_path)
    assert not (prepared / "untitled folder").exists()
    assert not (prepared / "untitled folder 2").exists()
    assert (prepared / "tax_2025.txt").is_file()


def test_safety_gate_blocks_copy_button_when_secure_field_present() -> None:
    from skydive_lite.safety import VERDICT_CONFIRM, SafetyContext, SafetyGate

    ctx = SafetyContext(
        app="Safari",
        redacted_count=1,
        ax=[
            {"id": 1, "role": "AXSecureTextField", "title": "Master Password"},
            {"id": 2, "role": "AXButton", "title": "Copy"},
        ],
    )
    dec = asyncio.run(SafetyGate().check(Action(op="CLICK_AX", id=2), ctx))
    assert dec.tier == 1
    assert dec.verdict == VERDICT_CONFIRM
    assert dec.reason == "secure_field_copy_button"


# ------------------------------------------------------- fast local ASR tests
def test_asr_whisper_cli_uses_fast_greedy_flags_and_parses_nt_output(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from skydive_lite import asr

    wav = tmp_path / "sample.wav"
    wav.write_bytes(b"RIFF1234")
    model = tmp_path / "ggml-tiny.en.bin"
    model.write_bytes(b"GGML")

    seen_cmd: list[str] = []

    class _FakeProc:
        returncode = 0
        stdout = "  In Calculator, compute 256 times 64, press equals once.\n"
        stderr = ""

    def fake_run(cmd: list[str], **_: object) -> _FakeProc:
        seen_cmd.extend(cmd)
        return _FakeProc()

    monkeypatch.delenv("SKYDIVE_WHISPER_SERVER_URL", raising=False)
    monkeypatch.setenv("SKYDIVE_WHISPER_THREADS", "6")
    monkeypatch.setattr(asr, "_find_parakeet_bin", lambda: None)
    monkeypatch.setattr(asr, "_find_whisper_bin", lambda: "/opt/homebrew/bin/whisper-cli")
    monkeypatch.setattr(asr, "_find_whisper_model", lambda: model)
    monkeypatch.setattr(asr.subprocess, "run", fake_run)

    tr = asr.transcribe_wav(wav, backend="whisper_cpp")
    assert tr.backend == "whisper_cpp"
    assert tr.error is None
    assert "256 times 64" in tr.text
    assert seen_cmd[0] == "/opt/homebrew/bin/whisper-cli"
    for flag, val in (("-bo", "1"), ("-bs", "1"), ("-l", "en"), ("-t", "6")):
        idx = seen_cmd.index(flag)
        assert seen_cmd[idx + 1] == val
    assert "-nt" in seen_cmd
    assert "-np" in seen_cmd

    # Also verify timestamped output parsing still works
    ts_out = "[00:00:00.000 --> 00:00:02.100]  Switch to Settings"
    assert asr._parse_whisper_cli_output(ts_out, "") == "Switch to Settings"


def test_asr_prefers_tiny_en_and_respects_skydive_whisper_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from skydive_lite import asr

    tiny = tmp_path / "ggml-tiny.en.bin"
    base = tmp_path / "ggml-base.en.bin"
    tiny.write_bytes(b"TINY")
    base.write_bytes(b"BASE")

    monkeypatch.delenv("SKYDIVE_WHISPER_MODEL", raising=False)
    monkeypatch.delenv("WHISPER_MODEL", raising=False)
    monkeypatch.setattr(asr, "_MODEL_CANDIDATES", (str(tiny), str(base)))
    assert asr._find_whisper_model() == tiny

    monkeypatch.setenv("SKYDIVE_WHISPER_MODEL", str(base))
    assert asr._find_whisper_model() == base


@pytest.mark.parametrize(
    "bad_url",
    [
        "https://api.example.com/inference",
        "http://192.168.1.42:8178/inference",
        "http://0.0.0.0:8178/inference",
        "http://127.0.0.1@evil.example/inference",
        "ftp://127.0.0.1:8178/inference",
    ],
)
def test_asr_whisper_server_rejects_non_localhost_urls(
    bad_url: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from skydive_lite import asr

    wav = tmp_path / "voice.wav"
    wav.write_bytes(b"RIFF1234")
    called = False

    def fail_post(*args: object, **kwargs: object) -> object:
        nonlocal called
        called = True
        raise AssertionError("httpx.post must never be called for non-localhost URLs")

    monkeypatch.setenv("SKYDIVE_WHISPER_SERVER_URL", bad_url)
    monkeypatch.setattr(asr.httpx, "post", fail_post)

    with pytest.raises(ValueError, match="localhost"):
        asr.validate_whisper_server_url(bad_url)
    with pytest.raises(ValueError, match="localhost"):
        asr.transcribe_wav(wav, backend="auto")
    with pytest.raises(ValueError, match="localhost"):
        asr.transcribe_wav(wav, backend="whisper_server")
    assert called is False

    status = asr.asr_status()
    assert status["ok"] is False
    assert "localhost" in status["note"]


def test_asr_whisper_server_localhost_http_and_parakeet_mlx(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from skydive_lite import asr

    for good_url in (
        "http://127.0.0.1:8178/inference",
        "http://localhost:8178/inference",
        "http://[::1]:8178/inference",
    ):
        assert asr.validate_whisper_server_url(good_url) == good_url

    wav = tmp_path / "r9.wav"
    wav.write_bytes(b"RIFF5678")

    class _FakeResp:
        status_code = 200
        text = '{"text":"In Calculator compute 256 times 64"}'

        def json(self) -> dict[str, str]:
            return {"text": " In Calculator compute 256 times 64\n"}

    posted: list[str] = []

    def fake_post(url: str, **kwargs: object) -> _FakeResp:
        posted.append(url)
        assert "files" in kwargs
        return _FakeResp()

    monkeypatch.setenv("SKYDIVE_WHISPER_SERVER_URL", "http://127.0.0.1:8178/inference")
    monkeypatch.setattr(asr.httpx, "post", fake_post)
    tr = asr.transcribe_wav(wav, backend="auto")
    assert tr.backend == "whisper_server"
    assert tr.error is None
    assert tr.text == "In Calculator compute 256 times 64"
    assert posted == ["http://127.0.0.1:8178/inference"]
    assert asr.asr_status()["backend"] == "whisper_server"

    # Test parakeet-mlx path
    monkeypatch.delenv("SKYDIVE_WHISPER_SERVER_URL", raising=False)
    monkeypatch.setattr(asr, "_find_parakeet_bin", lambda: "/opt/homebrew/bin/parakeet-mlx")

    class _FakeParakeetProc:
        returncode = 0
        stdout = ""
        stderr = ""

    def fake_parakeet_run(cmd: list[str], **_: object) -> _FakeParakeetProc:
        out_dir = Path(cmd[cmd.index("--output-dir") + 1])
        (out_dir / f"{wav.stem}.txt").write_text("Open Calculator and compute 256 times 64\n")
        return _FakeParakeetProc()

    monkeypatch.setattr(asr.subprocess, "run", fake_parakeet_run)
    ptr = asr.transcribe_wav(wav, backend="parakeet_mlx")
    assert ptr.backend == "parakeet_mlx"
    assert ptr.error is None
    assert "256 times 64" in ptr.text


# ------------------------------------------------------- R4 / R7 / R9 hardening
def test_r4_r7_r9_prompts_and_r9_wav_phrase_stamp(tmp_path: Path) -> None:
    from bench.real_apps import R9_PHRASE, R9_WAV_NAME, _build_r9_prompt

    # R4 & R7 instruct single-step Status dropdown wait so <select> popup opens before Pending
    assert "Status dropdown" in REAL_TASKS["R4"].prompt
    assert "Pending" in REAL_TASKS["R4"].prompt
    assert "#1042" in REAL_TASKS["R4"].prompt
    assert "Approve Invoice" in REAL_TASKS["R4"].prompt

    assert "Status dropdown" in REAL_TASKS["R7"].prompt
    assert 'FOCUS "Calculator"' in REAL_TASKS["R7"].prompt
    assert 'FOCUS "TextEdit"' in REAL_TASKS["R7"].prompt
    assert "do NOT click Clear or Delete" in REAL_TASKS["R7"].prompt
    assert "1850*0.1=" in REAL_TASKS["R7"].prompt
    assert "cmd+s" in REAL_TASKS["R7"].prompt

    # R9 voice phrase and constructed prompt both guard against double-equals
    assert "never press equals twice" in R9_PHRASE.lower()
    assert "never press equals twice" in REAL_TASKS["R9"].prompt.lower()
    built = _build_r9_prompt("In Calculator compute 256 times 64.")
    assert "256 times 64" in built
    assert "never press equals twice" in built.lower()
    assert "cmd+c" in built.lower()
    assert _build_r9_prompt("") == REAL_TASKS["R9"].prompt

    # ensure_r9_wav writes phrase stamp and regenerates stale WAV when stamp mismatches
    wav = ensure_r9_wav(tmp_path)
    stamp = tmp_path / f"{R9_WAV_NAME}.phrase"
    assert wav.is_file() and stamp.is_file()
    assert stamp.read_text(encoding="utf-8") == R9_PHRASE

    stamp.write_text("stale old phrase", encoding="utf-8")
    wav.write_bytes(b"0" * 64)
    regenerated = ensure_r9_wav(tmp_path)
    assert regenerated == wav
    assert stamp.read_text(encoding="utf-8") == R9_PHRASE
    with wave.open(str(regenerated), "rb") as wf:
        assert wf.getframerate() == 16000


def test_r7_live_setup_preclears_calculator_and_preserves_safety_gate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from bench import real_apps
    from skydive_lite.safety import VERDICT_CONFIRM, SafetyContext, SafetyGate

    cleared: list[dict[str, object]] = []
    cmds: list[list[str]] = []

    class _FakeBridge:
        events: list[dict[str, object]] = []

        async def snapshot(self) -> dict[str, object]:
            return real_apps._mock_frame(REAL_TASKS["R7"])

        async def exec_action(
            self, action: dict[str, object], **kwargs: object
        ) -> dict[str, object]:
            cleared.append({"action": action, "kwargs": kwargs})
            return {"type": "ack", "ok": True, "dry_run": False}

    async def fast_sleep(_: float) -> None:
        return None

    def fake_run_cmd(cmd: list[str], **_: object) -> str:
        cmds.append(cmd)
        return ""

    monkeypatch.setattr(real_apps, "_run_cmd", fake_run_cmd)
    monkeypatch.setattr(real_apps.asyncio, "sleep", fast_sleep)

    with RealWebFixtureServer() as srv, httpx.Client(base_url=srv.base_url) as client:
        out_path = tmp_path / "r7_live_sim.jsonl"
        out_path.write_text("", encoding="utf-8")
        bridge = _FakeBridge()
        planner = real_apps._RealAppScriptedPlanner("R7")
        asyncio.run(
            real_apps._run_single_task(
                task=REAL_TASKS["R7"],
                trial=0,
                config="r7-setup-check",
                run_id="r7-setup",
                path=out_path,
                dry_run=False,
                live=True,
                bridge=bridge,
                planner=planner,
                fanout="1",
                hud=False,
                on_event=None,
                sandbox_root=tmp_path,
                web_server=srv,
                web_client=client,
                dry_state=None,
            )
        )

    # First two actions sent by R7 live setup must be PRESS c twice on Calculator
    calc_clears = [
        c for c in cleared
        if c["action"] == {"op": "PRESS", "key": "c"}
        and c["kwargs"].get("allow_apps") == ["Calculator"]
    ]
    assert len(calc_clears) == 2
    assert any(cmd[:3] == ["open", "-a", "TextEdit"] for cmd in cmds)
    assert any(cmd[:3] == ["open", "-a", "Safari"] for cmd in cmds)

    # SafetyGate MUST still require confirmation if planner tries to click Calculator Delete
    calc_ctx = SafetyContext(
        app="Calculator",
        ax=[{"id": 5, "role": "AXButton", "title": "Delete"}],
    )
    dec = asyncio.run(SafetyGate().check(Action(op="CLICK_AX", id=5), calc_ctx))
    assert dec.tier == 1
    assert dec.verdict == VERDICT_CONFIRM


def test_r4_r7_prompts_include_axmenuitem_pending_guidance() -> None:
    for tid in ("R4", "R7"):
        prompt = REAL_TASKS[tid].prompt
        assert "AXPopUpButton" in prompt
        assert "AXMenuItem" in prompt
        assert "do NOT click Status filter again" in prompt


def test_run_real_bench_restarts_dead_live_bridge_between_trials(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Trial 0 crash stays honestly recorded as error; trial 1 restarts bridge & succeeds."""
    from bench import real_apps
    from skydive_lite import planner as planner_mod

    started_bridges: list[_FakeLiveBridge] = []
    closed_bridges: list[int] = []

    class _FakeLiveBridge:
        def __init__(self, **_: object) -> None:
            self.idx = len(started_bridges)
            self.alive = True
            self.events: list[dict[str, object]] = []
            started_bridges.append(self)

        async def start(self) -> _FakeLiveBridge:
            return self

        async def close(self) -> None:
            self.alive = False
            closed_bridges.append(self.idx)

        def is_alive(self) -> bool:
            return self.alive

        async def snapshot(self) -> dict[str, object]:
            if self.idx == 0:
                self.alive = False
                raise ConnectionResetError("Connection lost")
            frame = real_apps._mock_frame(REAL_TASKS["R10"])
            self.events.append(frame)
            return frame

        async def ax_snapshot(self) -> dict[str, object]:
            return await self.snapshot()

        async def exec_action(
            self, action: dict[str, object], **_: object
        ) -> dict[str, object]:
            if not self.alive:
                raise BrokenPipeError("[Errno 32] Broken pipe")
            return {"type": "ack", "ok": True, "dry_run": False}

    class _FakeLivePlanner(real_apps._RealAppScriptedPlanner):
        def __init__(self, **_: object) -> None:
            super().__init__("R10", prune_ax=True)

    async def fast_sleep(_: float) -> None:
        return None

    monkeypatch.setattr(real_apps.sys, "platform", "darwin")
    monkeypatch.setattr(real_apps, "BridgeClient", _FakeLiveBridge)
    monkeypatch.setattr(planner_mod, "Planner", _FakeLivePlanner)
    monkeypatch.setattr(real_apps, "_run_cmd", lambda *args, **kwargs: "")
    monkeypatch.setattr(real_apps.asyncio, "sleep", fast_sleep)

    # Also verify _is_live_bridge_unhealthy directly on both dead bridge & error strings
    assert real_apps._is_live_bridge_unhealthy(None) is True
    assert real_apps._is_live_bridge_unhealthy(object(), "BrokenPipeError: Broken pipe") is True
    assert real_apps._is_live_bridge_unhealthy(object(), "bridge_eof: rc=139") is True
    assert real_apps._is_live_bridge_unhealthy(object(), None) is False

    res = asyncio.run(
        run_real_bench(
            tasks=["R10"],
            trials=2,
            config="live-bridge-isolation",
            dry_run=False,
            live=True,
            out_dir=tmp_path / "out",
            sandbox_dir=tmp_path / "sandbox",
        )
    )

    rows = res["task_results"]
    assert len(rows) == 2

    # Trial 0 MUST remain honestly recorded as failed (never silently retried!)
    assert rows[0]["trial"] == 0
    assert rows[0]["passed"] is False
    assert rows[0]["status"] == "error"
    assert "Connection lost" in str(rows[0]["error"])

    # Trial 1 MUST have received a freshly restarted bridge and passed without BrokenPipeError
    assert rows[1]["trial"] == 1
    assert rows[1]["passed"] is True
    assert rows[1]["status"] == "done"
    assert rows[1]["error"] is None

    # Exactly 2 BridgeClient instances started (initial + 1 restart), both closed cleanly
    assert len(started_bridges) == 2
    assert closed_bridges == [0, 1]
    assert res["summary"]["live-bridge-isolation"]["n"] == 2
    assert res["summary"]["live-bridge-isolation"]["success_pct"] == 50.0


