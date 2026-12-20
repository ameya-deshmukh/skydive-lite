"""Tests for the native macOS bridge binary, Unix-socket client, mock bridge, and CLI doctor."""

import asyncio
import base64
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest

from skydive_lite.bridge_client import BridgeClient, MockBridgeClient, bridge_binary
from skydive_lite.cli import main as cli_main

BINARY = bridge_binary()
REQUIRES_MACOS_BRIDGE = pytest.mark.skipif(
    sys.platform != "darwin" or not BINARY.exists(),
    reason="requires compiled macOS bridge",
)
REQUIRED_DOCTOR_KEYS = {
    "screen_recording_ok",
    "accessibility_ok",
    "display_width",
    "display_height",
    "scale",
}


# --- binary + --doctor ---


@REQUIRES_MACOS_BRIDGE
def test_bridge_binary_exists_and_executable():
    assert BINARY.exists(), f"missing bridge binary at {BINARY}"
    assert os.access(BINARY, os.X_OK), f"bridge binary is not executable: {BINARY}"


@REQUIRES_MACOS_BRIDGE
def test_bridge_doctor_cli_outputs_valid_json():
    proc = subprocess.run(
        [str(BINARY), "--doctor"], capture_output=True, text=True, timeout=10, check=False
    )
    assert proc.returncode == 0, proc.stderr
    data = json.loads(proc.stdout)
    assert REQUIRED_DOCTOR_KEYS <= set(data)
    assert isinstance(data["screen_recording_ok"], bool)
    assert isinstance(data["accessibility_ok"], bool)
    assert isinstance(data["display_width"], int) and data["display_width"] > 0
    assert isinstance(data["display_height"], int) and data["display_height"] > 0
    assert isinstance(data["scale"], (int, float)) and data["scale"] > 0


# --- real Unix-socket bridge round trips ---


@REQUIRES_MACOS_BRIDGE
def test_socket_handshake_and_doctor():
    async def run():
        async with BridgeClient(dry_run=True) as client:
            resp = await client.doctor()
            assert resp["type"] == "doctor"
            assert REQUIRED_DOCTOR_KEYS <= set(resp)
            assert resp["dry_run"] is True

    asyncio.run(run())


@REQUIRES_MACOS_BRIDGE
def test_socket_dry_run_exec_ack_roundtrip():
    async def run():
        async with BridgeClient(dry_run=True) as client:
            resp = await client.exec_action(
                {"op": "CLICK_XY", "x": 500, "y": 500}, cmd_id="dry-1"
            )
            assert resp["type"] == "ack"
            assert resp["cmd_id"] == "dry-1"
            assert resp["dry_run"] is True
            assert resp["ok"] is True
            # A second command on the same connection still round-trips.
            resp2 = await client.exec_action({"op": "TYPE", "text": "hello"}, cmd_id="dry-2")
            assert resp2["cmd_id"] == "dry-2"
            assert resp2["ok"] is True

    asyncio.run(run())


@REQUIRES_MACOS_BRIDGE
def test_socket_exec_defaults_to_dry_run():
    async def run():
        async with BridgeClient() as client:
            # Even if the client flag says live, an explicit dry_run=True must not dispatch.
            resp = await client.exec_action(
                {"op": "CLICK_XY", "x": 10, "y": 10}, cmd_id="d", dry_run=True
            )
            assert resp["dry_run"] is True
            assert resp["ok"] is True

    asyncio.run(run())


@REQUIRES_MACOS_BRIDGE
def test_socket_live_exec_enforces_allowlist():
    async def run():
        async with BridgeClient(dry_run=True) as client:
            # Nonexistent allowlist entry guarantees rejection before any OS event is posted.
            resp = await client.exec_action(
                {"op": "CLICK_XY", "x": 500, "y": 500},
                cmd_id="live-deny",
                allow_apps=["__definitely_not_the_frontmost_app__"],
                dry_run=False,
            )
            assert resp["type"] == "ack"
            assert resp["dry_run"] is False
            assert resp["ok"] is False
            assert resp["detail"].startswith("app_not_allowed")

    asyncio.run(run())


@REQUIRES_MACOS_BRIDGE
def test_socket_snapshot_returns_frame_or_explicit_error():
    async def run():
        async with BridgeClient(dry_run=True) as client:
            resp = await client.snapshot(timeout=10.0)
            if resp["type"] == "error":
                assert resp["code"] in {
                    "screen_recording_denied",
                    "capture_not_ready",
                    "capture_init_failed",
                    "snapshot_failed",
                }
            else:
                assert resp["type"] == "frame"
                assert resp["width"] <= 1280
                assert resp["height"] <= 800
                assert isinstance(resp["redacted_count"], int)
                assert isinstance(resp["ax"], list)
                assert len(resp["ax"]) <= 120
                jpeg = base64.b64decode(resp["jpeg_b64"])
                assert jpeg[:2] == b"\xff\xd8"
                for el in resp["ax"]:
                    assert set(el) >= {"id", "role", "title"}
                    if "box" in el:
                        x1, y1, x2, y2 = el["box"]
                        assert 0 <= x1 <= x2 <= 1000
                        assert 0 <= y1 <= y2 <= 1000

    asyncio.run(run())


@REQUIRES_MACOS_BRIDGE
def test_socket_unknown_command_returns_error():
    async def run():
        async with BridgeClient(dry_run=True) as client:
            resp = await client.request(
                {"type": "bogus"}, lambda e: e.get("type") == "error"
            )
            assert resp["code"] == "unknown_type"

    asyncio.run(run())


# --- MockBridgeClient ---


def test_mock_doctor_and_dry_run_ack():
    async def run():
        async with MockBridgeClient(dry_run=True) as mock:
            doc = await mock.doctor()
            assert doc["type"] == "doctor"
            assert doc["screen_recording_ok"] is True
            ack = await mock.exec_action({"op": "CLICK_XY", "x": 1, "y": 2}, cmd_id="m1")
            assert ack["type"] == "ack"
            assert ack["cmd_id"] == "m1"
            assert ack["dry_run"] is True
            assert ack["ok"] is True

    asyncio.run(run())


def test_mock_frame_event():
    async def run():
        mock = await MockBridgeClient().start()
        sent = mock.inject_frame(seq=7, redacted_count=1)
        assert sent["seq"] == 7
        event = await mock.next_event()
        assert event["type"] == "frame"
        assert event["seq"] == 7
        assert event["redacted_count"] == 1
        assert event["ax"] == []

    asyncio.run(run())


def test_mock_halt_event_blocks_further_exec():
    async def run():
        mock = await MockBridgeClient().start()
        halt = mock.inject_halt(ts_ns=123)
        assert halt == {"type": "halt", "reason": "esc_esc", "ts_ns": 123}
        event = await mock.next_event()
        assert event["type"] == "halt"
        assert event["reason"] == "esc_esc"
        ack = await mock.exec_action({"op": "WAIT", "ms": 100}, cmd_id="after-halt")
        assert ack["ok"] is False
        assert ack["detail"] == "halted"

    asyncio.run(run())


def test_mock_live_allowlist():
    async def run():
        mock = await MockBridgeClient().start()
        ok = await mock.exec_action(
            {"op": "CLICK_XY", "x": 1, "y": 1},
            allow_apps=["FixtureApp"],
            dry_run=False,
        )
        assert ok["ok"] is True
        denied = await mock.exec_action(
            {"op": "CLICK_XY", "x": 1, "y": 1},
            allow_apps=["OtherApp"],
            dry_run=False,
        )
        assert denied["ok"] is False
        assert denied["detail"].startswith("app_not_allowed")

    asyncio.run(run())


# --- CLI ---


@REQUIRES_MACOS_BRIDGE
def test_cli_doctor_exits_zero_with_json(capsys):
    code = cli_main(["doctor"])
    out = capsys.readouterr().out
    assert code == 0
    data = json.loads(out)
    assert data["ok"] is True
    assert REQUIRED_DOCTOR_KEYS <= set(data)


def test_cli_doctor_missing_binary(tmp_path, capsys):
    code = cli_main(["doctor", "--binary", str(tmp_path / "nope")])
    data = json.loads(capsys.readouterr().out)
    assert code == 1
    assert data["ok"] is False
    assert data["error"] == "bridge_binary_missing"


def test_repo_layout_has_native_bridge_source():
    src = Path(BINARY).with_suffix(".swift")
    assert src.exists()
    assert "dry_run" in src.read_text()


@pytest.mark.parametrize("op", ["CLICK_XY", "TYPE", "PRESS", "HOTKEY", "SCROLL", "WAIT"])
def test_mock_accepts_all_dry_run_ops(op):
    async def run():
        mock = await MockBridgeClient().start()
        ack = await mock.exec_action({"op": op, "cmd_id": "x"}, cmd_id="x")
        assert ack["type"] == "ack"
        assert ack["dry_run"] is True

    asyncio.run(run())


def test_unix_socket_large_frame_over_200kib_and_capture_not_ready_retry():
    """Regression: 64 KiB StreamReader limit previously killed _read_loop on real JPEG frames."""
    with tempfile.TemporaryDirectory(dir="/tmp", prefix="skydive-") as td:
        sock_path = Path(td) / "large.sock"
        big_b64 = "A" * (240 * 1024)  # >240 KiB payload (well past asyncio's 64 KiB default)
        calls = 0

        async def handle(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
            nonlocal calls
            try:
                while line := await reader.readline():
                    cmd = json.loads(line.decode())
                    if cmd.get("type") == "snapshot":
                        calls += 1
                        if calls == 1:
                            resp = {"type": "error", "code": "capture_not_ready",
                                    "detail": "capture stream not initialized"}
                        else:
                            resp = {"type": "frame", "seq": 1, "width": 1280, "height": 800,
                                    "app": "Python", "bundle_id": "org.python.python",
                                    "modal_open": False, "redacted_count": 0,
                                    "jpeg_b64": big_b64, "ax": []}
                        writer.write(json.dumps(resp).encode() + b"\n")
                        await writer.drain()
            finally:
                writer.close()

        async def run():
            server = await asyncio.start_unix_server(handle, path=str(sock_path))
            try:
                async with BridgeClient(socket_path=sock_path, dry_run=True) as client:
                    frame = await client.snapshot(timeout=3.0)
                    assert frame["type"] == "frame"
                    assert len(frame["jpeg_b64"]) == len(big_b64)
                    assert calls == 2
            finally:
                server.close()
                await server.wait_closed()

        asyncio.run(run())


def test_unix_socket_snapshot_drains_stale_frames_preserves_halt():
    """Regression: background SCStream frames in _queue must not be returned as a fresh snapshot."""
    with tempfile.TemporaryDirectory(dir="/tmp", prefix="skydive-") as td:
        sock_path = Path(td) / "stale.sock"
        stale_sent = asyncio.Event()

        async def handle(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
            try:
                # Push 3 stale pre-flash frames + 1 halt event BEFORE any snapshot request arrives.
                for seq in (1, 2, 3):
                    stale = {"type": "frame", "seq": seq, "app": "python", "ax": []}
                    writer.write(json.dumps(stale).encode() + b"\n")
                writer.write(json.dumps({"type": "halt", "reason": "esc_esc", "ts_ns": 99}).encode()
                             + b"\n")
                await writer.drain()
                stale_sent.set()
                while line := await reader.readline():
                    cmd = json.loads(line.decode())
                    if cmd.get("type") == "snapshot":
                        fresh = {
                            "type": "frame", "seq": 4, "app": "python",
                            "ax": [{"id": 99, "role": "AXButton", "title": "TARGET",
                                    "box": [400, 300, 520, 360]}],
                        }
                        writer.write(json.dumps(fresh).encode() + b"\n")
                        await writer.drain()
            finally:
                writer.close()

        async def run():
            server = await asyncio.start_unix_server(handle, path=str(sock_path))
            try:
                async with BridgeClient(socket_path=sock_path, dry_run=True) as client:
                    await stale_sent.wait()
                    # Wait until _read_loop has buffered all 4 pre-existing events.
                    for _ in range(50):
                        if len(client.events) >= 4:
                            break
                        await asyncio.sleep(0.01)
                    assert len(client.events) >= 4
                    frame = await client.snapshot(timeout=3.0)
                    assert frame["type"] == "frame"
                    assert frame["seq"] == 4
                    assert frame["ax"][0]["title"] == "TARGET"
                    # The buffered halt event MUST NOT be dropped by snapshot()!
                    ev = await client.next_event(timeout=1.0)
                    assert ev == {"type": "halt", "reason": "esc_esc", "ts_ns": 99}
            finally:
                server.close()
                await server.wait_closed()

        asyncio.run(run())


def test_ensure_bridge_binary_autocompiles_caches_and_validates_swiftc(
    tmp_path, monkeypatch, capsys
):
    from skydive_lite import bridge_client as bc

    fake_src = tmp_path / "macos_bridge.swift"
    fake_src.write_text("// fake swift bridge\n", encoding="utf-8")
    missing_repo_bin = tmp_path / "nonexistent_bin"
    cache_dir = tmp_path / "cache"

    monkeypatch.delenv("SKYDIVE_BRIDGE", raising=False)
    monkeypatch.setattr(bc, "DEFAULT_BINARY", missing_repo_bin)
    monkeypatch.setattr(bc, "DEFAULT_SOURCE", fake_src)
    monkeypatch.setattr(bc.sys, "platform", "darwin")
    monkeypatch.setattr(bc.shutil, "which", lambda name: "/usr/bin/swiftc")

    compile_calls: list[list[str]] = []

    def fake_run(cmd, capture_output=True, text=True, check=False):
        compile_calls.append(cmd)
        out_path = Path(cmd[cmd.index("-o") + 1])
        out_path.write_bytes(b"#!/bin/sh\necho ok\n")
        return type("Proc", (), {"returncode": 0, "stdout": "", "stderr": ""})()

    monkeypatch.setattr(bc.subprocess, "run", fake_run)

    # First call compiles atomically into content-addressed cache & logs 1 line to stderr.
    built = bc.ensure_bridge_binary(cache_dir=cache_dir)
    assert built.parent == cache_dir
    assert built.name.startswith("macos_bridge-")
    assert built.exists() and len(compile_calls) == 1
    assert "compiling native macOS bridge" in capsys.readouterr().err

    # Second call hits cache with zero swiftc invocations.
    again = bc.ensure_bridge_binary(cache_dir=cache_dir)
    assert again == built and len(compile_calls) == 1

    # Missing swiftc on macOS raises actionable Xcode CLT message.
    monkeypatch.setattr(bc.shutil, "which", lambda name: None)
    with pytest.raises(RuntimeError, match="xcode-select --install"):
        bc.ensure_bridge_binary(cache_dir=tmp_path / "empty_cache")


def test_locate_bridge_source_falls_back_to_wheel_package_resource(tmp_path, monkeypatch):
    from skydive_lite import bridge_client as bc

    bundled = tmp_path / "bundled_bridge.swift"
    bundled.write_text("// wheel bundled swift\n", encoding="utf-8")

    class _FakeRes:
        def joinpath(self, rel: str):
            assert rel == "_native/macos_bridge.swift"
            return bundled

    monkeypatch.setattr(bc, "DEFAULT_SOURCE", tmp_path / "missing.swift")
    monkeypatch.setattr(bc.importlib_resources, "files", lambda pkg: _FakeRes())
    assert bc.locate_bridge_source() == bundled
    data, on_disk = bc._read_bridge_source()
    assert data == b"// wheel bundled swift\n" and on_disk is None


def test_unix_socket_hud_flags_and_hud_banner_serialization():
    """Verify hud/hud_label on exec and non-blocking hud_banner over real short /tmp socket."""
    with tempfile.TemporaryDirectory(dir="/tmp", prefix="skydive-") as td:
        sock_path = Path(td) / "hud.sock"
        received: list[dict[str, object]] = []
        banner_seen = asyncio.Event()

        async def handle(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
            try:
                while line := await reader.readline():
                    cmd = json.loads(line.decode())
                    received.append(cmd)
                    if cmd.get("type") == "exec":
                        ack = {
                            "type": "ack", "cmd_id": cmd["cmd_id"],
                            "dry_run": cmd["dry_run"], "ok": True, "detail": "dry_run",
                        }
                        writer.write(json.dumps(ack).encode() + b"\n")
                        await writer.drain()
                    elif cmd.get("type") == "hud_banner":
                        banner_seen.set()
            finally:
                writer.close()

        async def run():
            server = await asyncio.start_unix_server(handle, path=str(sock_path))
            try:
                async with BridgeClient(
                    socket_path=sock_path, dry_run=True, hud=True
                ) as client:
                    ack = await client.exec_action(
                        {"op": "CLICK_AX", "id": 4},
                        cmd_id="h1",
                        hud_label="DRY-RUN · CLICK_AX #4",
                    )
                    assert ack["ok"] is True
                    await client.hud_banner("TIER-1 BLOCK", style="block", duration_ms=1200)
                    await asyncio.wait_for(banner_seen.wait(), timeout=2.0)
            finally:
                server.close()
                await server.wait_closed()

        asyncio.run(run())
        assert received[0]["type"] == "exec"
        assert received[0]["hud"] is True
        assert received[0]["hud_label"] == "DRY-RUN · CLICK_AX #4"
        assert received[1] == {
            "type": "hud_banner", "text": "TIER-1 BLOCK",
            "style": "block", "duration_ms": 1200,
        }


def test_mock_bridge_records_hud_and_hud_banner():
    async def run():
        mock = await MockBridgeClient(dry_run=True, hud=True).start()
        await mock.exec_action({"op": "CLICK_AX", "id": 2}, cmd_id="m2", hud_label="DRY · #2")
        await mock.hud_banner("ESC-ESC HALTED", style="halt", duration_ms=1000)
        assert mock.sent[0]["hud"] is True
        assert mock.sent[0]["hud_label"] == "DRY · #2"
        assert mock.events[-1] == {
            "type": "hud_banner", "text": "ESC-ESC HALTED",
            "style": "halt", "duration_ms": 1000,
        }

    asyncio.run(run())
