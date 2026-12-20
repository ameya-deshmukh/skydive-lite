"""Async Unix-socket client for ``native/macos_bridge`` plus a deterministic mock."""

from __future__ import annotations

import asyncio
import hashlib
import importlib.resources as importlib_resources
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import uuid
from collections import deque
from collections.abc import Callable
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_BINARY = REPO_ROOT / "native" / "macos_bridge"
DEFAULT_SOURCE = REPO_ROOT / "native" / "macos_bridge.swift"
BRIDGE_CACHE_DIR = Path.home() / ".cache" / "skydive-lite"


def bridge_binary() -> Path:
    """Resolve the bridge binary path (``SKYDIVE_BRIDGE`` overrides the default)."""
    override = os.environ.get("SKYDIVE_BRIDGE")
    return Path(override) if override else DEFAULT_BINARY


def _read_bridge_source() -> tuple[bytes, Path | None]:
    """Return ``(swift_bytes, on_disk_path_or_none)`` from repo or wheel bundle."""
    if DEFAULT_SOURCE.is_file():
        return DEFAULT_SOURCE.read_bytes(), DEFAULT_SOURCE
    try:
        res = importlib_resources.files("skydive_lite").joinpath("_native/macos_bridge.swift")
        if res.is_file():
            return res.read_bytes(), None
    except (FileNotFoundError, ModuleNotFoundError, TypeError):
        pass
    return b"", None


def locate_bridge_source() -> Path | None:
    """Return on-disk path to ``macos_bridge.swift`` if available (repo or extracted package)."""
    if DEFAULT_SOURCE.is_file():
        return DEFAULT_SOURCE
    try:
        res = importlib_resources.files("skydive_lite").joinpath("_native/macos_bridge.swift")
        if res.is_file():
            return Path(str(res))
    except (FileNotFoundError, ModuleNotFoundError, TypeError):
        pass
    return None


def _is_executable(path: Path) -> bool:
    return path.is_file() and os.access(path, os.X_OK)


def ensure_bridge_binary(
    binary: Path | None = None,
    *,
    cache_dir: Path | None = None,
) -> Path:
    """Return a ready native bridge executable, auto-compiling from bundled Swift on macOS.

    Resolution order:
    1. Explicit ``binary`` argument (returned directly if provided).
    2. ``SKYDIVE_BRIDGE`` environment variable.
    3. Repo-local ``native/macos_bridge`` if already compiled and executable.
    4. Content-addressed cache ``~/.cache/skydive-lite/macos_bridge-<sha256[:12]>``,
       auto-compiled atomically via ``swiftc -O`` on macOS when missing.
    """
    if binary is not None:
        return Path(binary)
    override = os.environ.get("SKYDIVE_BRIDGE")
    if override:
        return Path(override)
    if _is_executable(DEFAULT_BINARY):
        return DEFAULT_BINARY

    src_bytes, src_path = _read_bridge_source()
    if not src_bytes:
        return DEFAULT_BINARY
    digest = hashlib.sha256(src_bytes).hexdigest()[:12]
    target_dir = cache_dir or BRIDGE_CACHE_DIR
    cached = target_dir / f"macos_bridge-{digest}"
    if _is_executable(cached):
        return cached
    if sys.platform != "darwin":
        return DEFAULT_BINARY

    swiftc = shutil.which("swiftc")
    if not swiftc:
        raise RuntimeError(
            "swiftc not found; install Apple Xcode Command Line Tools with "
            "`xcode-select --install` to auto-compile the native macOS bridge."
        )
    target_dir.mkdir(parents=True, exist_ok=True)
    tmp_bin = target_dir / f".macos_bridge-{digest}.{os.getpid()}.tmp"
    tmp_src: Path | None = None
    try:
        compile_src = src_path
        if compile_src is None:
            tmp_src = target_dir / f".macos_bridge-{digest}.{os.getpid()}.swift"
            tmp_src.write_bytes(src_bytes)
            compile_src = tmp_src
        print(
            f"[skydive-lite] compiling native macOS bridge ({cached.name}) via swiftc -O...",
            file=sys.stderr,
            flush=True,
        )
        proc = subprocess.run(
            [swiftc, "-O", str(compile_src), "-o", str(tmp_bin)],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0:
            detail = (proc.stderr or proc.stdout).strip()
            raise RuntimeError(f"swiftc failed (exit {proc.returncode}): {detail}")
        os.chmod(tmp_bin, 0o755)
        os.replace(tmp_bin, cached)
    finally:
        for leftover in (tmp_bin, tmp_src):
            if leftover is not None and leftover.exists():
                leftover.unlink(missing_ok=True)
    return cached


async def run_bridge_doctor(
    binary: Path | None = None, timeout: float = 5.0
) -> dict[str, Any]:
    """Run ``macos_bridge --doctor`` and return its parsed JSON report."""
    bin_path = ensure_bridge_binary(binary)
    proc = await asyncio.create_subprocess_exec(
        str(bin_path),
        "--doctor",
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    try:
        stdout, stderr = await asyncio.wait_for(proc.communicate(), timeout=timeout)
    except TimeoutError:
        proc.kill()
        await proc.wait()
        raise
    if proc.returncode != 0:
        msg = stderr.decode(errors="replace").strip()
        raise RuntimeError(f"bridge --doctor exited {proc.returncode}: {msg}")
    report: dict[str, Any] = json.loads(stdout.decode())
    return report


class _EventBus:
    """Broadcast subscription helpers shared by real and mock bridge clients."""

    def subscribe(self) -> asyncio.Queue[dict[str, Any]]:
        q: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
        self._subscribers.append(q)
        return q

    def unsubscribe(self, q: asyncio.Queue[dict[str, Any]]) -> None:
        if q in self._subscribers:
            self._subscribers.remove(q)

    def _broadcast(self, event: dict[str, Any]) -> None:
        for q in list(self._subscribers):
            q.put_nowait(event)


class BridgeClient(_EventBus):
    """Async NDJSON client that connects to (or spawns) ``native/macos_bridge``."""

    def __init__(
        self,
        socket_path: str | Path | None = None,
        binary: Path | None = None,
        dry_run: bool = True,
        start_timeout: float = 5.0,
        hud: bool = False,
    ) -> None:
        self._explicit_binary = binary
        self.binary = binary or bridge_binary()
        self.socket_path = Path(socket_path) if socket_path is not None else None
        self.dry_run, self.start_timeout = dry_run, start_timeout
        self.hud = bool(hud)
        self.events: deque[dict[str, Any]] = deque(maxlen=250)
        self._proc: asyncio.subprocess.Process | None = None
        self._reader: asyncio.StreamReader | None = None
        self._writer: asyncio.StreamWriter | None = None
        self._read_task: asyncio.Task[None] | None = None
        self._stderr_task: asyncio.Task[None] | None = None
        self._stderr_lines: deque[str] = deque(maxlen=40)
        self._queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
        self._subscribers: list[asyncio.Queue[dict[str, Any]]] = []
        self._tmpdir: tempfile.TemporaryDirectory[str] | None = None
        self._closed = False
        self._eof_seen = False

    def is_alive(self) -> bool:
        """Return True while the bridge transport and subprocess (if owned) are alive."""
        return (
            not self._closed
            and not self._eof_seen
            and self._writer is not None
            and not self._writer.is_closing()
            and (self._proc is None or self._proc.returncode is None)
        )

    def last_stderr(self, max_lines: int = 10) -> str:
        """Return the tail of recent bridge stderr lines from the bounded ring buffer."""
        if not self._stderr_lines or max_lines <= 0:
            return ""
        return "\n".join(list(self._stderr_lines)[-max_lines:])

    def _diag_suffix(self) -> str:
        """Format process returncode and stderr tail for crash/disconnect diagnostics."""
        parts: list[str] = []
        if self._proc is not None and self._proc.returncode is not None:
            parts.append(f"returncode={self._proc.returncode}")
        stderr_tail = self.last_stderr()
        if stderr_tail:
            parts.append(f"stderr={stderr_tail!r}")
        return f" ({', '.join(parts)})" if parts else ""

    async def start(self) -> BridgeClient:
        if self.socket_path is None:
            self._tmpdir = tempfile.TemporaryDirectory(prefix="skydive-bridge-")
            self.socket_path = Path(self._tmpdir.name) / "bridge.sock"
        spawned = False
        if self.socket_path.exists():
            try:
                await self._connect()
            except OSError:
                await self._spawn()
                spawned = True
        else:
            await self._spawn()
            spawned = True
        if spawned:
            await self._connect()
        self._read_task = asyncio.create_task(self._read_loop())
        return self

    async def _spawn(self) -> None:
        bin_path = ensure_bridge_binary(self._explicit_binary)
        self.binary = bin_path
        args = [str(bin_path), "--socket", str(self.socket_path)]
        if self.hud:
            args.append("--hud")
        self._proc = await asyncio.create_subprocess_exec(
            *args,
            stdout=asyncio.subprocess.DEVNULL,
            stderr=asyncio.subprocess.PIPE,
        )
        if self._proc.stderr is not None:
            self._stderr_task = asyncio.create_task(self._stderr_loop())

    async def _stderr_loop(self) -> None:
        if self._proc is None or self._proc.stderr is None:
            return
        stream = self._proc.stderr
        try:
            while True:
                line = await stream.readline()
                if not line:
                    break
                text = line.decode("utf-8", errors="replace").rstrip("\r\n")
                if text:
                    self._stderr_lines.append(text)
        except asyncio.CancelledError:
            pass
        except Exception:  # noqa: BLE001 - best-effort diagnostic drain
            pass

    async def _flush_proc_diagnostics(self) -> None:
        """Briefly allow exit code and final stderr lines to land after disconnect."""
        if self._proc is not None and self._proc.returncode is None:
            try:
                await asyncio.wait_for(self._proc.wait(), timeout=0.05)
            except TimeoutError:
                pass
        if self._stderr_task is not None and not self._stderr_task.done():
            try:
                await asyncio.wait_for(asyncio.shield(self._stderr_task), timeout=0.05)
            except (TimeoutError, asyncio.CancelledError):
                pass

    async def _connect(self) -> None:
        assert self.socket_path is not None
        deadline = time.monotonic() + self.start_timeout
        last_err: Exception | None = None
        while time.monotonic() < deadline:
            if self._proc is not None and self._proc.returncode is not None:
                await self._flush_proc_diagnostics()
                raise ConnectionError(
                    f"bridge exited early with code {self._proc.returncode}"
                    f"{self._diag_suffix()}"
                )
            try:
                self._reader, self._writer = await asyncio.open_unix_connection(
                    str(self.socket_path), limit=16 * 1024 * 1024
                )
                return
            except OSError as exc:
                last_err = exc
                await asyncio.sleep(0.02)
        await self._flush_proc_diagnostics()
        raise ConnectionError(
            f"could not connect to bridge socket {self.socket_path}: {last_err}"
            f"{self._diag_suffix()}"
        )

    async def _read_loop(self) -> None:
        assert self._reader is not None
        try:
            while True:
                line = await self._reader.readline()
                if not line:
                    self._eof_seen = True
                    if not self._closed:
                        await self._flush_proc_diagnostics()
                        ev: dict[str, Any] = {
                            "type": "error",
                            "code": "bridge_eof",
                            "detail": f"bridge socket closed unexpectedly{self._diag_suffix()}",
                        }
                        if self._proc is not None and self._proc.returncode is not None:
                            ev["returncode"] = self._proc.returncode
                        stderr_tail = self.last_stderr()
                        if stderr_tail:
                            ev["stderr"] = stderr_tail
                        self.events.append(ev)
                        self._broadcast(ev)
                        await self._queue.put(ev)
                    break
                try:
                    event = json.loads(line.decode())
                except (json.JSONDecodeError, UnicodeDecodeError):
                    continue
                if not isinstance(event, dict):
                    continue
                self.events.append(event)
                self._broadcast(event)
                await self._queue.put(event)
        except asyncio.CancelledError:
            pass
        except Exception as exc:  # noqa: BLE001 - never die silently on read errors
            self._eof_seen = True
            await self._flush_proc_diagnostics()
            ev = {
                "type": "error",
                "code": "bridge_read_error",
                "detail": f"{exc!r}{self._diag_suffix()}",
            }
            self.events.append(ev)
            self._broadcast(ev)
            await self._queue.put(ev)

    async def send(self, cmd: dict[str, Any]) -> None:
        if self._writer is None:
            raise RuntimeError("BridgeClient not started")
        try:
            self._writer.write(json.dumps(cmd).encode() + b"\n")
            await self._writer.drain()
        except ConnectionError as exc:
            self._eof_seen = True
            await self._flush_proc_diagnostics()
            diag = self._diag_suffix()
            if diag:
                raise ConnectionError(f"{exc}{diag}") from exc
            raise

    async def next_event(self, timeout: float = 5.0) -> dict[str, Any]:
        """Return the next event emitted by the bridge (frames, halts, acks, ...)."""
        return await asyncio.wait_for(self._queue.get(), timeout=timeout)

    async def request(
        self,
        cmd: dict[str, Any],
        expect: Callable[[dict[str, Any]], bool],
        timeout: float = 5.0,
    ) -> dict[str, Any]:
        """Send ``cmd`` and read events until one satisfies ``expect``."""
        await self.send(cmd)
        deadline = time.monotonic() + timeout
        preserved: list[dict[str, Any]] = []
        try:
            while True:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError(
                        f"no matching event for command {cmd.get('type')!r} after {timeout:.1f}s"
                        f"{self._diag_suffix()}"
                    )
                try:
                    event = await asyncio.wait_for(self._queue.get(), timeout=remaining)
                except TimeoutError as exc:
                    raise TimeoutError(
                        f"no matching event for command {cmd.get('type')!r} after {timeout:.1f}s"
                        f"{self._diag_suffix()}"
                    ) from exc
                if expect(event):
                    return event
                if event.get("type") != "frame":
                    preserved.append(event)
        finally:
            for ev in preserved:
                self._queue.put_nowait(ev)

    async def doctor(self, timeout: float = 5.0) -> dict[str, Any]:
        return await self.request(
            {"type": "doctor"}, lambda e: e.get("type") == "doctor", timeout=timeout
        )

    def _drain_stale_frames(self) -> list[dict[str, Any]]:
        """Drop buffered background SCStream frames; return non-frame events to preserve."""
        preserved: list[dict[str, Any]] = []
        while True:
            try:
                ev = self._queue.get_nowait()
            except asyncio.QueueEmpty:
                break
            if ev.get("type") != "frame":
                preserved.append(ev)
        return preserved

    async def snapshot(self, timeout: float = 5.0) -> dict[str, Any]:
        deadline = time.monotonic() + timeout
        preserved: list[dict[str, Any]] = []
        try:
            while True:
                await asyncio.sleep(0)
                preserved.extend(self._drain_stale_frames())
                remaining = max(0.05, deadline - time.monotonic())
                cid = uuid.uuid4().hex[:12]
                resp = await self.request(
                    {"type": "snapshot", "cmd_id": cid},
                    lambda e, c=cid: (
                        e.get("type") == "error"
                        or (
                            e.get("type") == "frame"
                            and not e.get("background")
                            and e.get("cmd_id") in (None, c)
                        )
                    ),
                    timeout=remaining,
                )
                if (resp.get("type") == "error" and resp.get("code") == "capture_not_ready"
                        and time.monotonic() + 0.1 < deadline):
                    await asyncio.sleep(0.1)
                    continue
                return resp
        finally:
            for ev in preserved:
                self._queue.put_nowait(ev)

    async def ax_snapshot(self, timeout: float = 5.0) -> dict[str, Any]:
        """Request an AX-only frame (<10 ms on Apple Silicon; no screenshot/JPEG).

        Drains stale buffered frames while preserving non-frame events (e.g. ``halt``/``ack``).
        Falls back gracefully to :meth:`snapshot` if an older bridge returns ``unknown_type``.
        """
        deadline = time.monotonic() + timeout
        preserved: list[dict[str, Any]] = []
        try:
            await asyncio.sleep(0)
            preserved.extend(self._drain_stale_frames())
            remaining = max(0.05, deadline - time.monotonic())
            cid = uuid.uuid4().hex[:12]
            resp = await self.request(
                {"type": "ax_snapshot", "cmd_id": cid},
                lambda e, c=cid: (
                    e.get("type") == "error"
                    or (
                        e.get("type") == "frame"
                        and not e.get("background")
                        and e.get("cmd_id") in (None, c)
                    )
                ),
                timeout=remaining,
            )
        finally:
            for ev in preserved:
                self._queue.put_nowait(ev)
        if resp.get("type") == "error" and resp.get("code") == "unknown_type":
            return await self.snapshot(timeout=max(0.05, deadline - time.monotonic()))
        return resp

    async def exec_action(
        self,
        action: dict[str, Any],
        cmd_id: str | None = None,
        allow_apps: list[str] | None = None,
        dry_run: bool | None = None,
        timeout: float = 5.0,
        hud: bool | None = None,
        hud_label: str | None = None,
        hud_style: str | None = None,
        hud_duration_ms: int | None = None,
    ) -> dict[str, Any]:
        cid = cmd_id or uuid.uuid4().hex[:12]
        cmd: dict[str, Any] = {
            "type": "exec",
            "cmd_id": cid,
            "dry_run": self.dry_run if dry_run is None else dry_run,
            "action": action,
        }
        if allow_apps is not None:
            cmd["allow_apps"] = list(allow_apps)
        if self.hud if hud is None else bool(hud):
            cmd["hud"] = True
        if hud_label is not None:
            cmd["hud_label"] = hud_label
        if hud_style is not None:
            cmd["hud_style"] = hud_style
        if hud_duration_ms is not None:
            cmd["hud_duration_ms"] = int(hud_duration_ms)
        return await self.request(
            cmd,
            lambda e: e.get("type") == "ack" and e.get("cmd_id") == cid,
            timeout=timeout,
        )

    async def hud_banner(
        self,
        text: str,
        style: str = "info",
        duration_ms: int = 900,
    ) -> None:
        """Send a non-blocking translucent HUD status banner (best-effort)."""
        if self._writer is None or self._closed:
            return
        try:
            await self.send({
                "type": "hud_banner",
                "text": text,
                "style": style,
                "duration_ms": int(duration_ms),
            })
        except (OSError, RuntimeError):
            pass

    async def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self._read_task is not None:
            self._read_task.cancel()
            await asyncio.gather(self._read_task, return_exceptions=True)
        if self._writer is not None:
            self._writer.close()
            try:
                await self._writer.wait_closed()
            except OSError:
                pass
        if self._proc is not None and self._proc.returncode is None:
            self._proc.terminate()
            try:
                await asyncio.wait_for(self._proc.wait(), timeout=2.0)
            except TimeoutError:
                self._proc.kill()
                await self._proc.wait()
        if self._stderr_task is not None:
            self._stderr_task.cancel()
            await asyncio.gather(self._stderr_task, return_exceptions=True)
        if self._tmpdir is not None:
            self._tmpdir.cleanup()

    async def __aenter__(self) -> BridgeClient:
        return await self.start()

    async def __aexit__(self, *exc: object) -> None:
        await self.close()


class MockBridgeClient(_EventBus):
    """Deterministic in-memory stand-in for :class:`BridgeClient` (no OS access)."""

    def __init__(
        self, *, doctor: dict[str, Any] | None = None, dry_run: bool = True,
        frame: dict[str, Any] | None = None, hud: bool = False,
    ) -> None:
        self.dry_run = dry_run
        self.hud = bool(hud)
        self.doctor_info: dict[str, Any] = doctor or {
            "screen_recording_ok": True, "accessibility_ok": True,
            "display_width": 1512, "display_height": 982, "scale": 2.0,
        }
        self._frame: dict[str, Any] = frame or {
            "type": "frame", "seq": 1, "pts_ns": 0, "width": 1280, "height": 800,
            "scale": 2.0, "app": "FixtureApp", "bundle_id": "dev.skydive.FixtureApp",
            "modal_open": False, "redacted_count": 0, "jpeg_b64": "", "ax": [],
        }
        self.events: list[dict[str, Any]] = []
        self.sent: list[dict[str, Any]] = []
        self.halted = False
        self._closed = False
        self._queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
        self._subscribers: list[asyncio.Queue[dict[str, Any]]] = []

    def is_alive(self) -> bool:
        return not self._closed

    def last_stderr(self, max_lines: int = 10) -> str:
        return ""

    async def start(self) -> MockBridgeClient:
        self._closed = False
        return self

    async def close(self) -> None:
        self._closed = True
        return None

    async def __aenter__(self) -> MockBridgeClient:
        return await self.start()

    async def __aexit__(self, *exc: object) -> None:
        await self.close()

    def emit(self, event: dict[str, Any]) -> None:
        self.events.append(event)
        self._broadcast(event)
        self._queue.put_nowait(event)

    def inject_frame(self, **overrides: Any) -> dict[str, Any]:
        event = {**self._frame, **overrides, "type": "frame"}
        self._frame = event
        self.emit(event)
        return event

    def inject_halt(self, reason: str = "esc_esc", ts_ns: int = 0) -> dict[str, Any]:
        self.halted = True
        event = {"type": "halt", "reason": reason, "ts_ns": ts_ns}
        self.emit(event)
        return event

    async def next_event(self, timeout: float = 5.0) -> dict[str, Any]:
        return await asyncio.wait_for(self._queue.get(), timeout=timeout)

    async def send(self, cmd: dict[str, Any]) -> None:
        self.sent.append(cmd)

    async def request(
        self,
        cmd: dict[str, Any],
        expect: Callable[[dict[str, Any]], bool],
        timeout: float = 5.0,
    ) -> dict[str, Any]:
        await self.send(cmd)
        return self._handle(cmd)

    def _handle(self, cmd: dict[str, Any]) -> dict[str, Any]:
        typ = cmd.get("type")
        if typ == "doctor":
            event: dict[str, Any] = {
                "type": "doctor",
                **self.doctor_info,
                "dry_run": True,
                "ts_ns": 0,
            }
            if "cmd_id" in cmd:
                event["cmd_id"] = cmd["cmd_id"]
        elif typ == "snapshot":
            event = {**self._frame, "type": "frame"}
        elif typ == "ax_snapshot":
            event = {**self._frame, "type": "frame", "jpeg_b64": "", "ax_only": True}
        elif typ == "hud_banner":
            event = {
                "type": "hud_banner",
                "text": str(cmd.get("text", "")),
                "style": str(cmd.get("style", "info")),
                "duration_ms": int(cmd.get("duration_ms", 900)),
            }
        elif typ == "exec":
            dry = bool(cmd.get("dry_run", True))
            ok, detail = True, "dry_run" if dry else "ok"
            allow = cmd.get("allow_apps") or []
            if self.halted:
                ok, detail = False, "halted"
            elif not dry and allow:
                app = self._frame.get("app", "")
                bundle = self._frame.get("bundle_id", "")
                if app not in allow and bundle not in allow:
                    ok, detail = False, f"app_not_allowed:{app}"
            event = {
                "type": "ack",
                "cmd_id": cmd.get("cmd_id", ""),
                "dry_run": dry,
                "ok": ok,
                "detail": detail,
                "ts_ns": 0,
            }
        else:
            event = {
                "type": "error",
                "code": "unknown_type",
                "detail": str(typ),
                "ts_ns": 0,
            }
        self.events.append(event)
        return event

    async def doctor(self, timeout: float = 5.0) -> dict[str, Any]:
        return self._handle({"type": "doctor"})

    async def snapshot(self, timeout: float = 5.0) -> dict[str, Any]:
        cmd = {"type": "snapshot"}
        self.sent.append(cmd)
        return self._handle(cmd)

    async def ax_snapshot(self, timeout: float = 5.0) -> dict[str, Any]:
        cmd = {"type": "ax_snapshot"}
        self.sent.append(cmd)
        return self._handle(cmd)

    async def exec_action(
        self,
        action: dict[str, Any],
        cmd_id: str | None = None,
        allow_apps: list[str] | None = None,
        dry_run: bool | None = None,
        timeout: float = 5.0,
        hud: bool | None = None,
        hud_label: str | None = None,
    ) -> dict[str, Any]:
        cmd: dict[str, Any] = {
            "type": "exec",
            "cmd_id": cmd_id or uuid.uuid4().hex[:12],
            "dry_run": self.dry_run if dry_run is None else dry_run,
            "action": action,
        }
        if allow_apps is not None:
            cmd["allow_apps"] = list(allow_apps)
        if self.hud if hud is None else bool(hud):
            cmd["hud"] = True
        if hud_label is not None:
            cmd["hud_label"] = hud_label
        self.sent.append(cmd)
        return self._handle(cmd)

    async def hud_banner(
        self,
        text: str,
        style: str = "info",
        duration_ms: int = 900,
    ) -> None:
        """Record a HUD banner event on the mock client."""
        cmd = {
            "type": "hud_banner",
            "text": text,
            "style": style,
            "duration_ms": int(duration_ms),
        }
        self.sent.append(cmd)
        self.events.append(cmd)
