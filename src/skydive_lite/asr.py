"""Local open-weight ASR: warm whisper-server, fast greedy whisper-cli, parakeet-mlx, and stub.

Supports 100% local, 100% open-weight speech transcription:
1. Warm local ``whisper-server`` over strictly localhost HTTP (``SKYDIVE_WHISPER_SERVER_URL``),
   eliminating cold ggml/CoreML model load latency (~120-300 ms on Apple Silicon).
2. Local ``parakeet-mlx`` CLI when installed on Apple Silicon.
3. Fast single-beam greedy ``whisper-cli`` (``-bo 1 -bs 1 -nt -np -l en -t <threads>``),
   preferring ``ggml-tiny.en.bin`` when cached alongside larger ggml models.
4. Deterministic filename-keyed stub when no local ASR backend is installed.

100% local, 100% open weights — never calls a cloud ASR API or non-localhost host.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import httpx

T8_PHRASE = "Switch to the Settings tab and enable Dark Mode."
T8_WAV_NAME = "t8_dark_mode.wav"
FIXTURES_DIR = Path(__file__).resolve().parents[2] / "bench" / "fixtures"

DEFAULT_WHISPER_SERVER_URL = "http://127.0.0.1:8178/inference"
_LOCAL_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})

_WHISPER_BIN_CANDIDATES = (
    "/opt/homebrew/bin/whisper-cli", "/usr/local/bin/whisper-cli", "whisper-cli",
)
_WHISPER_SERVER_BIN_CANDIDATES = (
    "/opt/homebrew/bin/whisper-server", "/usr/local/bin/whisper-server", "whisper-server",
)
_PARAKEET_BIN_CANDIDATES = (
    "/opt/homebrew/bin/parakeet-mlx", "/usr/local/bin/parakeet-mlx", "parakeet-mlx", "parakeet",
)
_MODEL_CANDIDATES = (
    "~/.cache/whisper/ggml-tiny.en.bin",
    "~/.cache/whisper.cpp/ggml-tiny.en.bin",
    "~/.cache/whisper/ggml-base.en.bin",
    "~/.cache/whisper.cpp/ggml-base.en.bin",
    "~/.cache/whisper/ggml-small.en.bin",
    "~/.cache/whisper.cpp/ggml-small.en.bin",
)
_REC_CANDIDATES = ("rec", "/opt/homebrew/bin/rec", "/usr/local/bin/rec")
_SOX_CANDIDATES = ("sox", "/opt/homebrew/bin/sox", "/usr/local/bin/sox")
_FFMPEG_CANDIDATES = ("ffmpeg", "/opt/homebrew/bin/ffmpeg", "/usr/local/bin/ffmpeg")
_SEGMENT_RE = re.compile(r"\[[\d:.]+\s*-->\s*[\d:.]+\]\s*(.*)")
# The stub must never invent content: it only maps the known committed fixture.
_STUB_TRANSCRIPTS = {T8_WAV_NAME: T8_PHRASE}


def validate_whisper_server_url(url: str) -> str:
    """Validate that a whisper-server URL targets strictly localhost/127.0.0.1/::1."""
    cleaned = (url or "").strip()
    parsed = urlparse(cleaned)
    host = (parsed.hostname or "").lower()
    if parsed.scheme not in ("http", "https") or host not in _LOCAL_HOSTS:
        raise ValueError(
            f"SKYDIVE_WHISPER_SERVER_URL must target localhost/127.0.0.1/::1, got {url!r}"
        )
    if parsed.username or parsed.password:
        raise ValueError(f"SKYDIVE_WHISPER_SERVER_URL must not contain credentials: {url!r}")
    return cleaned


def _get_whisper_server_url() -> str | None:
    raw = os.environ.get("SKYDIVE_WHISPER_SERVER_URL", "").strip()
    if not raw:
        return None
    return validate_whisper_server_url(raw)


def _whisper_threads() -> int:
    raw = os.environ.get("SKYDIVE_WHISPER_THREADS", "").strip()
    if raw:
        try:
            val = int(raw)
            if val >= 1:
                return val
        except ValueError:
            pass
    return max(1, min(8, os.cpu_count() or 4))


def _find_exec(candidates: tuple[str, ...]) -> str | None:
    for cand in candidates:
        path = (
            shutil.which(cand)
            if "/" not in cand
            else (cand if os.access(cand, os.X_OK) else None)
        )
        if path:
            return path
    return None


def _find_whisper_bin() -> str | None:
    return _find_exec(_WHISPER_BIN_CANDIDATES)


def _find_whisper_server_bin() -> str | None:
    return _find_exec(_WHISPER_SERVER_BIN_CANDIDATES)


def _find_parakeet_bin() -> str | None:
    return _find_exec(_PARAKEET_BIN_CANDIDATES)


def _find_whisper_model() -> Path | None:
    for env_key in ("SKYDIVE_WHISPER_MODEL", "WHISPER_MODEL"):
        env_model = os.environ.get(env_key, "").strip()
        if env_model and Path(env_model).expanduser().exists():
            return Path(env_model).expanduser()
    for cand in _MODEL_CANDIDATES:
        path = Path(cand).expanduser()
        if path.exists():
            return path
    return None


def _whisper_cli_cmd(binary: str, model: Path, wav: Path) -> list[str]:
    """Build low-latency greedy single-beam ``whisper-cli`` invocation."""
    return [
        binary,
        "-m", str(model),
        "-f", str(wav),
        "-l", "en",
        "-t", str(_whisper_threads()),
        "-bo", "1",
        "-bs", "1",
        "-nt",
        "-np",
    ]


def _parse_whisper_cli_output(stdout: str, stderr: str) -> str:
    """Extract clean transcript text from timestamped or ``-nt`` plain stdout."""
    segmented = _SEGMENT_RE.findall(f"{stdout}\n{stderr}")
    if segmented:
        return " ".join(part.strip() for part in segmented if part.strip())
    lines = [
        line.strip()
        for line in stdout.splitlines()
        if line.strip() and not line.lstrip().startswith(("whisper_", "system_info:", "main:"))
    ]
    return " ".join(lines).strip()


def _server_health_url(inference_url: str) -> str:
    parsed = urlparse(inference_url)
    return f"{parsed.scheme}://{parsed.netloc}/health"


def _is_whisper_server_healthy(inference_url: str, timeout: float = 0.5) -> bool:
    valid_url = validate_whisper_server_url(inference_url)
    health_url = _server_health_url(valid_url)
    parsed = urlparse(valid_url)
    root_url = f"{parsed.scheme}://{parsed.netloc}/"
    try:
        with httpx.Client(timeout=timeout) as client:
            for probe in (health_url, root_url):
                resp = client.get(probe)
                if resp.status_code == 200:
                    return True
    except httpx.HTTPError:
        return False
    return False


def ensure_whisper_server(
    *,
    host: str = "127.0.0.1",
    port: int = 8178,
    model: str | Path | None = None,
    startup_timeout: float = 15.0,
) -> str | None:
    """Start (or reuse) a warm localhost-only ``whisper-server`` and return its inference URL."""
    url = validate_whisper_server_url(f"http://{host}:{port}/inference")
    if _is_whisper_server_healthy(url, timeout=0.5):
        return url
    server_bin = _find_whisper_server_bin()
    model_path = Path(model).expanduser() if model is not None else _find_whisper_model()
    if not server_bin or model_path is None or not model_path.exists():
        return None
    cmd = [
        server_bin,
        "-m", str(model_path),
        "--host", host,
        "--port", str(port),
        "-l", "en",
        "-t", str(_whisper_threads()),
        "-bo", "1",
        "-bs", "1",
        "-nt",
        "-nf",
    ]
    try:
        subprocess.Popen(  # noqa: S603 - local binary with validated localhost args
            cmd,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
        )
    except OSError:
        return None
    deadline = time.monotonic() + max(0.5, float(startup_timeout))
    while time.monotonic() < deadline:
        if _is_whisper_server_healthy(url, timeout=0.5):
            return url
        time.sleep(0.1)
    return None


def asr_status() -> dict[str, Any]:
    """Exact backend status for ``skydive-lite doctor``."""
    binary, model = _find_whisper_bin(), _find_whisper_model()
    server_bin = _find_whisper_server_bin()
    parakeet = _find_parakeet_bin()
    server_url: str | None = None
    server_err: str | None = None
    try:
        server_url = _get_whisper_server_url()
    except ValueError as exc:
        server_err = str(exc)

    if server_url:
        backend = "whisper_server"
        note = f"local whisper-server configured ({server_url})"
    elif binary and model:
        backend = "whisper_cpp"
        note = "local whisper.cpp ready (fast greedy -bo 1 -bs 1 -nt)"
    else:
        backend = "stub"
        note = (
            "whisper-cli found but no ggml model (set SKYDIVE_WHISPER_MODEL or WHISPER_MODEL)"
            " — using deterministic stub"
            if binary else "no local ASR binary — using deterministic stub"
        )
    out: dict[str, Any] = {
        "backend": backend,
        "parakeet_mlx_installed": bool(parakeet),
        "whisper_bin": binary,
        "whisper_server_bin": server_bin,
        "whisper_server_url": server_url,
        "whisper_model": str(model) if model else None,
        "whisper_threads": _whisper_threads(),
        "ok": server_err is None,
        "note": server_err or note,
    }
    if server_err:
        out["whisper_server_error"] = server_err
    return out


def record_mic_wav(out_path: str | Path, seconds: float = 4.0) -> Path:
    """Record 16 kHz mono 16-bit PCM WAV from the default microphone via sox/rec or ffmpeg."""
    if seconds <= 0:
        raise ValueError(f"seconds must be positive, got {seconds!r}")
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    dur = f"{float(seconds):g}"
    if (rec := _find_exec(_REC_CANDIDATES)) is not None:
        cmd = [rec, "-q", "-r", "16000", "-c", "1", "-b", "16", str(out), "trim", "0", dur]
    elif (sox := _find_exec(_SOX_CANDIDATES)) is not None:
        cmd = [sox, "-q", "-d", "-r", "16000", "-c", "1", "-b", "16", str(out), "trim", "0", dur]
    elif (ffmpeg := _find_exec(_FFMPEG_CANDIDATES)) is not None:
        if sys.platform == "darwin":
            cmd = [ffmpeg, "-y", "-f", "avfoundation", "-i", ":0", "-t", dur,
                   "-ar", "16000", "-ac", "1", str(out)]
        else:
            cmd = [ffmpeg, "-y", "-f", "alsa", "-i", "default", "-t", dur,
                   "-ar", "16000", "-ac", "1", str(out)]
    else:
        raise RuntimeError(
            "No local audio recorder found. Install sox (brew install sox) or pass --wav <path>."
        )
    proc = subprocess.run(
        cmd, capture_output=True, text=True, timeout=max(15.0, float(seconds) + 15.0), check=False,
    )
    if proc.returncode != 0 or not out.exists():
        detail = (proc.stderr or proc.stdout or "").strip()[:240]
        raise RuntimeError(f"microphone recording failed (exit {proc.returncode}): {detail}")
    return out


def ensure_t8_wav(path: str | Path | None = None) -> Path | None:
    """Generate the T8 spoken-WAV fixture with macOS ``say`` (LEI16@16000)."""
    wav = Path(path) if path else FIXTURES_DIR / T8_WAV_NAME
    if wav.exists():
        return wav
    if shutil.which("say") is None:
        return None
    wav.parent.mkdir(parents=True, exist_ok=True)
    proc = subprocess.run(
        ["say", "-o", str(wav), "--data-format=LEI16@16000", T8_PHRASE],
        capture_output=True, timeout=30, check=False,
    )
    return wav if proc.returncode == 0 and wav.exists() else None


@dataclass
class Transcript:
    text: str
    backend: str
    latency_ms: float
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {"text": self.text, "backend": self.backend,
                "latency_ms": round(self.latency_ms, 2), "error": self.error}


def _transcribe_whisper_server(
    url: str, wav: Path, *, timeout: float = 15.0
) -> Transcript:
    valid_url = validate_whisper_server_url(url)
    t0 = time.perf_counter()
    try:
        audio_bytes = wav.read_bytes()
        resp = httpx.post(
            valid_url,
            files={"file": (wav.name, audio_bytes, "audio/wav")},
            data={"temperature": "0.0", "response_format": "json"},
            timeout=timeout,
        )
    except (OSError, httpx.HTTPError) as exc:
        return Transcript("", "whisper_server", (time.perf_counter() - t0) * 1000.0, str(exc))
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    if resp.status_code != 200:
        return Transcript(
            "", "whisper_server", elapsed_ms, f"whisper_server_http_{resp.status_code}"
        )
    text = ""
    try:
        payload = resp.json()
        if isinstance(payload, dict):
            text = str(payload.get("text") or "").strip()
    except ValueError:
        text = resp.text.strip()
    err = None if text else "whisper_server_empty_output"
    return Transcript(text, "whisper_server", elapsed_ms, err)


def _transcribe_parakeet_mlx(binary: str, wav: Path) -> Transcript:
    t0 = time.perf_counter()
    try:
        with tempfile.TemporaryDirectory(prefix="skydive_parakeet_") as tmpdir:
            proc = subprocess.run(
                [binary, str(wav), "--output-format", "txt", "--output-dir", tmpdir],
                capture_output=True, timeout=60, check=False, text=True,
            )
            txt_path = Path(tmpdir) / f"{wav.stem}.txt"
            if txt_path.is_file():
                text = " ".join(txt_path.read_text(encoding="utf-8", errors="replace").split())
            else:
                text = " ".join(proc.stdout.split())
    except (subprocess.TimeoutExpired, OSError) as exc:
        return Transcript("", "parakeet_mlx", (time.perf_counter() - t0) * 1000.0, str(exc))
    err = None if proc.returncode == 0 and text else (
        f"parakeet_exit_{proc.returncode}" if proc.returncode else "parakeet_empty_output"
    )
    return Transcript(text, "parakeet_mlx", (time.perf_counter() - t0) * 1000.0, err)


def _transcribe_whisper(binary: str, model: Path, wav: Path) -> Transcript:
    t0 = time.perf_counter()
    try:
        proc = subprocess.run(
            _whisper_cli_cmd(binary, model, wav),
            capture_output=True, timeout=60, check=False, text=True,
        )
    except (subprocess.TimeoutExpired, OSError) as exc:
        return Transcript("", "whisper_cpp", (time.perf_counter() - t0) * 1000.0, str(exc))
    text = _parse_whisper_cli_output(proc.stdout, proc.stderr)
    err = None if proc.returncode == 0 and text else (
        f"whisper_cli_exit_{proc.returncode}" if proc.returncode else "whisper_empty_output")
    return Transcript(text, "whisper_cpp", (time.perf_counter() - t0) * 1000.0, err)


def _transcribe_stub(wav: Path) -> Transcript:
    t0 = time.perf_counter()
    text = _STUB_TRANSCRIPTS.get(wav.name, "")
    err = None if text else "stub_no_known_transcript"
    return Transcript(text, "stub", (time.perf_counter() - t0) * 1000.0, err)


def transcribe_wav(path: str | Path, backend: str = "auto") -> Transcript:
    """Transcribe a 16k WAV locally.

    ``backend``: ``auto`` | ``whisper_server`` | ``parakeet_mlx`` | ``whisper_cpp`` | ``stub``.
    """
    wav = Path(path)
    if not wav.exists():
        return Transcript("", backend if backend != "auto" else "none", 0.0, "wav_missing")

    if backend == "whisper_server":
        url = _get_whisper_server_url() or DEFAULT_WHISPER_SERVER_URL
        return _transcribe_whisper_server(url, wav)

    if backend == "parakeet_mlx":
        parakeet = _find_parakeet_bin()
        if parakeet:
            return _transcribe_parakeet_mlx(parakeet, wav)
        return Transcript("", "parakeet_mlx", 0.0, "parakeet_mlx_unavailable")

    if backend == "auto":
        server_url = _get_whisper_server_url()
        if not server_url and _is_whisper_server_healthy(DEFAULT_WHISPER_SERVER_URL, timeout=0.08):
            server_url = DEFAULT_WHISPER_SERVER_URL
        if server_url:
            res = _transcribe_whisper_server(server_url, wav)
            if res.error is None and res.text:
                return res
        parakeet = _find_parakeet_bin()
        if parakeet:
            res = _transcribe_parakeet_mlx(parakeet, wav)
            if res.error is None and res.text:
                return res

    if backend in ("auto", "whisper_cpp"):
        binary, model = _find_whisper_bin(), _find_whisper_model()
        if binary and model:
            return _transcribe_whisper(binary, model, wav)
        if backend == "whisper_cpp":
            return Transcript("", "whisper_cpp", 0.0, "whisper_cpp_unavailable")

    return _transcribe_stub(wav)


class PushToTalkStub:
    """Deterministic push-to-talk mic stub: a button press reads one WAV file."""

    def __init__(self, wav_path: str | Path, backend: str = "auto") -> None:
        self.wav_path, self.backend = Path(wav_path), backend
        self.press_count = 0

    def press(self) -> Transcript:
        """Simulate hold-to-talk: returns the local transcription of the fixture."""
        self.press_count += 1
        return transcribe_wav(self.wav_path, self.backend)
