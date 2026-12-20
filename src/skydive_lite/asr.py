"""Local open-weight ASR: whisper.cpp (``whisper-cli``) with a deterministic stub.

Uses ``whisper.cpp`` as the primary local ASR backend. When the binary or a ggml
model is missing, falls back to a deterministic filename-keyed stub and records
the active backend in :func:`asr_status` (surfaced by ``skydive-lite doctor``).
100% local, 100% open weights — never calls a cloud ASR API.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

T8_PHRASE = "Switch to the Settings tab and enable Dark Mode."
T8_WAV_NAME = "t8_dark_mode.wav"
FIXTURES_DIR = Path(__file__).resolve().parents[2] / "bench" / "fixtures"

_WHISPER_BIN_CANDIDATES = (
    "/opt/homebrew/bin/whisper-cli", "/usr/local/bin/whisper-cli", "whisper-cli",
)
_MODEL_CANDIDATES = (
    "~/.cache/whisper/ggml-base.en.bin", "~/.cache/whisper/ggml-small.en.bin",
    "~/.cache/whisper/ggml-tiny.en.bin", "~/.cache/whisper.cpp/ggml-base.en.bin",
)
_REC_CANDIDATES = ("rec", "/opt/homebrew/bin/rec", "/usr/local/bin/rec")
_SOX_CANDIDATES = ("sox", "/opt/homebrew/bin/sox", "/usr/local/bin/sox")
_FFMPEG_CANDIDATES = ("ffmpeg", "/opt/homebrew/bin/ffmpeg", "/usr/local/bin/ffmpeg")
_SEGMENT_RE = re.compile(r"\[[\d:.]+\s*-->\s*[\d:.]+\]\s*(.*)")
# The stub must never invent content: it only maps the known committed fixture.
_STUB_TRANSCRIPTS = {T8_WAV_NAME: T8_PHRASE}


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


def _find_whisper_model() -> Path | None:
    env_model = os.environ.get("WHISPER_MODEL")
    if env_model and Path(env_model).expanduser().exists():
        return Path(env_model).expanduser()
    for cand in _MODEL_CANDIDATES:
        path = Path(cand).expanduser()
        if path.exists():
            return path
    return None


def asr_status() -> dict[str, Any]:
    """Exact backend status for ``skydive-lite doctor``."""
    binary, model = _find_whisper_bin(), _find_whisper_model()
    parakeet = shutil.which("parakeet-mlx") or shutil.which("parakeet")
    backend = "whisper_cpp" if (binary and model) else "stub"
    return {
        "backend": backend,
        "parakeet_mlx_installed": bool(parakeet),
        "whisper_bin": binary,
        "whisper_model": str(model) if model else None,
        "ok": True,
        "note": ("local whisper.cpp ready" if backend == "whisper_cpp" else
                 "whisper-cli found but no ggml model (set WHISPER_MODEL) — using "
                 "deterministic stub" if binary else
                 "no local ASR binary — using deterministic stub"),
    }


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


def _transcribe_whisper(binary: str, model: Path, wav: Path) -> Transcript:
    t0 = time.perf_counter()
    try:
        proc = subprocess.run(
            [binary, "-m", str(model), "-f", str(wav), "-np"],
            capture_output=True, timeout=60, check=False, text=True,
        )
    except (subprocess.TimeoutExpired, OSError) as exc:
        return Transcript("", "whisper_cpp", (time.perf_counter() - t0) * 1000.0, str(exc))
    lines = _SEGMENT_RE.findall(proc.stdout + "\n" + proc.stderr)
    text = " ".join(part.strip() for part in lines if part.strip())
    err = None if proc.returncode == 0 and text else (
        f"whisper_cli_exit_{proc.returncode}" if proc.returncode else "whisper_empty_output")
    return Transcript(text, "whisper_cpp", (time.perf_counter() - t0) * 1000.0, err)


def _transcribe_stub(wav: Path) -> Transcript:
    t0 = time.perf_counter()
    text = _STUB_TRANSCRIPTS.get(wav.name, "")
    err = None if text else "stub_no_known_transcript"
    return Transcript(text, "stub", (time.perf_counter() - t0) * 1000.0, err)


def transcribe_wav(path: str | Path, backend: str = "auto") -> Transcript:
    """Transcribe a 16k WAV locally. ``backend``: ``auto`` | ``whisper_cpp`` | ``stub``."""
    wav = Path(path)
    if not wav.exists():
        return Transcript("", backend if backend != "auto" else "none", 0.0, "wav_missing")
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
