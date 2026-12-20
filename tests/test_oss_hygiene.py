"""Fast OSS repository hygiene, privacy, secret-leak, and open-weights guards.

Scans shipped OSS code and documentation (``src/``, ``bench/``, ``native/``,
``scripts/``, ``README.md``, ``SPECS.md``, ``docs/``, and standard OSS root
markdown files) to guarantee:
1. Zero personal filesystem paths (``/Users/``).
2. Zero unrelated internal project references.
3. Zero closed-provider runtime API URLs.
4. Zero hardcoded API keys (Fireworks ``fw_...`` or ``sk-...`` credentials).
5. Runtime ``assert_open_weights_model`` and dry-run default enforcement.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from skydive_lite.config import (
    FIREWORKS_BASE_URL,
    FIREWORKS_CHAT_URL,
    MODEL_CATALOG,
    ModelNotAllowedError,
    assert_open_weights_model,
)
from skydive_lite.safety import SafetyGate

REPO_ROOT = Path(__file__).resolve().parent.parent

OSS_DIRS = ("src", "bench", "native", "scripts", "docs")
OSS_ROOT_DOCS = (
    "README.md",
    "SPECS.md",
    "SECURITY.md",
    "CONTRIBUTING.md",
    "CHANGELOG.md",
    "BENCHMARKS.md",
)
TEXT_SUFFIXES = frozenset(
    {".py", ".swift", ".md", ".toml", ".yml", ".yaml", ".json", ".txt", ".sh"}
)

PERSONAL_PATH_RE = re.compile(r"/Users/")
INTERNAL_PROJECT_RE = re.compile(r"(?i)\b(sech|agentic-sec-harness)\b")
CLOSED_PROVIDER_URL_RE = re.compile(
    r"(?i)(api\.openai\.com|api\.anthropic\.com|generativelanguage\.googleapis\.com"
    r"|aiplatform\.googleapis\.com)"
)
HARDCODED_KEY_PATTERNS = (
    ("fireworks_key", re.compile(r"(?<![A-Za-z0-9_])fw_[A-Za-z0-9_-]{8,}")),
    (
        "sk_secret_key",
        re.compile(r"(?<![A-Za-z0-9_-])sk-(?:proj-|ant-|live-|test-)?[A-Za-z0-9_-]{16,}\b"),
    ),
    (
        "bearer_secret",
        re.compile(r"(?i)bearer\s+(?:fw_|sk-)[A-Za-z0-9_-]{8,}"),
    ),
)


def _iter_oss_files() -> list[Path]:
    files: list[Path] = []
    for rel in OSS_ROOT_DOCS:
        p = REPO_ROOT / rel
        if p.is_file():
            files.append(p)
    for dirname in OSS_DIRS:
        root = REPO_ROOT / dirname
        if not root.is_dir():
            continue
        for p in sorted(root.rglob("*")):
            if not p.is_file():
                continue
            if "__pycache__" in p.parts or p.suffix.lower() not in TEXT_SUFFIXES:
                continue
            files.append(p)
    return files


def _scan_regex(pattern: re.Pattern[str]) -> list[str]:
    hits: list[str] = []
    for path in _iter_oss_files():
        rel = path.relative_to(REPO_ROOT)
        text = path.read_text(encoding="utf-8", errors="replace")
        for lineno, line in enumerate(text.splitlines(), start=1):
            match = pattern.search(line)
            if match:
                hits.append(f"{rel}:{lineno}: {match.group(0)!r}")
    return hits


def test_oss_file_inventory_non_empty() -> None:
    files = _iter_oss_files()
    rel_paths = {str(p.relative_to(REPO_ROOT)) for p in files}
    assert "src/skydive_lite/config.py" in rel_paths
    assert "src/skydive_lite/safety.py" in rel_paths
    assert "src/skydive_lite/fanout.py" in rel_paths
    assert "SPECS.md" in rel_paths


def test_no_personal_paths_in_oss_files() -> None:
    hits = _scan_regex(PERSONAL_PATH_RE)
    assert hits == [], f"Personal filesystem paths leaked in OSS files: {hits}"


def test_no_unrelated_internal_project_mentions() -> None:
    hits = _scan_regex(INTERNAL_PROJECT_RE)
    assert hits == [], f"Unrelated internal project mentions found in OSS files: {hits}"


def test_no_closed_provider_runtime_urls() -> None:
    hits = _scan_regex(CLOSED_PROVIDER_URL_RE)
    assert hits == [], f"Closed-provider API URLs found in OSS files: {hits}"


def test_no_hardcoded_api_keys_in_oss_files() -> None:
    hits: list[str] = []
    for label, pattern in HARDCODED_KEY_PATTERNS:
        for hit in _scan_regex(pattern):
            hits.append(f"[{label}] {hit}")
    assert hits == [], f"Potential hardcoded API keys found in OSS files: {hits}"


@pytest.mark.parametrize(
    "closed_model",
    [
        "gpt-4o",
        "o3-mini",
        "claude-sonnet-4-6",
        "gemini-2.5-pro",
        "accounts/openai/models/gpt-4o",
        "accounts/anthropic/models/claude-3-5-sonnet",
        "accounts/fireworks/models/gpt-4o",
    ],
)
def test_open_weights_allowlist_blocks_closed_models(closed_model: str) -> None:
    with pytest.raises(ModelNotAllowedError):
        assert_open_weights_model(closed_model)


def test_open_weights_enforcement_wired_into_runtime_entrypoints() -> None:
    assert FIREWORKS_BASE_URL.startswith("https://api.fireworks.ai/")
    assert FIREWORKS_CHAT_URL.startswith("https://api.fireworks.ai/")
    for spec in MODEL_CATALOG.values():
        assert assert_open_weights_model(spec.model_id) == spec.model_id
        for fb in spec.fallbacks:
            assert assert_open_weights_model(fb) == fb

    for rel in ("src/skydive_lite/planner.py", "scripts/spike.py"):
        source = (REPO_ROOT / rel).read_text(encoding="utf-8")
        assert "assert_open_weights_model(" in source, (
            f"{rel} must enforce assert_open_weights_model()"
        )


def test_dry_run_default_enforced_by_safety_gate() -> None:
    assert SafetyGate().dry_run is True
    assert SafetyGate(dry_run=False).dry_run is True
    assert SafetyGate(dry_run=False, allow_live=True).dry_run is False
