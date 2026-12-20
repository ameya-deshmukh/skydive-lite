"""Open-weights model allowlist, Fireworks catalog, and pricing table."""

from __future__ import annotations

import re
from dataclasses import dataclass

FIREWORKS_BASE_URL = "https://api.fireworks.ai/inference/v1"
FIREWORKS_CHAT_URL = f"{FIREWORKS_BASE_URL}/chat/completions"

# Fireworks full-ID prefixes for open-weight model families we are allowed to call.
ALLOWED_ID_PREFIXES = (
    "accounts/fireworks/models/",
    "accounts/fireworks/routers/",
)
ALLOWED_FAMILY_PREFIXES = ("deepseek-", "kimi-", "glm-", "qwen", "nemotron")

# Closed-weight / non-Fireworks providers that must never be dispatched at runtime.
FORBIDDEN_SUBSTRINGS = (
    "anthropic",
    "claude",
    "sonnet",
    "opus",
    "haiku",
    "openai",
    "chatgpt",
    "gpt",
    "gemini",
    "google",
    "vertex",
)
_FORBIDDEN_TOKEN_RE = re.compile(r"(?:^|[-_.])(o1|o3|o4)(?:$|[-_.])")
_SLUG_RE = re.compile(r"^[a-z0-9][a-z0-9._-]{0,127}$")


class ModelNotAllowedError(ValueError):
    """Raised when a model ID violates the 100% open-weights invariant."""


def assert_open_weights_model(model_id: str) -> str:
    """Return ``model_id`` if it is an allowed Fireworks open-weight model/router.

    Only Fireworks open-weight family prefixes (``deepseek-``, ``kimi-``, ``glm-``,
    ``qwen``, ``nemotron``) and Fireworks-only ``auto`` are permitted. Anything else
    raises :class:`ModelNotAllowedError`.
    """
    if not isinstance(model_id, str):
        raise ModelNotAllowedError(f"model_id must be a string, got {type(model_id)!r}")
    if not model_id or model_id != model_id.strip() or not model_id.isascii():
        raise ModelNotAllowedError(f"invalid or untrimmed model_id: {model_id!r}")
    if any(ord(ch) < 32 or ord(ch) == 127 or ch.isspace() for ch in model_id):
        raise ModelNotAllowedError(f"control or whitespace char in model_id: {model_id!r}")
    if model_id == "auto":
        return model_id
    lowered = model_id.lower()
    if any(bad in lowered for bad in FORBIDDEN_SUBSTRINGS) or _FORBIDDEN_TOKEN_RE.search(lowered):
        raise ModelNotAllowedError(f"closed-weight/non-Fireworks model rejected: {model_id!r}")
    if not model_id.startswith(ALLOWED_ID_PREFIXES):
        raise ModelNotAllowedError(
            f"model must be a full Fireworks ID under accounts/fireworks/models|routers: "
            f"{model_id!r}"
        )
    slug = model_id.split("/", 3)[3]
    if ".." in slug or not _SLUG_RE.fullmatch(slug) or slug.endswith("-"):
        raise ModelNotAllowedError(f"invalid Fireworks model slug: {model_id!r}")
    if not slug.startswith(ALLOWED_FAMILY_PREFIXES) or _FORBIDDEN_TOKEN_RE.search(slug):
        raise ModelNotAllowedError(
            f"model family not in open-weights allowlist {ALLOWED_FAMILY_PREFIXES}: {model_id!r}"
        )
    return model_id


@dataclass(frozen=True)
class ModelSpec:
    role: str
    model_id: str
    input_per_m: float | None
    cached_input_per_m: float | None
    output_per_m: float | None
    fallbacks: tuple[str, ...] = ()


# SPECS.md pricing table (verified Dec 2026). Live pricing is also captured by the spike.
MODEL_CATALOG: dict[str, ModelSpec] = {
    "ultrafast": ModelSpec(
        "primary_ultrafast", "accounts/fireworks/routers/deepseek-v4p1-flash-1214-ultrafast",
        1.20, 0.024, 4.80, ("accounts/fireworks/routers/deepseek-v4p1-flash-1017-ultrafast",)),
    "standard": ModelSpec(
        "standard_baseline", "accounts/fireworks/models/deepseek-v4p1-flash-1214",
        0.15, 0.075, 0.60, ("accounts/fireworks/models/deepseek-v4p1-flash",)),
    "kimi": ModelSpec(
        "pro_escalation", "accounts/fireworks/routers/kimi-k3p1-pro-ultrafast",
        5.00, 0.50, 25.00),
    "glm_vlm": ModelSpec(
        "fallback_vlm_safety", "accounts/fireworks/models/glm-5p3-flash",
        0.15, 0.03, 0.50, ("accounts/fireworks/routers/glm-flash-latest",)),
    "auto": ModelSpec("bonus_nexus_auto", "auto", None, None, None),
}


def estimate_cost_usd(
    spec: ModelSpec, prompt_tokens: int, cached_tokens: int, completion_tokens: int
) -> float:
    """Estimate request cost in USD from per-million token prices."""
    if spec.input_per_m is None or spec.output_per_m is None:
        return 0.0
    cached = max(0, min(cached_tokens, prompt_tokens))
    cached_price = spec.cached_input_per_m
    if cached_price is None:
        cached_price = spec.input_per_m
    return ((prompt_tokens - cached) * spec.input_per_m + cached * cached_price
            + completion_tokens * spec.output_per_m) / 1_000_000.0
