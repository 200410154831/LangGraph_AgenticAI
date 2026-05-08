"""Application configuration loaded from environment / .env."""

from __future__ import annotations

import os
from dataclasses import dataclass

from dotenv import load_dotenv


def _bool_env(key: str, default: bool) -> bool:
    raw = os.getenv(key)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _int_env(key: str, default: int) -> int:
    raw = os.getenv(key)
    if raw is None or raw.strip() == "":
        return default
    return int(raw)


@dataclass(frozen=True)
class Settings:
    deepseek_api_key: str
    deepseek_base_url: str
    deepseek_model: str
    deepseek_reasoning_effort: str | None
    thinking_enabled: bool
    max_rewrite_rounds: int
    temperature: float
    timeout_seconds: float


def load_settings() -> Settings:
    """Load `.env` from cwd if present, then read settings."""
    load_dotenv()

    api_key = os.getenv("DEEPSEEK_API_KEY") or ""
    base_url = (
        os.getenv("DEEPSEEK_BASE_URL") or "https://api.deepseek.com"
    ).rstrip("/")

    reasoning = os.getenv("DEEPSEEK_REASONING_EFFORT")
    reasoning_effort = reasoning.strip() if reasoning else None

    max_rounds = _int_env("MAX_REWRITE_ROUNDS", 3)
    if max_rounds < 0:
        raise ValueError("MAX_REWRITE_ROUNDS must be >= 0")

    temp_raw = os.getenv("DEEPSEEK_TEMPERATURE", "0.7")
    temperature = float(temp_raw)

    timeout_raw = os.getenv("DEEPSEEK_TIMEOUT_SECONDS", "120")
    timeout_seconds = float(timeout_raw)

    return Settings(
        deepseek_api_key=api_key,
        deepseek_base_url=base_url,
        deepseek_model=os.getenv("DEEPSEEK_MODEL") or "deepseek-v4-pro",
        deepseek_reasoning_effort=reasoning_effort,
        thinking_enabled=_bool_env("DEEPSEEK_THINKING_ENABLED", True),
        max_rewrite_rounds=max_rounds,
        temperature=temperature,
        timeout_seconds=timeout_seconds,
    )
