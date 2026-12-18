"""Configuration: reads environment variables and optional .env files.

Lookup order (first wins): real environment, ./.env, ~/.friday/.env
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


def _load_env_file(path: Path) -> None:
    if not path.is_file():
        return
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key, value = key.strip(), value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


def load_env() -> None:
    _load_env_file(Path.cwd() / ".env")
    _load_env_file(Path.home() / ".friday" / ".env")


def env(name: str, default: str = "") -> str:
    return os.environ.get(name, default).strip()


@dataclass
class Settings:
    anthropic_key: str
    anthropic_model: str
    openai_key: str
    openai_model: str
    openai_base: str
    gemini_key: str
    gemini_model: str
    groq_key: str
    groq_model: str
    ollama_host: str
    ollama_model: str
    local_openai_base: str
    local_openai_model: str
    timeout: float
    system_prompt: str

    @classmethod
    def from_env(cls) -> "Settings":
        load_env()
        return cls(
            anthropic_key=env("ANTHROPIC_API_KEY"),
            anthropic_model=env("FRIDAY_CLAUDE_MODEL", "claude-sonnet-5-5"),
            openai_key=env("OPENAI_API_KEY"),
            openai_model=env("FRIDAY_OPENAI_MODEL", "gpt-4o-mini"),
            openai_base=env("OPENAI_BASE_URL", "https://api.openai.com/v1"),
            gemini_key=env("GEMINI_API_KEY") or env("GOOGLE_API_KEY"),
            gemini_model=env("FRIDAY_GEMINI_MODEL", "gemini-2.5-flash"),
            groq_key=env("GROQ_API_KEY"),
            groq_model=env("FRIDAY_GROQ_MODEL", "openai/gpt-oss-120b"),
            ollama_host=env("OLLAMA_HOST", "http://127.0.0.1:11434"),
            ollama_model=env("FRIDAY_LOCAL_MODEL", "qwen2.5:3b"),
            local_openai_base=env("FRIDAY_LOCAL_OPENAI_URL"),
            local_openai_model=env("FRIDAY_LOCAL_OPENAI_MODEL", "local-model"),
            timeout=float(env("FRIDAY_TIMEOUT", "120")),
            system_prompt=env(
                "FRIDAY_SYSTEM_PROMPT",
                "You are FRIDAY, a calm, sharp and highly capable personal AI "
                "assistant. Be accurate, concise and practical. If you are "
                "unsure, say so instead of guessing.",
            ),
        )
