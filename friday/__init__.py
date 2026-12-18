"""FRIDAY: one assistant, every brain (Claude, ChatGPT, Gemini, Groq, local LLMs)."""

from .config import Settings
from .providers import build_providers
from .router import Friday, Reply, classify

__version__ = "0.1.0"


def create_friday() -> Friday:
    settings = Settings.from_env()
    return Friday(build_providers(settings), settings.system_prompt)


__all__ = ["Friday", "Reply", "Settings", "classify", "create_friday"]
