"""Model providers: Claude, ChatGPT, Gemini, Groq and local LLMs.

Zero third-party dependencies: everything uses urllib from the standard library.
Every provider takes a list of {"role": "user"|"assistant", "content": str}
messages plus a system prompt, and returns the reply text.
"""
from __future__ import annotations

import json
import urllib.error
import urllib.request
from typing import Dict, List

from .config import Settings

Message = Dict[str, str]


class ProviderError(RuntimeError):
    pass


def _post(url: str, payload: dict, headers: dict, timeout: float) -> dict:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, method="POST")
    req.add_header("Content-Type", "application/json")
    for k, v in headers.items():
        req.add_header(k, v)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8", "replace")[:500]
        raise ProviderError(f"HTTP {e.code} from {url}: {body}") from e
    except (urllib.error.URLError, TimeoutError, OSError) as e:
        raise ProviderError(f"Cannot reach {url}: {e}") from e


class Provider:
    name = "base"
    label = "Base"
    local = False

    def __init__(self, settings: Settings):
        self.s = settings

    def available(self) -> bool:
        raise NotImplementedError

    def chat(self, messages: List[Message], system: str) -> str:
        raise NotImplementedError


class ClaudeProvider(Provider):
    name, label = "claude", "Claude (Anthropic)"

    def available(self) -> bool:
        return bool(self.s.anthropic_key)

    def chat(self, messages, system):
        out = _post(
            "https://api.anthropic.com/v1/messages",
            {"model": self.s.anthropic_model, "max_tokens": 4096,
             "system": system, "messages": messages},
            {"x-api-key": self.s.anthropic_key,
             "anthropic-version": "2023-06-01"},
            self.s.timeout,
        )
        parts = [b.get("text", "") for b in out.get("content", [])
                 if b.get("type") == "text"]
        return "".join(parts).strip()


class OpenAICompatibleProvider(Provider):
    """ChatGPT, or any OpenAI-compatible server (LM Studio, llama.cpp, vLLM)."""

    def __init__(self, settings, *, name, label, base, key, model, local):
        super().__init__(settings)
        self.name, self.label, self.local = name, label, local
        self.base, self.key, self.model = base.rstrip("/"), key, model

    def available(self) -> bool:
        return bool(self.base) and (self.local or bool(self.key))

    def chat(self, messages, system):
        headers = {"Authorization": f"Bearer {self.key}"} if self.key else {}
        out = _post(
            f"{self.base}/chat/completions",
            {"model": self.model,
             "messages": [{"role": "system", "content": system}] + messages},
            headers, self.s.timeout,
        )
        try:
            return out["choices"][0]["message"]["content"].strip()
        except (KeyError, IndexError, AttributeError) as e:
            raise ProviderError(f"Unexpected reply from {self.label}") from e


class GeminiProvider(Provider):
    name, label = "gemini", "Gemini (Google)"

    def available(self) -> bool:
        return bool(self.s.gemini_key)

    def chat(self, messages, system):
        contents = [
            {"role": "model" if m["role"] == "assistant" else "user",
             "parts": [{"text": m["content"]}]}
            for m in messages
        ]
        url = ("https://generativelanguage.googleapis.com/v1beta/models/"
               f"{self.s.gemini_model}:generateContent")
        out = _post(
            url,
            {"contents": contents,
             "systemInstruction": {"parts": [{"text": system}]}},
            {"x-goog-api-key": self.s.gemini_key},
            self.s.timeout,
        )
        try:
            parts = out["candidates"][0]["content"]["parts"]
        except (KeyError, IndexError) as e:
            raise ProviderError("Gemini returned no answer") from e
        return "".join(p.get("text", "") for p in parts).strip()


class OllamaProvider(Provider):
    name, label, local = "local", "Local LLM (Ollama)", True

    def available(self) -> bool:
        try:
            with urllib.request.urlopen(
                f"{self.s.ollama_host.rstrip('/')}/api/tags", timeout=2
            ):
                return True
        except Exception:
            return False

    def chat(self, messages, system):
        out = _post(
            f"{self.s.ollama_host.rstrip('/')}/api/chat",
            {"model": self.s.ollama_model, "stream": False,
             "messages": [{"role": "system", "content": system}] + messages},
            {}, self.s.timeout,
        )
        return out.get("message", {}).get("content", "").strip()


def build_providers(settings: Settings) -> Dict[str, Provider]:
    providers: Dict[str, Provider] = {
        "claude": ClaudeProvider(settings),
        "openai": OpenAICompatibleProvider(
            settings, name="openai", label="ChatGPT (OpenAI)",
            base=settings.openai_base, key=settings.openai_key,
            model=settings.openai_model, local=False),
        "gemini": GeminiProvider(settings),
        "groq": OpenAICompatibleProvider(
            settings, name="groq", label="Groq",
            base="https://api.groq.com/openai/v1", key=settings.groq_key,
            model=settings.groq_model, local=False),
        "local": OllamaProvider(settings),
    }
    if settings.local_openai_base:
        providers["local-server"] = OpenAICompatibleProvider(
            settings, name="local-server", label="Local LLM (OpenAI-compatible)",
            base=settings.local_openai_base, key="",
            model=settings.local_openai_model, local=True)
    return providers
