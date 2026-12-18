"""Model providers: Claude, ChatGPT, Gemini and local LLMs.

Zero third-party dependencies: everything uses urllib from the standard library.
Every provider takes a list of {"role": "user"|"assistant", "content": str}
messages plus a system prompt, and returns the reply text. Providers that
support it also offer stream(), yielding the reply text piece by piece as it
is generated; the default stream() just yields the chat() reply in one piece.
"""
from __future__ import annotations

import json
import urllib.error
import urllib.request
from typing import Dict, Iterator, List

from .config import Settings

Message = Dict[str, str]


class ProviderError(RuntimeError):
    pass


def _request(url: str, payload: dict,
             headers: dict) -> urllib.request.Request:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, method="POST")
    req.add_header("Content-Type", "application/json")
    for k, v in headers.items():
        req.add_header(k, v)
    return req


def _post(url: str, payload: dict, headers: dict, timeout: float) -> dict:
    req = _request(url, payload, headers)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8", "replace")[:500]
        raise ProviderError(f"HTTP {e.code} from {url}: {body}") from e
    except (urllib.error.URLError, TimeoutError, OSError) as e:
        raise ProviderError(f"Cannot reach {url}: {e}") from e


def _post_stream(url: str, payload: dict, headers: dict,
                 timeout: float) -> Iterator[str]:
    """POST and yield the response body one line at a time as it arrives."""
    req = _request(url, payload, headers)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            for raw in resp:
                yield raw.decode("utf-8", "replace").rstrip("\r\n")
    except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8", "replace")[:500]
        raise ProviderError(f"HTTP {e.code} from {url}: {body}") from e
    except (urllib.error.URLError, TimeoutError, OSError) as e:
        raise ProviderError(f"Cannot reach {url}: {e}") from e


def _sse_data(lines: Iterator[str]) -> Iterator[str]:
    """Yield the data payload of each server-sent event in `lines`.

    Event/id/comment lines are ignored, an event split over several data:
    lines is rejoined, and the OpenAI-style [DONE] sentinel ends the stream.
    """
    data: List[str] = []
    for line in lines:
        if not line.strip():
            if data:
                payload, data = "\n".join(data), []
                yield payload
                if payload == "[DONE]":
                    return
        elif line.startswith("data:"):
            data.append(line[len("data:"):].lstrip(" "))
    if data:
        yield "\n".join(data)


def _loads(payload: str) -> dict:
    """Parse one streamed JSON payload; {} for keepalives/garbage lines."""
    try:
        out = json.loads(payload)
    except ValueError:
        return {}
    return out if isinstance(out, dict) else {}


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

    def stream(self, messages: List[Message], system: str) -> Iterator[str]:
        """Yield reply text as it is generated.

        Providers without native streaming inherit this fallback, which
        yields the whole chat() reply as a single chunk.
        """
        text = self.chat(messages, system)
        if text:
            yield text


class ClaudeProvider(Provider):
    name, label = "claude", "Claude (Anthropic)"

    def available(self) -> bool:
        return bool(self.s.anthropic_key)

    def _call(self, messages, system, stream):
        payload = {"model": self.s.anthropic_model, "max_tokens": 4096,
                   "system": system, "messages": messages}
        if stream:
            payload["stream"] = True
        return ("https://api.anthropic.com/v1/messages", payload,
                {"x-api-key": self.s.anthropic_key,
                 "anthropic-version": "2023-06-01"})

    def chat(self, messages, system):
        out = _post(*self._call(messages, system, stream=False),
                    self.s.timeout)
        parts = [b.get("text", "") for b in out.get("content", [])
                 if b.get("type") == "text"]
        return "".join(parts).strip()

    def stream(self, messages, system):
        lines = _post_stream(*self._call(messages, system, stream=True),
                             self.s.timeout)
        finished = False
        for payload in _sse_data(lines):
            event = _loads(payload)
            if event.get("type") == "message_stop":
                finished = True
                break
            if event.get("type") == "error":
                error = event.get("error") or {}
                message = (error.get("message") if isinstance(error, dict)
                           else str(error))
                raise ProviderError(f"Claude stream error: {message}")
            if event.get("type") != "content_block_delta":
                continue
            delta = event.get("delta") or {}
            if delta.get("type") == "text_delta" and delta.get("text"):
                yield delta["text"]
        if not finished:
            raise ProviderError(
                "Claude stream ended before message_stop; "
                "the reply may be truncated")


class OpenAICompatibleProvider(Provider):
    """ChatGPT, or any OpenAI-compatible server (LM Studio, llama.cpp, vLLM)."""

    def __init__(self, settings, *, name, label, base, key, model, local):
        super().__init__(settings)
        self.name, self.label, self.local = name, label, local
        self.base, self.key, self.model = base.rstrip("/"), key, model

    def available(self) -> bool:
        return bool(self.base) and (self.local or bool(self.key))

    def _call(self, messages, system, stream):
        headers = {"Authorization": f"Bearer {self.key}"} if self.key else {}
        payload = {"model": self.model,
                   "messages": [{"role": "system", "content": system}]
                   + messages}
        if stream:
            payload["stream"] = True
        return f"{self.base}/chat/completions", payload, headers

    def chat(self, messages, system):
        out = _post(*self._call(messages, system, stream=False),
                    self.s.timeout)
        try:
            return out["choices"][0]["message"]["content"].strip()
        except (KeyError, IndexError, AttributeError) as e:
            raise ProviderError(f"Unexpected reply from {self.label}") from e

    def stream(self, messages, system):
        lines = _post_stream(*self._call(messages, system, stream=True),
                             self.s.timeout)
        finished = False
        for payload in _sse_data(lines):
            if payload == "[DONE]":
                finished = True
                break
            event = _loads(payload)
            if event.get("error"):
                error = event["error"]
                message = (error.get("message") if isinstance(error, dict)
                           else str(error))
                raise ProviderError(f"{self.label} stream error: {message}")
            choices = event.get("choices") or []
            if not choices or not isinstance(choices[0], dict):
                continue
            delta = choices[0].get("delta") or {}
            if not isinstance(delta, dict):
                continue
            content = delta.get("content")
            if isinstance(content, str) and content:
                yield content
        if not finished:
            raise ProviderError(
                f"{self.label} stream ended before [DONE]; "
                "the reply may be truncated")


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

    def _call(self, messages, system, stream):
        return (f"{self.s.ollama_host.rstrip('/')}/api/chat",
                {"model": self.s.ollama_model, "stream": stream,
                 "messages": [{"role": "system", "content": system}]
                 + messages},
                {})

    def chat(self, messages, system):
        out = _post(*self._call(messages, system, stream=False),
                    self.s.timeout)
        return out.get("message", {}).get("content", "").strip()

    def stream(self, messages, system):
        lines = _post_stream(*self._call(messages, system, stream=True),
                             self.s.timeout)
        for line in lines:
            if not line.strip():
                continue
            event = _loads(line)
            if event.get("error"):
                raise ProviderError(
                    f"Ollama stream error: {event['error']}")
            content = (event.get("message") or {}).get("content", "")
            if content:
                yield content
            if event.get("done"):
                return
        raise ProviderError(
            "Ollama stream ended before done; "
            "the reply may be truncated")


def build_providers(settings: Settings) -> Dict[str, Provider]:
    providers: Dict[str, Provider] = {
        "claude": ClaudeProvider(settings),
        "openai": OpenAICompatibleProvider(
            settings, name="openai", label="ChatGPT (OpenAI)",
            base=settings.openai_base, key=settings.openai_key,
            model=settings.openai_model, local=False),
        "gemini": GeminiProvider(settings),
        "local": OllamaProvider(settings),
    }
    if settings.local_openai_base:
        providers["local-server"] = OpenAICompatibleProvider(
            settings, name="local-server", label="Local LLM (OpenAI-compatible)",
            base=settings.local_openai_base, key="",
            model=settings.local_openai_model, local=True)
    return providers
