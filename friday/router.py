"""The brain: picks the best model for each request, falls back when one
fails, and can run a "council" where several models answer and one merges
their answers into a single best reply.
"""
from __future__ import annotations

import re
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional

from .providers import Message, Provider, ProviderError

# Which provider is preferred for which kind of task (first = best fit).
ROUTES = {
    "code": ["claude", "openai", "gemini", "local-server", "local"],
    "research": ["gemini", "claude", "openai", "local-server", "local"],
    "creative": ["claude", "openai", "gemini", "local-server", "local"],
    "quick": ["local", "local-server", "gemini", "openai", "claude"],
    "general": ["claude", "openai", "gemini", "local-server", "local"],
}

_PATTERNS = {
    "code": r"\b(code|bug|error|function|python|javascript|sql|regex|script|"
            r"debug|compile|api|class|stack ?trace)\b|```",
    "research": r"\b(research|compare|summari[sz]e|explain|history|analy[sz]e|"
                r"sources?|latest|report|pros and cons)\b",
    "creative": r"\b(write|story|poem|essay|email|draft|rewrite|slogan|"
                r"caption|letter)\b",
}


def classify(text: str) -> str:
    lowered = text.lower()
    for kind, pattern in _PATTERNS.items():
        if re.search(pattern, lowered):
            return kind
    return "quick" if len(lowered.split()) <= 8 else "general"


@dataclass
class Reply:
    text: str
    provider: str
    kind: str
    notes: List[str] = field(default_factory=list)


class Friday:
    MODES = ("auto", "council", "private")

    def __init__(self, providers: Dict[str, Provider], system_prompt: str):
        self.providers = providers
        self.system = system_prompt
        self.history: List[Message] = []
        self.mode = "auto"  # auto | council | private | <provider name>

    # ---- helpers -------------------------------------------------------
    def available(self, local_only: bool = False) -> List[str]:
        return [n for n, p in self.providers.items()
                if p.available() and (p.local or not local_only)]

    def set_mode(self, mode: str) -> None:
        if mode not in self.MODES and mode not in self.providers:
            raise ValueError(
                f"Unknown mode '{mode}'. Use one of: "
                + ", ".join(list(self.MODES) + list(self.providers)))
        self.mode = mode

    def reset(self) -> None:
        self.history.clear()

    def _try_chain(self, order: List[str], messages: List[Message],
                   notes: List[str]) -> Optional[Reply]:
        for name in order:
            try:
                text = self.providers[name].chat(messages, self.system)
                if text:
                    return Reply(text, name, "", notes)
                notes.append(f"{name}: empty reply")
            except ProviderError as e:
                notes.append(f"{name}: {e}")
        return None

    def _try_chain_stream(self, order: List[str], messages: List[Message],
                          notes: List[str],
                          on_chunk: Callable[[str], None],
                          on_provider: Optional[Callable[[str], None]],
                          ) -> Optional[Reply]:
        """Like _try_chain, but forwards each chunk to on_chunk as it
        arrives. A provider that fails (or replies with nothing) before
        producing any text falls through to the next one; a failure after
        text has been shown is raised, since switching models mid-reply
        would garble what the user already read."""
        for name in order:
            chunks: List[str] = []
            shown = False
            try:
                stream = iter(self.providers[name].stream(messages,
                                                          self.system))
            except ProviderError as e:
                notes.append(f"{name}: {e}")
                continue
            while True:
                try:
                    chunk = next(stream)
                except StopIteration:
                    break
                except ProviderError as e:
                    if not shown:
                        notes.append(f"{name}: {e}")
                        break
                    raise ProviderError(
                        f"{name}: {e} (reply cut off)") from e
                if not chunk:
                    continue
                chunks.append(chunk)
                if not shown and not "".join(chunks).strip():
                    continue  # hold leading whitespace until real text
                if not shown:
                    shown = True
                    if on_provider is not None:
                        on_provider(name)
                    for held in chunks:
                        on_chunk(held)
                else:
                    on_chunk(chunk)
            text = "".join(chunks).strip()
            if text:
                return Reply(text, name, "", notes)
            if not shown:
                notes.append(f"{name}: empty reply")
        return None

    # ---- main entry point ---------------------------------------------
    def ask(self, prompt: str,
            on_chunk: Optional[Callable[[str], None]] = None,
            on_provider: Optional[Callable[[str], None]] = None) -> Reply:
        """Answer `prompt`, routing/falling back as usual.

        With on_chunk, the reply is streamed: on_chunk(text) is called with
        each piece as it is generated (on_provider(name) first, once the
        answering provider is known), and the full Reply is still returned.
        Council mode does not stream; on_chunk is called once with the
        merged answer.
        """
        messages = self.history + [{"role": "user", "content": prompt}]
        kind = classify(prompt)
        notes: List[str] = []

        if self.mode == "council":
            reply = self._council(messages, notes)
        else:
            local_only = self.mode == "private"
            ready = self.available(local_only=local_only)
            if self.mode in self.providers:
                order = [self.mode] + [n for n in ROUTES[kind]
                                       if n != self.mode]
                order = [n for n in order if n in ready]
            else:
                order = [n for n in ROUTES[kind] if n in ready]
            if not order:
                raise ProviderError(
                    "No model is available. Add an API key to .env or start "
                    "Ollama (see README).")
            if on_chunk is None:
                reply = self._try_chain(order, messages, notes)
            else:
                reply = self._try_chain_stream(order, messages, notes,
                                               on_chunk, on_provider)

        if reply is None:
            raise ProviderError("Every model failed:\n  " + "\n  ".join(notes))
        reply.kind = kind
        self.history += [{"role": "user", "content": prompt},
                         {"role": "assistant", "content": reply.text}]
        if on_chunk is not None and self.mode == "council":
            if on_provider is not None:
                on_provider(reply.provider)
            on_chunk(reply.text)
        return reply

    def _council(self, messages: List[Message], notes: List[str]) -> Optional[Reply]:
        members = self.available()
        if not members:
            return None
        with ThreadPoolExecutor(max_workers=len(members)) as pool:
            futures = {n: pool.submit(self.providers[n].chat, messages,
                                      self.system) for n in members}
        answers: Dict[str, str] = {}
        for name, fut in futures.items():
            try:
                text = fut.result()
                if text:
                    answers[name] = text
            except ProviderError as e:
                notes.append(f"{name}: {e}")
        if not answers:
            return None
        if len(answers) == 1:
            name, text = next(iter(answers.items()))
            return Reply(text, name, "", notes)

        question = messages[-1]["content"]
        drafts = "\n\n".join(f"### Answer from {n}\n{t}"
                             for n, t in answers.items())
        judge_prompt = (
            "Several AI models answered the same question. Combine them into "
            "one best final answer: keep what is correct, fix mistakes, drop "
            "repetition, and do not mention the individual models.\n\n"
            f"## Question\n{question}\n\n{drafts}")
        judge_order = [n for n in ("claude", "openai", "gemini",
                                   "local-server", "local") if n in answers]
        merged = self._try_chain(
            judge_order, [{"role": "user", "content": judge_prompt}], notes)
        if merged is None:
            name = judge_order[0]
            return Reply(answers[name], name, "", notes)
        merged.provider = "council(" + "+".join(answers) + ")"
        return merged
