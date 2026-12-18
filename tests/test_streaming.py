import io
import json
import unittest
from contextlib import redirect_stdout
from unittest import mock

from friday import cli
from friday.config import Settings
from friday.providers import (
    ClaudeProvider,
    GeminiProvider,
    OllamaProvider,
    OpenAICompatibleProvider,
    Provider,
    ProviderError,
)
from friday.router import Friday

MESSAGES = [{"role": "user", "content": "hi"}]


def make_settings():
    return Settings(
        anthropic_key="test-key", anthropic_model="claude-test",
        openai_key="test-key", openai_model="gpt-test",
        openai_base="https://example.test/v1",
        gemini_key="test-key", gemini_model="gemini-test",
        ollama_host="http://127.0.0.1:11434", ollama_model="llama-test",
        local_openai_base="", local_openai_model="local-test",
        timeout=5, system_prompt="system",
    )


def sse(*events):
    lines = []
    for event in events:
        if isinstance(event, str):
            lines += [f"data: {event}", ""]
        else:
            lines += [f"event: {event.get('type', 'message')}",
                      f"data: {json.dumps(event)}", ""]
    return lines


class ProviderStreamTests(unittest.TestCase):
    def test_claude_stream_yields_text_deltas(self):
        lines = sse(
            {"type": "message_start", "message": {"id": "msg_1"}},
            {"type": "ping"},
            {"type": "content_block_delta", "index": 0,
             "delta": {"type": "text_delta", "text": "Hel"}},
            {"type": "content_block_delta", "index": 0,
             "delta": {"type": "input_json_delta", "partial_json": "{}"}},
            {"type": "content_block_delta", "index": 0,
             "delta": {"type": "text_delta", "text": "lo"}},
            {"type": "message_stop"},
        )
        provider = ClaudeProvider(make_settings())
        with mock.patch("friday.providers._post_stream",
                        return_value=iter(lines)) as post:
            self.assertEqual(list(provider.stream(MESSAGES, "system")),
                             ["Hel", "lo"])
        url, payload, headers = post.call_args.args[:3]
        self.assertEqual(url, "https://api.anthropic.com/v1/messages")
        self.assertTrue(payload["stream"])
        self.assertEqual(headers["x-api-key"], "test-key")

    def test_claude_stream_error_event(self):
        lines = sse({"type": "error",
                     "error": {"type": "overloaded_error",
                               "message": "Overloaded"}})
        provider = ClaudeProvider(make_settings())
        with mock.patch("friday.providers._post_stream",
                        return_value=iter(lines)):
            with self.assertRaisesRegex(ProviderError, "Overloaded"):
                list(provider.stream(MESSAGES, "system"))

    def test_openai_stream_yields_delta_content_until_done(self):
        lines = sse(
            {"choices": [{"delta": {"role": "assistant", "content": ""}}]},
            {"choices": [{"delta": {"content": "Hel"}}]},
            {"choices": [{"delta": {"content": None}}]},
            {"choices": [{"delta": {"content": "lo"}}]},
            "[DONE]",
            {"choices": [{"delta": {"content": "ignored"}}]},
        )
        settings = make_settings()
        provider = OpenAICompatibleProvider(
            settings, name="openai", label="ChatGPT (OpenAI)",
            base=settings.openai_base, key=settings.openai_key,
            model=settings.openai_model, local=False)
        with mock.patch("friday.providers._post_stream",
                        return_value=iter(lines)) as post:
            self.assertEqual(list(provider.stream(MESSAGES, "system")),
                             ["Hel", "lo"])
        url, payload, headers = post.call_args.args[:3]
        self.assertEqual(url, "https://example.test/v1/chat/completions")
        self.assertTrue(payload["stream"])
        self.assertEqual(payload["messages"][0],
                         {"role": "system", "content": "system"})
        self.assertEqual(headers["Authorization"], "Bearer test-key")

    def test_openai_stream_error_payload(self):
        lines = sse({"error": {"message": "bad model"}})
        settings = make_settings()
        provider = OpenAICompatibleProvider(
            settings, name="openai", label="ChatGPT (OpenAI)",
            base=settings.openai_base, key=settings.openai_key,
            model=settings.openai_model, local=False)
        with mock.patch("friday.providers._post_stream",
                        return_value=iter(lines)):
            with self.assertRaisesRegex(ProviderError, "bad model"):
                list(provider.stream(MESSAGES, "system"))

    def test_ollama_stream_yields_ndjson_content(self):
        lines = [
            json.dumps({"message": {"role": "assistant", "content": "Hel"},
                        "done": False}),
            "",
            json.dumps({"message": {"role": "assistant", "content": "lo"},
                        "done": True}),
            json.dumps({"message": {"content": "ignored"}, "done": True}),
        ]
        provider = OllamaProvider(make_settings())
        with mock.patch("friday.providers._post_stream",
                        return_value=iter(lines)) as post:
            self.assertEqual(list(provider.stream(MESSAGES, "system")),
                             ["Hel", "lo"])
        url, payload, _ = post.call_args.args[:3]
        self.assertEqual(url, "http://127.0.0.1:11434/api/chat")
        self.assertTrue(payload["stream"])

    def test_ollama_stream_error_payload(self):
        provider = OllamaProvider(make_settings())
        lines = [json.dumps({"error": "no model"})]
        with mock.patch("friday.providers._post_stream",
                        return_value=iter(lines)):
            with self.assertRaisesRegex(ProviderError, "no model"):
                list(provider.stream(MESSAGES, "system"))

    def test_claude_stream_without_message_stop_raises(self):
        lines = sse(
            {"type": "content_block_delta", "index": 0,
             "delta": {"type": "text_delta", "text": "Hel"}},
        )
        provider = ClaudeProvider(make_settings())
        with mock.patch("friday.providers._post_stream",
                        return_value=iter(lines)):
            with self.assertRaisesRegex(ProviderError, "message_stop"):
                list(provider.stream(MESSAGES, "system"))

    def test_openai_stream_without_done_raises(self):
        lines = sse({"choices": [{"delta": {"content": "Hel"}}]})
        settings = make_settings()
        provider = OpenAICompatibleProvider(
            settings, name="openai", label="ChatGPT (OpenAI)",
            base=settings.openai_base, key=settings.openai_key,
            model=settings.openai_model, local=False)
        with mock.patch("friday.providers._post_stream",
                        return_value=iter(lines)):
            with self.assertRaisesRegex(ProviderError, r"\[DONE\]"):
                list(provider.stream(MESSAGES, "system"))

    def test_ollama_stream_without_done_raises(self):
        lines = [json.dumps({"message": {"content": "Hel"},
                             "done": False})]
        provider = OllamaProvider(make_settings())
        with mock.patch("friday.providers._post_stream",
                        return_value=iter(lines)):
            with self.assertRaisesRegex(ProviderError, "before done"):
                list(provider.stream(MESSAGES, "system"))

    def test_gemini_stream_falls_back_to_single_chunk(self):
        provider = GeminiProvider(make_settings())
        reply = {"candidates": [{"content": {"parts": [{"text": "hello"}]}}]}
        with mock.patch("friday.providers._post", return_value=reply) as post:
            self.assertEqual(list(provider.stream(MESSAGES, "system")),
                             ["hello"])
        self.assertNotIn("stream", post.call_args.args[1])

    def test_chat_payloads_unchanged(self):
        settings = make_settings()
        claude_reply = {"content": [{"type": "text", "text": " hi "}]}
        with mock.patch("friday.providers._post",
                        return_value=claude_reply) as post:
            self.assertEqual(
                ClaudeProvider(settings).chat(MESSAGES, "system"), "hi")
        self.assertNotIn("stream", post.call_args.args[1])

        ollama_reply = {"message": {"content": " hi "}}
        with mock.patch("friday.providers._post",
                        return_value=ollama_reply) as post:
            self.assertEqual(
                OllamaProvider(settings).chat(MESSAGES, "system"), "hi")
        self.assertFalse(post.call_args.args[1]["stream"])


class StreamingFake(Provider):
    def __init__(self, name, chunks=(), answer="", fail_at=None,
                 local=False):
        self.name, self.label, self.local = name, name, local
        self.chunks, self.answer, self.fail_at = list(chunks), answer, fail_at
        self.chat_calls = self.stream_calls = 0

    def available(self):
        return True

    def chat(self, messages, system):
        self.chat_calls += 1
        return self.answer or "".join(self.chunks) or f"{self.name} says hi"

    def stream(self, messages, system):
        self.stream_calls += 1
        for i, chunk in enumerate(self.chunks):
            if self.fail_at == i:
                raise ProviderError(f"{self.name} down")
            yield chunk
        if self.fail_at == len(self.chunks):
            raise ProviderError(f"{self.name} down")


class RouterStreamTests(unittest.TestCase):
    def test_streams_chunks_and_keeps_history(self):
        friday = Friday(
            {"local": StreamingFake("local", ["Hel", "lo"], local=True)},
            "system")
        chunks, providers = [], []
        reply = friday.ask("hello", on_chunk=chunks.append,
                           on_provider=providers.append)
        self.assertEqual(chunks, ["Hel", "lo"])
        self.assertEqual(providers, ["local"])
        self.assertEqual((reply.text, reply.provider), ("Hello", "local"))
        self.assertEqual(friday.history[-1],
                         {"role": "assistant", "content": "Hello"})

    def test_fallback_when_stream_fails_before_text(self):
        friday = Friday(
            {"claude": StreamingFake("claude", fail_at=0),
             "openai": StreamingFake("openai", ["ok"])},
            "system")
        chunks, providers = [], []
        reply = friday.ask("debug this function", on_chunk=chunks.append,
                           on_provider=providers.append)
        self.assertEqual(reply.provider, "openai")
        self.assertEqual(chunks, ["ok"])
        self.assertEqual(providers, ["openai"])
        self.assertTrue(any("claude" in n for n in reply.notes))

    def test_fallback_when_stream_is_empty(self):
        friday = Friday(
            {"claude": StreamingFake("claude", ["  "]),
             "openai": StreamingFake("openai", ["ok"])},
            "system")
        chunks = []
        reply = friday.ask("debug this function", on_chunk=chunks.append)
        self.assertEqual(reply.provider, "openai")
        self.assertEqual(chunks, ["ok"])

    def test_mid_stream_failure_does_not_fall_back(self):
        backup = StreamingFake("openai", ["backup"])
        friday = Friday(
            {"claude": StreamingFake("claude", ["partial"], fail_at=1),
             "openai": backup},
            "system")
        chunks = []
        with self.assertRaisesRegex(ProviderError, "cut off"):
            friday.ask("debug this function", on_chunk=chunks.append)
        self.assertEqual(chunks, ["partial"])
        self.assertEqual(backup.stream_calls, 0)
        self.assertEqual(friday.history, [])

    def test_council_does_not_stream(self):
        claude = StreamingFake("claude", ["streamed"], answer="merged")
        gemini = StreamingFake("gemini", ["streamed"])
        friday = Friday({"claude": claude, "gemini": gemini}, "system")
        friday.set_mode("council")
        chunks, providers = [], []
        reply = friday.ask("what is the best way to learn math",
                           on_chunk=chunks.append,
                           on_provider=providers.append)
        self.assertEqual((claude.stream_calls, gemini.stream_calls), (0, 0))
        self.assertEqual(chunks, ["merged"])
        self.assertTrue(providers[0].startswith("council("))
        self.assertEqual(reply.text, "merged")


class CliStreamTests(unittest.TestCase):
    def make_friday(self):
        return Friday(
            {"local": StreamingFake("local", ["Hel", "lo"], local=True)},
            "system")

    def test_chat_prints_chunks_as_they_arrive(self):
        out = io.StringIO()
        with mock.patch("builtins.input", side_effect=["hello", "/exit"]):
            with redirect_stdout(out):
                cli.chat(self.make_friday())
        self.assertIn("friday [local] > Hello", out.getvalue())

    def test_ask_command_streams(self):
        out = io.StringIO()
        with mock.patch.object(cli, "create_friday",
                               return_value=self.make_friday()):
            with redirect_stdout(out):
                self.assertEqual(cli.main(["ask", "hello"]), 0)
        self.assertEqual(out.getvalue(), "Hello\n")


if __name__ == "__main__":
    unittest.main()
