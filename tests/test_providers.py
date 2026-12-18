import os
import unittest
from unittest import mock

from friday.config import Settings
from friday.providers import build_providers
from friday.router import ROUTES, Friday


def make_settings(**overrides):
    values = dict(
        anthropic_key="",
        anthropic_model="claude-test",
        openai_key="",
        openai_model="openai-test",
        openai_base="https://api.openai.com/v1",
        gemini_key="",
        gemini_model="gemini-test",
        groq_key="",
        groq_model="groq-test-model",
        ollama_host="http://127.0.0.1:11434",
        ollama_model="local-test",
        local_openai_base="",
        local_openai_model="local-model",
        timeout=10.0,
        system_prompt="system",
    )
    values.update(overrides)
    return Settings(**values)


class GroqProviderTests(unittest.TestCase):
    def test_groq_registered_but_unavailable_without_key(self):
        groq = build_providers(make_settings())["groq"]
        self.assertFalse(groq.available())
        self.assertFalse(groq.local)

    def test_groq_available_with_key(self):
        groq = build_providers(make_settings(groq_key="test-key"))["groq"]
        self.assertTrue(groq.available())
        self.assertEqual(groq.name, "groq")
        self.assertEqual(groq.base, "https://api.groq.com/openai/v1")
        self.assertEqual(groq.model, "groq-test-model")

    def test_groq_chat_posts_to_groq_with_bearer_key(self):
        groq = build_providers(make_settings(groq_key="test-key"))["groq"]
        reply = {"choices": [{"message": {"content": "  hello from groq  "}}]}
        with mock.patch("friday.providers._post", return_value=reply) as post:
            text = groq.chat([{"role": "user", "content": "hi"}], "system")
        self.assertEqual(text, "hello from groq")
        url, payload, headers, timeout = post.call_args.args
        self.assertEqual(url, "https://api.groq.com/openai/v1/chat/completions")
        self.assertEqual(payload["model"], "groq-test-model")
        self.assertEqual(payload["messages"][0],
                         {"role": "system", "content": "system"})
        self.assertEqual(payload["messages"][1],
                         {"role": "user", "content": "hi"})
        self.assertEqual(headers, {"Authorization": "Bearer test-key"})
        self.assertEqual(timeout, 10.0)

    def test_groq_settings_from_env(self):
        env = {"GROQ_API_KEY": "env-key", "FRIDAY_GROQ_MODEL": "env-model"}
        with mock.patch.dict(os.environ, env, clear=True), \
                mock.patch("friday.config.load_env"):
            settings = Settings.from_env()
        self.assertEqual(settings.groq_key, "env-key")
        self.assertEqual(settings.groq_model, "env-model")

    def test_groq_default_model(self):
        with mock.patch.dict(os.environ, {}, clear=True), \
                mock.patch("friday.config.load_env"):
            settings = Settings.from_env()
        self.assertEqual(settings.groq_key, "")
        self.assertEqual(settings.groq_model, "openai/gpt-oss-120b")

    def test_groq_in_every_route(self):
        for kind, route in ROUTES.items():
            self.assertIn("groq", route, kind)
        # Groq is fast, so it is the first cloud provider for quick questions.
        quick = ROUTES["quick"]
        self.assertLess(quick.index("groq"), quick.index("gemini"))

    def test_private_mode_excludes_groq(self):
        providers = build_providers(make_settings(groq_key="test-key"))
        friday = Friday(providers, "system")
        # Avoid probing a real Ollama server in the test.
        with mock.patch.object(providers["local"], "available",
                               return_value=False):
            self.assertIn("groq", friday.available())
            self.assertNotIn("groq", friday.available(local_only=True))


if __name__ == "__main__":
    unittest.main()
