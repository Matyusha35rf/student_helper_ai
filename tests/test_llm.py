"""Unit tests for the multi-provider LLM fallback router."""

import os
import tempfile
import unittest
from unittest.mock import patch

from app.config import load_settings
from app.handlers import format_telegram_html, split_telegram_text
from app.llm import AllProvidersExhaustedError, LLMRouter, ModelTarget, is_rate_limit_error
from app.storage import ChatMessage


class FakeRateLimitError(Exception):
    status_code = 429


class FakeClock:
    def __init__(self) -> None:
        self.now = 100.0

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


class LLMRouterTests(unittest.IsolatedAsyncioTestCase):
    async def test_falls_back_on_rate_limit_and_respects_cooldown(self) -> None:
        clock = FakeClock()
        calls: list[str] = []

        async def fail_primary(system: str, msgs: list[ChatMessage]) -> str:  # noqa: ARG001
            calls.append("primary")
            raise FakeRateLimitError("429 Too Many Requests")

        async def ok_backup(system: str, msgs: list[ChatMessage]) -> str:  # noqa: ARG001
            calls.append("backup")
            return "Держись, всё получится!"

        router = LLMRouter(
            targets=[
                ModelTarget("groq", "llama-3.1-8b-instant", fail_primary),
                ModelTarget("gemini", "gemini-3.5-flash-lite", ok_backup),
            ],
            cooldown_seconds=60,
            clock=clock,
        )

        msg = [ChatMessage(role="user", content="Устал перед сессией")]
        first = await router.generate("sys", msg)
        self.assertEqual(first.provider, "gemini")
        self.assertEqual(first.text, "Держись, всё получится!")

        # Second call within cooldown should skip primary completely.
        calls.clear()
        second = await router.generate("sys", msg)
        self.assertEqual(second.provider, "gemini")
        self.assertEqual(calls, ["backup"])

        # After cooldown expires, primary is tried again.
        clock.advance(61.0)
        calls.clear()
        await router.generate("sys", msg)
        self.assertEqual(calls, ["primary", "backup"])

    async def test_raises_when_all_providers_fail(self) -> None:
        async def fail(system: str, msgs: list[ChatMessage]) -> str:  # noqa: ARG001
            raise RuntimeError("boom")

        router = LLMRouter(
            targets=[ModelTarget("groq", "m1", fail), ModelTarget("gemini", "m2", fail)],
            cooldown_seconds=30,
        )
        with self.assertRaises(AllProvidersExhaustedError):
            await router.generate("sys", [ChatMessage(role="user", content="hi")])

    def test_rate_limit_detection_and_message_splitting(self) -> None:
        self.assertTrue(is_rate_limit_error(FakeRateLimitError("limit")))
        self.assertTrue(is_rate_limit_error(RuntimeError("RESOURCE_EXHAUSTED: quota")))
        self.assertFalse(is_rate_limit_error(ValueError("bad input")))

        chunks = split_telegram_text("абв\nгде\nжзи", chunk_size=7)
        self.assertEqual(chunks, ["абв\nгде", "жзи"])

        rendered = format_telegram_html("1. **Остановись.** И *подыши*, `2 * 3 < 7`")
        self.assertEqual(rendered, "1. <b>Остановись.</b> И <i>подыши</i>, <code>2 * 3 &lt; 7</code>")

    def test_cloud_env_autodetects_webhook(self) -> None:
        cases = [
            (
                {
                    "BOT_TOKEN": "123:ABC",
                    "GROQ_API_KEY": "gsk_test",
                    "RENDER_EXTERNAL_URL": "https://student-helper.onrender.com/",
                    "PORT": "10000",
                },
                "https://student-helper.onrender.com",
                10000,
            ),
            (
                {
                    "BOT_TOKEN": "123:ABC",
                    "GROQ_API_KEY": "gsk_test",
                    "KOYEB_PUBLIC_DOMAIN": "my-bot.koyeb.app",
                    "PORT": "8000",
                },
                "https://my-bot.koyeb.app",
                8000,
            ),
        ]
        for env, expected_url, expected_port in cases:
            with tempfile.TemporaryDirectory() as tmpdir, patch.dict(os.environ, env, clear=True):
                old_cwd = os.getcwd()
                try:
                    os.chdir(tmpdir)
                    settings = load_settings(require_bot_token=True)
                finally:
                    os.chdir(old_cwd)
            self.assertEqual(settings.webhook_url, expected_url)
            self.assertEqual(settings.port, expected_port)
            self.assertIsNotNone(settings.webhook_secret)


if __name__ == "__main__":
    unittest.main()
