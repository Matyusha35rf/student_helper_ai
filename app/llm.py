"""Multi-provider LLM router with automatic rate-limit fallback."""

from dataclasses import dataclass
import logging
import time
from typing import Awaitable, Callable

from google import genai
from google.genai import types as genai_types
from groq import AsyncGroq

from app.config import Settings
from app.storage import ChatMessage

logger = logging.getLogger(__name__)


class AllProvidersExhaustedError(RuntimeError):
    """Raised when every configured AI model fails or is in cooldown."""


@dataclass(frozen=True, slots=True)
class GenerationResult:
    """LLM completion text along with the provider/model that served it."""

    text: str
    provider: str
    model: str


@dataclass(frozen=True, slots=True)
class ModelTarget:
    """Single executable model entry in the fallback chain."""

    provider: str
    model: str
    invoke: Callable[[str, list[ChatMessage]], Awaitable[str]]


def is_rate_limit_error(exc: Exception) -> bool:
    """Detect HTTP 429 / quota / token-rate errors across provider SDKs."""
    status_code = getattr(exc, "status_code", None) or getattr(exc, "code", None)
    if status_code == 429:
        return True
    text = f"{type(exc).__name__}: {exc}".lower()
    markers = ("429", "rate limit", "rate_limit", "resource_exhausted", "quota", "too many requests")
    return any(marker in text for marker in markers)


class LLMRouter:
    """Routes chat requests across free models with cooldowns on rate limits."""

    def __init__(
        self,
        targets: list[ModelTarget],
        cooldown_seconds: int = 60,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if not targets:
            raise ValueError("LLMRouter requires at least one ModelTarget.")
        self._targets = targets
        self._cooldown_seconds = cooldown_seconds
        self._clock = clock
        self._cooldown_until: dict[tuple[str, str], float] = {}

    @property
    def target_names(self) -> list[str]:
        """Return human-readable `provider:model` labels in fallback order."""
        return [f"{t.provider}:{t.model}" for t in self._targets]

    async def generate(self, system_prompt: str, messages: list[ChatMessage]) -> GenerationResult:
        """Try active targets in priority order, falling back on any error."""
        now = self._clock()
        last_error: Exception | None = None

        active = [
            t for t in self._targets if self._cooldown_until.get((t.provider, t.model), 0.0) <= now
        ]
        # If every target is cooling down, try the one closest to expiry rather than failing immediately.
        candidates = active or sorted(
            self._targets,
            key=lambda t: self._cooldown_until.get((t.provider, t.model), 0.0),
        )

        for target in candidates:
            key = (target.provider, target.model)
            try:
                reply = (await target.invoke(system_prompt, messages)).strip()
                if not reply:
                    raise RuntimeError(f"Empty response from {target.provider}:{target.model}")
                self._cooldown_until.pop(key, None)
                return GenerationResult(text=reply, provider=target.provider, model=target.model)
            except Exception as exc:  # noqa: BLE001
                last_error = exc
                cooldown = (
                    self._cooldown_seconds if is_rate_limit_error(exc) else min(15, self._cooldown_seconds)
                )
                self._cooldown_until[key] = self._clock() + cooldown
                logger.warning(
                    "LLM target %s:%s failed (%s); cooling down for %ss",
                    target.provider,
                    target.model,
                    exc,
                    cooldown,
                )

        raise AllProvidersExhaustedError("All AI providers failed or reached rate limits.") from last_error


def build_llm_router(settings: Settings) -> LLMRouter:
    """Create an `LLMRouter` prioritizing high-quota Groq models, then Gemini."""
    targets: list[ModelTarget] = []

    if settings.groq_api_key:
        groq_client = AsyncGroq(api_key=settings.groq_api_key)
        for model_name in settings.groq_models:
            targets.append(_make_groq_target(groq_client, model_name, settings.max_output_tokens))

    if settings.gemini_api_key:
        gemini_client = genai.Client(api_key=settings.gemini_api_key)
        for model_name in settings.gemini_models:
            targets.append(_make_gemini_target(gemini_client, model_name, settings.max_output_tokens))

    return LLMRouter(targets=targets, cooldown_seconds=settings.provider_cooldown_seconds)


DEFAULT_TEMPERATURE = 0.5


def _make_groq_target(client: AsyncGroq, model_name: str, max_output_tokens: int) -> ModelTarget:
    async def _call(system_prompt: str, messages: list[ChatMessage]) -> str:
        payload = [{"role": "system", "content": system_prompt}]
        payload.extend({"role": msg.role, "content": msg.content} for msg in messages)
        completion = await client.chat.completions.create(
            model=model_name,
            messages=payload,
            temperature=DEFAULT_TEMPERATURE,
            max_tokens=max_output_tokens,
        )
        return completion.choices[0].message.content or ""

    return ModelTarget(provider="groq", model=model_name, invoke=_call)


def _make_gemini_target(
    client: genai.Client, model_name: str, max_output_tokens: int
) -> ModelTarget:
    async def _call(system_prompt: str, messages: list[ChatMessage]) -> str:
        contents = [
            genai_types.Content(
                role="model" if msg.role == "assistant" else "user",
                parts=[genai_types.Part.from_text(text=msg.content)],
            )
            for msg in messages
        ]
        response = await client.aio.models.generate_content(
            model=model_name,
            contents=contents,
            config=genai_types.GenerateContentConfig(
                system_instruction=system_prompt,
                temperature=DEFAULT_TEMPERATURE,
                max_output_tokens=max_output_tokens,
            ),
        )
        return response.text or ""

    return ModelTarget(provider="gemini", model=model_name, invoke=_call)
