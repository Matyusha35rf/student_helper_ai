"""Configuration loading for the student support Telegram bot."""

from dataclasses import dataclass
import hashlib
import os

from dotenv import load_dotenv


def _split_csv(value: str, default: tuple[str, ...]) -> tuple[str, ...]:
    items = tuple(item.strip() for item in value.split(",") if item.strip())
    return items or default


@dataclass(frozen=True, slots=True)
class Settings:
    """Runtime settings loaded from environment variables."""

    bot_token: str
    groq_api_key: str | None
    gemini_api_key: str | None
    groq_models: tuple[str, ...]
    gemini_models: tuple[str, ...]
    daily_user_limit: int
    max_history_messages: int
    max_output_tokens: int
    max_input_chars: int
    provider_cooldown_seconds: int
    db_path: str
    webhook_url: str | None
    webhook_path: str
    webhook_secret: str | None
    port: int


def load_settings(require_bot_token: bool = True) -> Settings:
    """Load settings from `.env` and process environment."""
    load_dotenv()

    bot_token = os.getenv("BOT_TOKEN", "").strip()
    if require_bot_token and not bot_token:
        raise RuntimeError("BOT_TOKEN is required. Set it in .env or environment variables.")

    groq_api_key = os.getenv("GROQ_API_KEY", "").strip() or None
    gemini_api_key = os.getenv("GEMINI_API_KEY", "").strip() or None
    if require_bot_token and not (groq_api_key or gemini_api_key):
        raise RuntimeError("Provide at least one AI key: GROQ_API_KEY or GEMINI_API_KEY.")

    webhook_url = os.getenv("WEBHOOK_URL", "").strip().rstrip("/") or None
    if not webhook_url:
        render_url = os.getenv("RENDER_EXTERNAL_URL", "").strip().rstrip("/")
        koyeb_domain = os.getenv("KOYEB_PUBLIC_DOMAIN", "").strip().strip("/")
        if render_url:
            webhook_url = render_url
        elif koyeb_domain:
            webhook_url = f"https://{koyeb_domain}"

    webhook_path = os.getenv("WEBHOOK_PATH", "/webhook").strip() or "/webhook"
    if not webhook_path.startswith("/"):
        webhook_path = "/" + webhook_path

    webhook_secret = os.getenv("WEBHOOK_SECRET", "").strip() or None
    if webhook_url and not webhook_secret and bot_token:
        # Derive a stable Telegram-compatible secret token so /webhook rejects spoofed requests.
        webhook_secret = hashlib.sha256(f"tg-webhook:{bot_token}".encode()).hexdigest()[:32]

    return Settings(
        bot_token=bot_token,
        groq_api_key=groq_api_key,
        gemini_api_key=gemini_api_key,
        groq_models=_split_csv(
            os.getenv("GROQ_MODELS", ""),
            ("llama-3.1-8b-instant", "llama-3.3-70b-versatile"),
        ),
        gemini_models=_split_csv(
            os.getenv("GEMINI_MODELS", ""),
            ("gemini-3.5-flash-lite", "gemini-3.8-flash"),
        ),
        daily_user_limit=max(1, int(os.getenv("DAILY_USER_LIMIT", "30"))),
        max_history_messages=max(2, int(os.getenv("MAX_HISTORY_MESSAGES", "8"))),
        max_output_tokens=max(128, int(os.getenv("MAX_OUTPUT_TOKENS", "650"))),
        max_input_chars=max(200, int(os.getenv("MAX_INPUT_CHARS", "2500"))),
        provider_cooldown_seconds=max(5, int(os.getenv("PROVIDER_COOLDOWN_SECONDS", "60"))),
        db_path=os.getenv("DB_PATH", "data/bot.db").strip() or "data/bot.db",
        webhook_url=webhook_url,
        webhook_path=webhook_path,
        webhook_secret=webhook_secret,
        port=int(os.getenv("PORT", "8080")),
    )
