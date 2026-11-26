"""Application entry point supporting both local polling and cloud webhooks."""

import asyncio
import logging

from aiogram import Bot, Dispatcher
from aiogram.types import BotCommand
from aiogram.webhook.aiohttp_server import SimpleRequestHandler, setup_application
from aiohttp import web

from app.config import Settings, load_settings
from app.handlers import create_router
from app.llm import build_llm_router
from app.storage import Storage

logger = logging.getLogger(__name__)


async def _configure_commands(bot: Bot) -> None:
    await bot.set_my_commands(
        [
            BotCommand(command="start", description="Запустить бота и посмотреть статус"),
            BotCommand(command="mode", description="Выбрать режим (учёба / поддержка / план)"),
            BotCommand(command="reset", description="Очистить историю диалога"),
            BotCommand(command="stats", description="Остаток сообщений на сегодня"),
            BotCommand(command="help", description="Справка по командам"),
        ]
    )


def _create_bot_and_dispatcher(settings: Settings) -> tuple[Bot, Dispatcher, Storage]:
    storage = Storage(settings.db_path)
    llm = build_llm_router(settings)
    logger.info("Configured LLM fallback chain: %s", ", ".join(llm.target_names))

    bot = Bot(token=settings.bot_token)
    dp = Dispatcher()
    dp.include_router(create_router(settings, storage, llm))
    return bot, dp, storage


async def _run_polling(settings: Settings) -> None:
    bot, dp, storage = _create_bot_and_dispatcher(settings)
    try:
        await bot.delete_webhook(drop_pending_updates=False)
        await _configure_commands(bot)
        logger.info("Starting bot in polling mode...")
        await dp.start_polling(bot)
    finally:
        storage.close()
        await bot.session.close()


def _run_webhook(settings: Settings) -> None:
    bot, dp, storage = _create_bot_and_dispatcher(settings)
    webhook_full_url = f"{settings.webhook_url}{settings.webhook_path}"

    async def on_startup(app: web.Application) -> None:  # noqa: ARG001
        await _configure_commands(bot)
        await bot.set_webhook(
            url=webhook_full_url,
            secret_token=settings.webhook_secret,
        )
        logger.info("Webhook set to %s", webhook_full_url)

    async def on_shutdown(app: web.Application) -> None:  # noqa: ARG001
        storage.close()
        await bot.session.close()

    async def healthcheck(request: web.Request) -> web.Response:  # noqa: ARG001
        return web.Response(text="ok")

    app = web.Application()
    app.router.add_get("/", healthcheck)
    app.router.add_get("/health", healthcheck)

    dp.startup.register(on_startup)
    dp.shutdown.register(on_shutdown)

    handler = SimpleRequestHandler(
        dispatcher=dp,
        bot=bot,
        secret_token=settings.webhook_secret,
    )
    handler.register(app, path=settings.webhook_path)
    setup_application(app, dp, bot=bot)

    logger.info("Starting webhook server on 0.0.0.0:%s", settings.port)
    web.run_app(app, host="0.0.0.0", port=settings.port)


def main() -> None:
    """Initialize logging, load settings, and run polling or webhook server."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    settings = load_settings(require_bot_token=True)
    if settings.webhook_url:
        _run_webhook(settings)
    else:
        asyncio.run(_run_polling(settings))
