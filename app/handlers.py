"""Telegram handlers for commands, mode selection, and student chat."""

import asyncio
import html
import logging
import re

from aiogram import F, Router
from aiogram.enums import ParseMode
from aiogram.exceptions import TelegramBadRequest
from aiogram.filters import Command, CommandStart
from aiogram.types import CallbackQuery, InlineKeyboardButton, InlineKeyboardMarkup, Message

from app.config import Settings
from app.llm import AllProvidersExhaustedError, LLMRouter
from app.prompts import MODES
from app.storage import ChatMessage, Storage

logger = logging.getLogger(__name__)

MODE_BUTTON_LABELS = {
    "support": "💛 Поддержка и антистресс",
    "study": "📚 Помощь в учёбе",
    "plan": "⏱ План и антипрокрастинация",
}


def build_mode_keyboard(current_mode: str) -> InlineKeyboardMarkup:
    """Build inline buttons for switching conversation modes."""
    rows = []
    for key in ("support", "study", "plan"):
        prefix = "✓ " if key == current_mode else ""
        rows.append(
            [
                InlineKeyboardButton(
                    text=f"{prefix}{MODE_BUTTON_LABELS[key]}",
                    callback_data=f"mode:{key}",
                )
            ]
        )
    return InlineKeyboardMarkup(inline_keyboard=rows)


_CODE_RE = re.compile(r"`([^`\n]+)`")
_BOLD_RE = re.compile(r"\*\*(?=\S)(.+?)(?<=\S)\*\*")
_ITALIC_RE = re.compile(r"(?<!\*)\*(?=\S)([^*\n]+?)(?<=\S)\*(?!\*)")


def format_telegram_html(text: str) -> str:
    """Convert basic inline Markdown (`**bold**`, `*italic*`, `` `code` ``) to safe Telegram HTML."""
    escaped = html.escape(text, quote=False)
    placeholders: list[str] = []

    def _stash_code(match: re.Match[str]) -> str:
        idx = len(placeholders)
        placeholders.append(f"<code>{match.group(1)}</code>")
        return f"\x00CODE{idx}\x00"

    # Protect inline code spans before applying bold/italic formatting.
    formatted = _CODE_RE.sub(_stash_code, escaped)
    formatted = _BOLD_RE.sub(r"<b>\1</b>", formatted)
    formatted = _ITALIC_RE.sub(r"<i>\1</i>", formatted)
    for idx, code_html in enumerate(placeholders):
        formatted = formatted.replace(f"\x00CODE{idx}\x00", code_html)
    return formatted


def split_telegram_text(text: str, chunk_size: int = 3800) -> list[str]:
    """Split long replies into chunks under Telegram's 4096-char limit."""
    if len(text) <= chunk_size:
        return [text]
    chunks: list[str] = []
    remaining = text
    while len(remaining) > chunk_size:
        split_at = remaining.rfind("\n", 0, chunk_size + 1)
        if split_at <= 0:
            split_at = chunk_size
        chunks.append(remaining[:split_at].rstrip())
        remaining = remaining[split_at:].lstrip("\n")
    if remaining:
        chunks.append(remaining)
    return chunks


def create_router(settings: Settings, storage: Storage, llm: LLMRouter) -> Router:
    """Wire all Telegram message and callback handlers."""
    router = Router()

    @router.message(CommandStart())
    async def cmd_start(message: Message) -> None:
        if not message.from_user:
            return
        mode_key, remaining = await asyncio.to_thread(
            storage.get_user_state, message.from_user.id, settings.daily_user_limit
        )
        mode = MODES[mode_key]
        await message.answer(
            "Привет! Я бесплатный бот поддержки студентов.\n\n"
            f"Сейчас выбран режим: «{mode.title}».\n"
            "Можешь просто написать, что тревожит, попросить объяснить тему или разбить "
            "курсовую на маленькие шаги.\n\n"
            "Важно: я ИИ, а не врач или психолог. На бесплатных API запросы обрабатываются "
            "внешними сервисами — не отправляй сюда ФИО, номера документов или пароли.\n\n"
            f"Сегодня доступно сообщений: {remaining} из {settings.daily_user_limit}.\n"
            "Команды: /mode — сменить режим, /reset — очистить диалог, /stats — лимит.",
            reply_markup=build_mode_keyboard(mode_key),
        )

    @router.message(Command("help"))
    async def cmd_help(message: Message) -> None:
        await message.answer(
            "Что я умею:\n"
            "• 💛 Поддержка и антистресс — выслушаю и помогу снизить напряжение.\n"
            "• 📚 Помощь в учёбе — объясню сложную тему простыми словами.\n"
            "• ⏱ План и антипрокрастинация — разобью большую задачу на шаги по 15 минут.\n\n"
            "Команды:\n"
            "/mode — выбрать режим общения\n"
            "/reset — забыть прошлый разговор и начать заново\n"
            "/stats — посмотреть остаток сообщений на сегодня"
        )

    @router.message(Command("mode"))
    async def cmd_mode(message: Message) -> None:
        if not message.from_user:
            return
        mode_key, _ = await asyncio.to_thread(
            storage.get_user_state, message.from_user.id, settings.daily_user_limit
        )
        await message.answer(
            "Выбери режим, в котором тебе сейчас комфортнее:",
            reply_markup=build_mode_keyboard(mode_key),
        )

    @router.callback_query(F.data.startswith("mode:"))
    async def on_mode_selected(callback: CallbackQuery) -> None:
        if not callback.from_user or not callback.data:
            return
        new_mode = callback.data.split(":", 1)[1]
        if new_mode not in MODES:
            await callback.answer("Неизвестный режим.", show_alert=True)
            return

        await asyncio.to_thread(storage.set_mode, callback.from_user.id, new_mode)
        mode = MODES[new_mode]
        await callback.answer(f"Включён режим: {mode.title}")
        if callback.message:
            await callback.message.edit_text(
                f"Режим изменён: «{mode.title}».\n{mode.description}.\n\nПиши сообщение!",
                reply_markup=build_mode_keyboard(new_mode),
            )

    @router.message(Command("reset"))
    async def cmd_reset(message: Message) -> None:
        if not message.from_user:
            return
        await asyncio.to_thread(storage.clear_history, message.from_user.id)
        await message.answer("Память диалога очищена. Можем начать с чистого листа.")

    @router.message(Command("stats"))
    async def cmd_stats(message: Message) -> None:
        if not message.from_user:
            return
        mode_key, remaining = await asyncio.to_thread(
            storage.get_user_state, message.from_user.id, settings.daily_user_limit
        )
        await message.answer(
            f"Текущий режим: «{MODES[mode_key].title}»\n"
            f"Осталось сообщений сегодня: {remaining} из {settings.daily_user_limit}"
        )

    @router.message()
    async def handle_chat(message: Message) -> None:
        if not message.from_user:
            return
        if not message.text:
            await message.answer("Пока я принимаю только текстовые сообщения.")
            return

        user_id = message.from_user.id
        user_text = message.text.strip()
        if not user_text:
            return
        if len(user_text) > settings.max_input_chars:
            user_text = user_text[: settings.max_input_chars]

        mode_key, remaining = await asyncio.to_thread(
            storage.get_user_state, user_id, settings.daily_user_limit
        )
        if remaining <= 0:
            await message.answer(
                "На сегодня твой дневной лимит сообщений закончился, чтобы квоты хватило всем "
                "студентам. Возвращайся завтра!"
            )
            return

        history = await asyncio.to_thread(storage.get_history, user_id, settings.max_history_messages)
        prompt_messages = [*history, ChatMessage(role="user", content=user_text)]

        if message.bot:
            await message.bot.send_chat_action(message.chat.id, "typing")

        try:
            result = await llm.generate(MODES[mode_key].system_prompt, prompt_messages)
        except AllProvidersExhaustedError:
            logger.exception("All LLM providers exhausted for user %s", user_id)
            await message.answer(
                "Сейчас бесплатные ИИ-каналы перегружены (слишком много запросов в минуту). "
                "Попробуй написать ещё раз через 30–60 секунд."
            )
            return

        await asyncio.to_thread(
            storage.record_exchange,
            user_id,
            user_text,
            result.text,
            settings.max_history_messages,
        )

        for chunk in split_telegram_text(result.text):
            try:
                await message.answer(format_telegram_html(chunk), parse_mode=ParseMode.HTML)
            except TelegramBadRequest:
                await message.answer(chunk)

    return router
