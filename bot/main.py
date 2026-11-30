"""Точка входа Telegram-бота на aiogram (long polling)."""

from __future__ import annotations

import asyncio
import logging
import os

from aiogram import Bot, Dispatcher
from aiogram.client.default import DefaultBotProperties
from aiogram.enums import ParseMode

from .config import settings
from .handlers import router

logging.basicConfig(
    level=getattr(logging, os.environ.get("LOG_LEVEL", "INFO").upper()),
    format="%(asctime)s %(levelname)s %(name)s %(message)s",
)
logger = logging.getLogger("bot")


async def main() -> None:
    bot = Bot(
        token=settings.bot_token,
        default=DefaultBotProperties(parse_mode=ParseMode.HTML),
    )
    dp = Dispatcher()
    dp.include_router(router)

    # блокирующие хелперы не нужны; просто стартуем polling
    try:
        me = await bot.get_me()
        logger.info("Бот запущен: @%s", me.username)
    except Exception:
        logger.exception("Не удалось проверить токен. Проверьте BOT_TOKEN.")

    logger.info("STT URL: %s", settings.stt_url)
    logger.info("STT модель: %s", settings.stt_model)
    logger.info("ALLOWED_USERS: %s", settings.allowed_users)

    await dp.start_polling(
        bot,
        allowed_updates=["message", "my_chat_member", "chat_member"],
    )


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except (KeyboardInterrupt, SystemExit):
        logger.info("Бот остановлен")