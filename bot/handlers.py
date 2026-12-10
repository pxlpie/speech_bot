"""Обработчики сообщений бота: приём голосовых/аудио/видео и расшифровка."""

from __future__ import annotations

import asyncio
import html
import logging
import os
import shutil
import tempfile
from pathlib import Path

from aiogram import Bot, Router, F
from aiogram.enums import ParseMode
from aiogram.exceptions import TelegramBadRequest
from aiogram.types import ChatMemberUpdated, Document, Message
from aiogram.filters import CommandStart, CommandObject, Command

from .config import settings
from .state import BotState
from .stt_client import STTEmptyResult, STTError, STTFileTooLarge, SttClient

logger = logging.getLogger("bot.handlers")

router = Router()

# семафор, ограничивающий число одновременных расшифровок
semaphore = asyncio.Semaphore(settings.max_concurrent_jobs)

# динамическое состояние (пауза, allowlist групп)
state = BotState(settings.state_file)


def _is_admin(user_id: int | None) -> bool:
    return user_id is not None and user_id in settings.admin_ids


def _is_authorized(user_id: int | None) -> bool:
    if not settings.allowed_users:
        return False
    return user_id in settings.allowed_users


def _is_private(message: Message) -> bool:
    return message.chat.type == "private"


def _is_group_allowed(message: Message) -> bool:
    # в приватном чате и в группе действует allowlist групп
    if message.chat.type == "private":
        return True
    return state.is_group_allowed(message.chat.id)


async def _deny(message: Message, text: str) -> None:
    try:
        await message.answer(text)
    except Exception:
        logger.debug("Не удалось отправить сообщение о доступе", exc_info=True)


async def _reject_non_admin(message: Message) -> bool:
    """Если сообщение в личке и автор не админ — пишем и возвращаем True."""
    user_id = message.from_user.id if message.from_user else None
    if _is_private(message) and not _is_admin(user_id):
        await _deny(message, "Доступ запрещён. Команда доступна только администратору бота.")
        return True
    return False


@router.message(Command("start"))
async def cmd_start(message: Message):
    """Краткое описание бота.

    - в личке: только для ALLOWED_USERS;
    - в группе: отвечает любому участнику (группа должна быть разрешена).
    """
    if _is_private(message):
        if not _is_authorized(message.from_user.id if message.from_user else None):
            await _deny(message, "Доступ запрещён.")
            return
        is_admin = _is_admin(message.from_user.id if message.from_user else None)
    elif not _is_group_allowed(message):
        return
    else:
        is_admin = False

    lines = [
        "Привет! Я расшифровываю аудио в текст.",
        "",
        "Просто отправьте голосовое, аудио, видео, видеокружок "
        "или документ с аудио/видео — и я верну текст.",
    ]

    if is_admin:
        lines += [
            "",
            "<b>Команды администратора (в личке):</b>",
            "/allowgroup — добавить группу по ID",
            "/revokegroup — отозвать доступ группы по ID",
            "/listgroups — список разрешённых групп",
            "/status — статус и группы",
            "/pause — приостановить бота",
            "/resume — возобновить бота",
            "",
            "ID группы выводится в приветственном сообщении бота в самой группе.",
        ]

    await message.answer("\n".join(lines))


def _get_media(message: Message) -> tuple[str, str, int | None] | None:
    """Вернуть (file_id, caption, file_size) для первого вложения.

    file_size берём прямо из сообщения (может быть None), чтобы проверить
    лимит ДО вызова bot.get_file — который для слишком больших файлов
    падает с ошибкой Telegram «file is too big».
    """
    if message.voice:
        return message.voice.file_id, "", message.voice.file_size
    if message.audio:
        return message.audio.file_id, message.audio.file_name or "", message.audio.file_size
    if message.video:
        return message.video.file_id, "", message.video.file_size
    if message.video_note:
        return message.video_note.file_id, "", message.video_note.file_size
    if message.document:
        doc: Document = message.document
        if _is_media_document(doc):
            return doc.file_id, doc.file_name or "", doc.file_size
    return None


def _is_media_document(doc: Document) -> bool:
    mime = (doc.mime_type or "").lower()
    # Гифки не расшифровываем: ни как документа с mime image/gif,
    # ни как файла с расширением .gif.
    ext = Path(doc.file_name or "").suffix.lower()
    if mime == "image/gif" or ext == ".gif":
        return False
    media = ("audio/", "video/", "application/ogg", "application/octet-stream")
    return any(mime.startswith(m) for m in media) or _has_audio_ext(doc.file_name or "")


def _has_audio_ext(name: str) -> bool:
    ext = Path(name).suffix.lower()
    return ext in {
        ".ogg", ".oga", ".opus", ".mp3", ".wav", ".flac", ".m4a", ".aac",
        ".mp4", ".mkv", ".webm", ".mov", ".mpeg", ".mpg", ".aiff", ".aif",
    }


@router.message(F.voice | F.audio | F.video | F.video_note | F.document)
async def handle_media(message: Message, bot: Bot):
    user_id = message.from_user.id if message.from_user else None

    # Гифки (анимации) не расшифровываем: они приходят как video/mp4 с
    # признаком message.animation и у ffmpeg/STT падают в ошибку 500.
    if message.animation is not None:
        logger.info("Гифка/анимация игнорируется (chat=%s)", message.chat.id)
        return

    # Глобальная пауза (работает и в личке, и в группах)
    if state.paused:
        return

    is_private = _is_private(message)

    # Группы: работаем только в разрешённых; в разрешённой группе распознавание
    # доступно ВСЕМ участникам (без проверки ALLOWED_USERS)
    if not is_private:
        if not _is_group_allowed(message):
            logger.info("Бот не разрешён в группе %s", message.chat.id)
            return
    else:
        # Личное сообщение: доступ только для ALLOWED_USERS
        if not _is_authorized(user_id):
            logger.info("Доступ запрещён для user_id=%s", user_id)
            await _deny(message, "Доступ запрещён.")
            return

    media = _get_media(message)
    if not media:
        await message.reply("Этот формат не поддерживается. Пришлите голосовое, аудио, видео или файл.")
        return

    file_id, _caption, attach_size = media
    status_message: Message | None = None

    # Проверяем размер ПО МЕТАДАННЫМ из сообщения — до bot.get_file,
    # который для слишком больших файлов падает с «file is too big».
    if attach_size is not None and attach_size > settings.max_file_mb * 1024 * 1024:
        await message.reply(
            f"Файл слишком большой: {attach_size / (1024*1024):.1f} MB "
            f"(лимит {settings.max_file_mb} MB)"
        )
        return

    tmpdir = tempfile.mkdtemp(prefix="bot_media_")
    client = SttClient()
    try:
        file_info = await bot.get_file(file_id)
        if file_info is None or file_info.file_path is None:
            await message.reply("Не удалось получить файл.")
            return

        ext = Path(file_info.file_path or "audio").suffix or ".bin"
        local_path = os.path.join(tmpdir, "input" + ext)
        await bot.download_file(file_info.file_path, destination=local_path)

        # Сразу после приёма показываем «Расшифровываю…», чтобы в чате сохранить
        # порядок сообщений, затем редактируем его в готовую расшифровку.
        status_message = await message.reply("Расшифровываю…")

        async with semaphore:
            try:
                text = await client.transcribe_file(local_path, language=settings.allowed_languages)
            except STTEmptyResult:
                # В медиафайле не нашлось речи — показываем короткое сообщение
                # и удаляем его через 15 секунд.
                if status_message:
                    await status_message.edit_text("Не расслышал")
                else:
                    status_message = await message.reply("Не расслышал")
                try:
                    await asyncio.sleep(15)
                    await status_message.delete()
                except Exception:
                    logger.debug("Не удалось удалить сообщение «Не расслышал»", exc_info=True)
                return
            except STTFileTooLarge as exc:
                # Файл превышает лимит — показываем явное сообщение, не «Непонятно».
                text = str(exc) or "Файл слишком большой."
                try:
                    if status_message:
                        await status_message.edit_text(text)
                    else:
                        await message.reply(text)
                except Exception:
                    logger.debug("Не удалось отправить сообщение о большом файле", exc_info=True)
                return
            except STTError as exc:
                # Ошибка расшифровки — короткое дружелюбное сообщение, не удаляем.
                logger.debug("Ошибка расшифровки: %s", exc)
                try:
                    if status_message:
                        await status_message.edit_text("Непонятно 🫠")
                    else:
                        await message.reply("Непонятно 🫠")
                except Exception:
                    logger.debug("Не удалось отправить сообщение об ошибке", exc_info=True)
                return

        if not text:
            text = "(пустая расшифровка)"

        # Выводим текст в виде свёрнутой цитаты, чтобы длинная расшифровка
        # не занимала весь экран большим полотном. Клиент может раскрыть её.
        quote_text = html.escape(text)
        formatted = f"<blockquote expandable>{quote_text}</blockquote>"

        if status_message:
            await status_message.edit_text(formatted)
        else:
            await message.reply(formatted)

    except TelegramBadRequest as exc:
        # Telegram не отдаёт файлы больше своего лимита («file is too big»).
        if "file is too big" in str(exc).lower():
            logger.info("Telegram отклонил слишком большой файл: %s", exc)
            try:
                if status_message:
                    await status_message.edit_text(
                        f"Файл слишком большой (лимит {settings.max_file_mb} MB)"
                    )
                else:
                    await message.reply(
                        f"Файл слишком большой (лимит {settings.max_file_mb} MB)"
                    )
            except Exception:
                logger.debug("Не удалось отправить сообщение о большом файле", exc_info=True)
            return
        logger.exception("Telegram-ошибка обработки файла")
        try:
            if status_message:
                await status_message.edit_text("Непонятно 🫠")
            else:
                await message.reply("Непонятно 🫠")
        except Exception:
            logger.debug("Не удалось отправить сообщение об ошибке", exc_info=True)
    except Exception as exc:
        logger.exception("Ошибка обработки сообщения")
        try:
            if status_message:
                await status_message.edit_text("Непонятно 🫠")
            else:
                await message.reply("Непонятно 🫠")
        except Exception:
            logger.debug("Не удалось отправить сообщение об ошибке", exc_info=True)
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)


# --- Команды администратора (только в личке) ---

@router.message(Command("pause"))
async def cmd_pause(message: Message):
    if await _reject_non_admin(message):
        return
    state.set_paused(True)
    await message.answer("⏸ Бот приостановлен. Для возобновления — /resume.")


@router.message(Command("resume"))
async def cmd_resume(message: Message):
    if await _reject_non_admin(message):
        return
    state.set_paused(False)
    await message.answer("▶ Бот снова работает. Пауза снята.")


@router.message(Command("status"))
async def cmd_status(message: Message):
    if await _reject_non_admin(message):
        return
    groups = state.allowed_groups
    lines = [
        "Статус бота: ✅" if not state.paused else "Статус бота: ⛔",
        f"Разрешённых групп: {len(groups)}",
    ]
    if groups:
        lines.append("")
        for gid, title in groups.items():
            lines.append(title or str(gid))
            lines.append(f"id: <code>{gid}</code>")
            lines.append("")
        # убираем последнюю пустую строку
        lines.pop()
    await message.answer("\n".join(lines))


@router.message(Command("listgroups"))
async def cmd_listgroups(message: Message):
    if await _reject_non_admin(message):
        return
    groups = state.allowed_groups
    if not groups:
        await message.answer("Разрешённых групп пока нет.")
        return
    lines = ["Разрешённые группы:"]
    for gid, title in groups.items():
        lines.append("")
        lines.append(title or str(gid))
        lines.append(f"id: <code>{gid}</code>")
    await message.answer("\n".join(lines))


@router.message(Command("allowgroup"))
async def cmd_allow_group(message: Message, command: CommandObject):
    """Добавить группу в список разрешённых по её числовому ID.

    Формат: /allowgroup <chat_id>
    ID группы можно узнать: в приветственном сообщении, которое бот пишет
    в группу при добавлении, или через /status, /listgroups.
    """
    if await _reject_non_admin(message):
        return
    group_id = (command.args or "").strip()
    if not group_id or not group_id.lstrip("-").isdigit():
        await message.answer(
            "Укажите числовой ID группы, например:\n/allowgroup -1001234567890\n"
            "ID группы выводится в приветственном сообщении бота в группе."
        )
        return
    chat_id = int(group_id)
    added = state.allow_group(chat_id)
    if added:
        await message.answer(f"Группа (id={chat_id}) добавлена в список разрешённых.")
        logger.info("Админ %s разрешил группу %s по команде", message.from_user.id, chat_id)
    else:
        await message.answer(f"Группа (id={chat_id}) уже была в списке разрешённых.")


@router.message(Command("revokegroup"))
async def cmd_revoke_group(message: Message, command: CommandObject):
    """Отозвать ранее выданное разрешение группы по её ID.

    Формат: /revokegroup <chat_id>
    """
    if await _reject_non_admin(message):
        return
    group_id = (command.args or "").strip()
    if not group_id or not group_id.lstrip("-").isdigit():
        await message.answer(
            "Укажите числовой ID группы, например:\n/revokegroup -1001234567890"
        )
        return
    chat_id = int(group_id)
    removed = state.disallow_group(chat_id)
    if removed:
        await message.answer(f"Доступ группы (id={chat_id}) отозван.")
        logger.info("Админ %s отозвал доступ группы %s", message.from_user.id, chat_id)
    else:
        await message.answer(f"Группа (id={chat_id}) не была в списке разрешённых.")


@router.my_chat_member()
async def on_my_chat_member(event: ChatMemberUpdated):
    """При добавлении бота в группу — только приветствие.

    Группа НЕ разрешается автоматически. Доступ выдаётся администратором
    командой /allowgroup <chat_id> по ID из этого приветствия."""
    new_status = event.new_chat_member.status
    if new_status in {"member", "administrator"} and event.chat.type != "private":
        chat_id = event.chat.id
        logger.info("Бот добавлен в группу %s (доступ подтверждается вручную)", chat_id)
        try:
            await event.answer(
                "Привет! Я расшифровываю аудио в текст.\n\n"
                "Эта группа ещё не разрешена. Чтобы я начал здесь работать, "
                "администратор должен добавить её командой /allowgroup.\n\n"
                f"ID этой группы: <code>{chat_id}</code>"
            )
        except Exception:
            logger.debug("Не удалось отправить приветствие группе", exc_info=True)