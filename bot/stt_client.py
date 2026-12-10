"""Клиент для отправки аудио на локальный STT-сервер (OpenAI-совместимый)."""

from __future__ import annotations

import logging
import os
import tempfile
from pathlib import Path

import httpx

from .config import settings

logger = logging.getLogger("bot.stt_client")


class STTError(Exception):
    """Ошибка STT-сервера."""


class STTEmptyResult(STTError):
    """STT не нашёл речи в аудио (пустая расшифровка)."""


class STTFileTooLarge(STTError):
    """Файл превышает допустимый размер (MAX_FILE_MB)."""


class SttClient:
    """HTTP-клиент с повторными попытками и ограничением количества файла."""

    TRANSCRIPTIONS_PATH = "/v1/audio/transcriptions"

    def __init__(self, base_url: str | None = None, model: str | None = None) -> None:
        raw = (base_url or settings.stt_url).rstrip("/")
        # Если в URL уже передан полный путь эндпоинта — срезаем его, чтобы
        # не дублировать при POST. Поддерживаем оба варианта конфигурации.
        if raw.endswith(self.TRANSCRIPTIONS_PATH):
            raw = raw[: -len(self.TRANSCRIPTIONS_PATH)]
        self.base_url = raw
        self.model = model or settings.stt_model
        self.max_file_mb = settings.max_file_mb

    def _validate_size(self, size: int) -> None:
        limit = self.max_file_mb * 1024 * 1024
        if size > limit:
            raise STTFileTooLarge(f"Файл слишком большой: {size / (1024*1024):.1f} MB (лимит {self.max_file_mb} MB)")

    async def transcribe_file(self, file_path: str, language: str = "ru") -> str:
        """Отправить локальный файл на STT-сервер и вернуть текст."""
        path = Path(file_path)
        if not path.exists():
            raise STTError(f"Файл не найден: {file_path}")
        size = path.stat().st_size
        self._validate_size(size)

        with open(path, "rb") as f:
            files = {"file": (path.name, f, self._guess_mime(path.name))}
            data = {"model": self.model, "language": language}

            async with httpx.AsyncClient(timeout=httpx.Timeout(300.0, connect=20.0)) as client:
                try:
                    resp = await client.post(
                        f"{self.base_url}/v1/audio/transcriptions",
                        files=files,
                        data=data,
                    )
                except httpx.HTTPError as exc:
                    logger.warning("HTTP-ошибка при обращении к STT: %s", exc)
                    raise STTError(f"Не удалось обратиться к STT-серверу: {exc}") from exc

        if resp.status_code != 200:
            detail = resp.text[:500]
            logger.error("STT вернул %s: %s", resp.status_code, detail)
            raise STTError(f"STT-сервер вернул ошибку (HTTP {resp.status_code})")

        try:
            payload = resp.json()
        except ValueError as exc:
            raise STTError("Некорректный ответ STT-сервера") from exc
        text = (payload.get("text") or "").strip()
        if not text:
            raise STTEmptyResult("STT вернул пустую расшифровку")
        return text

    @staticmethod
    def _guess_mime(filename: str) -> str:
        ext = Path(filename).suffix.lower()
        mapping = {
            ".ogg": "audio/ogg",
            ".oga": "audio/ogg",
            ".opus": "audio/ogg",
            ".mp3": "audio/mpeg",
            ".m4a": "audio/mp4",
            ".aac": "audio/aac",
            ".wav": "audio/wav",
            ".flac": "audio/flac",
            ".mp4": "video/mp4",
            ".mkv": "video/x-matroska",
            ".webm": "video/webm",
            ".mov": "video/quicktime",
        }
        return mapping.get(ext, "application/octet-stream")


async def download_to_temp(bot_file_getter, file_id: str) -> str:
    """Скачать файл из Telegram во временный каталог и вернуть путь.

    bot_file_getter — функция, выполняющая bot.get_file(file_id).
    """
    file_info = await bot_file_getter(file_id)
    if file_info is None or file_info.file_size is None:
        raise STTError("Не удалось получить информацию о файле")
    size = file_info.file_size
    if size > settings.max_file_mb * 1024 * 1024:
        raise STTFileTooLarge(f"Файл слишком большой: {size / (1024*1024):.1f} MB (лимит {settings.max_file_mb} MB)")

    tmpdir = tempfile.mkdtemp(prefix="bot_stt_")
    ext = Path(file_info.file_path or "audio").suffix or ".bin"
    tmp_path = os.path.join(tmpdir, "audio" + ext)
    await bot_file_getter._bot.download_file(file_info.file_path, destination=tmp_path)
    return tmp_path


def make_stt_client() -> SttClient:
    return SttClient()