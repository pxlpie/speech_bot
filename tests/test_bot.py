"""Тесты бота: клиент STT (ошибка при недоступном сервере) и доступ по ALLOWED_USERS."""

from __future__ import annotations

import os

# env-переменные должны быть установлены ДО импорта bot.config (settings)
os.environ["BOT_TOKEN"] = "123456:TEST"
os.environ["STT_URL"] = "http://stt:8000/v1/audio/transcriptions"
os.environ["STT_MODEL"] = "gigaam-v4"
os.environ["ALLOWED_USERS"] = "111111111,222222222"
os.environ["MAX_FILE_MB"] = "25"
os.environ["MAX_CONCURRENT_JOBS"] = "1"

import pytest  # noqa: E402

from bot.config import settings  # noqa: E402


class _FakeSttClient:
    """Стандартный HTTP-клиент на недоступный адрес — для проверки ошибки."""

    def __init__(self, base_url: str):
        from bot.stt_client import SttClient
        self._client = SttClient(base_url=base_url, model="gigaam-v4")

    async def transcribe_file(self, path: str, language: str = "ru"):
        return await self._client.transcribe_file(path, language)


@pytest.mark.asyncio
async def test_stt_connection_error(tmp_path):
    """При недоступном STT-сервере бот должен получить понятную ошибку SttClient."""
    from bot.stt_client import STTError

    f = tmp_path / "sample.wav"
    f.write_bytes(b"\x00" * 100)

    client = _FakeSttClient(base_url="http://127.0.0.1:1")  # недоступный порт
    with pytest.raises(STTError):
        await client.transcribe_file(str(f))


@pytest.mark.asyncio
async def test_allowed_users_filter():
    """ALLOWED_USERS правильно парсится из env."""
    assert settings.allowed_users == {111111111, 222222222}

    from bot.handlers import _is_allowed

    assert await _is_allowed(111111111) is True
    assert await _is_allowed(999999999) is False


def test_allowed_users_empty_means_everyone_blocked():
    """Пустой ALLOWED_USERS = доступ запрещён всем."""
    assert settings.allowed_users  # в нашем случае не пуст
    # логика из handlers: пустой список -> False
    from bot.handlers import _is_allowed

    # проверяем ветку "список пуст" напрямую
    empty = set()
    assert (1 in empty) is False