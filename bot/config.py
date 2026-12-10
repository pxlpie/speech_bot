"""Конфигурация Telegram-бота."""

from __future__ import annotations

import os
from dataclasses import dataclass, field


def _str_to_bool(value: str | None, default: bool = False) -> bool:
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


@dataclass
class BotSettings:
    bot_token: str = ""
    stt_url: str = ""
    stt_model: str = "gigaam-v4"
    allowed_users: set[int] = field(default_factory=set)
    admin_ids: set[int] = field(default_factory=set)
    state_file: str = "bot_state.json"
    max_file_mb: int = 20
    max_concurrent_jobs: int = 1
    allowed_languages: str = "ru"

    @classmethod
    def from_env(cls) -> "BotSettings":
        token = os.environ.get("BOT_TOKEN", "")
        stt_url = os.environ.get("STT_URL", "")
        if not token:
            raise ValueError("BOT_TOKEN не задан")
        if not stt_url:
            raise ValueError("STT_URL не задан")

        def _parse_ids(raw: str) -> set[int]:
            ids: set[int] = set()
            for part in raw.split(","):
                part = part.strip()
                if part.isdigit():
                    ids.add(int(part))
            return ids

        allowed = _parse_ids(os.environ.get("ALLOWED_USERS", ""))
        # Админы по умолчанию = ALLOWED_USERS; можно переопределить через ADMIN_ID
        admin_ids = _parse_ids(os.environ.get("ADMIN_ID", "")) or set(allowed)

        max_concurrent = 1
        try:
            max_concurrent = int(os.environ.get("MAX_CONCURRENT_JOBS", "1"))
        except ValueError:
            max_concurrent = 1
        if max_concurrent < 1:
            max_concurrent = 1

        return cls(
            bot_token=token,
            stt_url=stt_url,
            stt_model=os.environ.get("STT_MODEL", "gigaam-v4"),
            allowed_users=allowed,
            admin_ids=admin_ids,
            state_file=os.environ.get("STATE_FILE", "bot_state.json"),
            max_file_mb=int(os.environ.get("MAX_FILE_MB", "20")),
            max_concurrent_jobs=max_concurrent,
            allowed_languages=os.environ.get("ALLOWED_LANGUAGES", "ru"),
        )


settings = BotSettings.from_env()