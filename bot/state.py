"""Хранение динамического состояния бота (allowlist групп, пауза).

Состояние сохраняется в JSON-файл и переживает перезапуск. По умолчанию
файл лежит в рабочей директории контейнера; путь можно переопределить
переменной STATE_FILE.
"""

from __future__ import annotations

import json
import logging
import os
import threading
from pathlib import Path

logger = logging.getLogger("bot.state")


class BotState:
    """Потокобезопасное состояние бота в JSON.

    Поля:
      - paused: bool                 — глобальная пауза (true = бот молчит)
      - allowed_groups: dict[int, str] — разрешённые группы {chat_id: title}
    """

    def __init__(self, path: str) -> None:
        self.path = path
        self._lock = threading.Lock()
        self._data: dict = {"paused": False, "allowed_groups": {}}
        self._load()

    def _load(self) -> None:
        try:
            if os.path.exists(self.path):
                with open(self.path, "r", encoding="utf-8") as f:
                    loaded = json.load(f)
                if isinstance(loaded, dict):
                    self._data.update(loaded)
                    # нормализуем ключи групп в int
                    self._data["allowed_groups"] = {
                        int(k): v for k, v in (loaded.get("allowed_groups") or {}).items()
                    }
        except Exception as exc:
            logger.warning("Не удалось загрузить состояние %s: %s", self.path, exc)

    def _save(self) -> None:
        try:
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
            tmp = self.path + ".tmp"
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(self._data, f, ensure_ascii=False, indent=2)
            os.replace(tmp, self.path)
        except Exception as exc:
            logger.warning("Не удалось сохранить состояние: %s", exc)

    # --- пауза ---
    @property
    def paused(self) -> bool:
        with self._lock:
            return bool(self._data.get("paused"))

    def set_paused(self, paused: bool) -> bool:
        with self._lock:
            changed = bool(self._data.get("paused")) != paused
            self._data["paused"] = paused
            if changed:
                self._save()
            return changed

    # --- группы ---
    def allow_group(self, chat_id: int, title: str = "") -> bool:
        """Разрешить группу. Возвращает True, если это новое разрешение."""
        with self._lock:
            existed = str(chat_id) in {str(k) for k in self._data["allowed_groups"]}
            self._data["allowed_groups"][chat_id] = title or ""
            if not existed:
                self._save()
            return not existed

    def disallow_group(self, chat_id: int) -> bool:
        with self._lock:
            existed = str(chat_id) in {str(k) for k in self._data["allowed_groups"]}
            if existed:
                self._data["allowed_groups"].pop(chat_id, None)
                self._save()
            return existed

    def is_group_allowed(self, chat_id: int) -> bool:
        with self._lock:
            return str(chat_id) in {str(k) for k in self._data["allowed_groups"]}

    @property
    def allowed_groups(self) -> dict[int, str]:
        with self._lock:
            return dict(self._data.get("allowed_groups") or {})

    def is_private_chat(self, chat_id: int) -> bool:
        # положительные chat_id до 2^31 — приватные/группа; но в Telegram
        # приватные чаты всегда положительные и небольшие. Здесь логика
        # определяется вызывающим кодом; этот метод добавлен для ясности.
        return chat_id > 0