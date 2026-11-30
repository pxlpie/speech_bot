"""Очередь задач на уровне процесса.

Не даём выполнять больше MAX_CONCURRENT_JOBS транскрипций одновременно.
Остальные запросы ждут в asyncio-очереди. Используется один менеджер на
весь процесс (модель не перезагружается на каждый запрос).
"""

from __future__ import annotations

import asyncio
import logging
from typing import Awaitable, Callable, TypeVar

logger = logging.getLogger("stt.queue")

T = TypeVar("T")


class JobQueue:
    """Простой семафорный ограничитель конкурентных STT-задач."""

    def __init__(self, max_concurrent: int = 1) -> None:
        self._max_concurrent = max(1, max_concurrent)
        self._semaphore = asyncio.Semaphore(self._max_concurrent)
        self._active = 0

    async def run(self, coro_factory: Callable[[], Awaitable[T]]) -> T:
        async with self._semaphore:
            self._active += 1
            try:
                return await coro_factory()
            finally:
                self._active -= 1

    @property
    def active(self) -> int:
        return self._active


_queue: JobQueue | None = None


def get_queue(max_concurrent: int = 1) -> JobQueue:
    global _queue
    if _queue is None:
        _queue = JobQueue(max_concurrent)
    return _queue