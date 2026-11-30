"""Backend faster-whisper (CTranslate2).

Fallback и альтернативная модель. Работает локально, без облачных API.
"""

from __future__ import annotations

import logging
import os
from typing import Optional

logger = logging.getLogger("stt.backends.faster_whisper")


class FasterWhisperBackend:
    """Обёртка над faster-whisper. Модель кэшируется в памяти на время жизни объекта."""

    def __init__(self, model_name: str, device: str = "cpu", compute_type: str = "int8", language: str = "ru") -> None:
        self.model_name = model_name
        self.device = device
        self.compute_type = compute_type
        self.language = language
        self._model = None

    def load(self) -> None:
        if self._model is not None:
            return
        from faster_whisper import WhisperModel

        model_source = self.model_name
        # если задан локальный путь — используем его (docker volume)
        if os.environ.get("WHISPER_MODEL_PATH"):
            model_source = os.environ["WHISPER_MODEL_PATH"]
        self._model = WhisperModel(
            model_source,
            device=self.device,
            compute_type=self.compute_type,
        )
        logger.info("faster-whisper загружен: %s (device=%s, compute=%s)", model_source, self.device, self.compute_type)

    async def transcribe(self, wav_path: str) -> str:
        import asyncio

        if self._model is None:
            self.load()
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(None, self._transcribe_sync, wav_path)

    def _transcribe_sync(self, wav_path: str) -> str:
        segments, _info = self._model.transcribe(
            wav_path,
            language=self.language,
            beam_size=5,
        )
        text = "".join(seg.text for seg in segments)
        return text.strip()


def build_backend(cfg) -> FasterWhisperBackend:
    return FasterWhisperBackend(
        model_name=cfg.model_path or cfg.name,
        device=cfg.device,
        compute_type=cfg.compute_type,
        language=cfg.language,
    )