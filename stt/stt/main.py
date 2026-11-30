"""FastAPI-сервер с OpenAI-совместимым эндпоинтом /v1/audio/transcriptions.

Принимает multipart/form-data (file, model, language), конвертирует
в WAV 16 кГц mono, режет длинные записи, распознаёт выбранным backend
и возвращает {"text": "..."}.
"""

from __future__ import annotations

import asyncio
import functools
import logging
import os
import shutil
import tempfile
from contextlib import asynccontextmanager

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import JSONResponse

from .audio import convert_to_wav, split_wav_by_silence
from .config import settings
from .queue import get_queue

logging.basicConfig(
    level=getattr(logging, os.environ.get("LOG_LEVEL", "INFO").upper()),
    format="%(asctime)s %(levelname)s %(name)s %(message)s",
)
logger = logging.getLogger("stt.main")


class BackendRegistry:
    """Кэш загруженных backend-объектов (модель грузится один раз)."""

    def __init__(self) -> None:
        self._backends: dict[str, object] = {}
        self._lock = asyncio.Lock()

    async def get(self, name: str) -> object:
        async with self._lock:
            if name in self._backends:
                return self._backends[name]
            cfg = settings.models.get(name)
            if cfg is None:
                raise HTTPException(status_code=400, detail=f"Модель не найдена: {name}")

            if cfg.backend == "gigaam":
                from .backends.gigaam import build_backend

                if not settings.gigaam_available:
                    raise HTTPException(
                        status_code=503,
                        detail="GigaAM-v4 не настроена (нет путей к весам). Проверьте GIGAAM_* переменные.",
                    )
                backend = build_backend(cfg)
            elif cfg.backend == "faster-whisper":
                from .backends.faster_whisper import build_backend

                backend = build_backend(cfg)
            else:
                raise HTTPException(status_code=400, detail=f"Неизвестный backend: {cfg.backend}")

            # загружаем модель синхронно в пуле потоков
            await asyncio.get_running_loop().run_in_executor(None, backend.load)
            self._backends[name] = backend
            logger.info("Backend зарегистрирован: %s", name)
            return backend


registry = BackendRegistry()


@asynccontextmanager
async def lifespan(app: FastAPI):
    get_queue(settings.max_concurrent_jobs)
    # пробуем прогреть default-модель при старте
    try:
        await registry.get(settings.default_model)
        logger.info("Модель %s прогрета при старте", settings.default_model)
    except HTTPException as e:
        logger.warning("Не удалось прогреть модель при старте: %s", e.detail)
    except Exception:
        logger.warning("Ошибка прогрева модели", exc_info=True)
    yield


app = FastAPI(title="Self-hosted STT", version="1.0.0", lifespan=lifespan)


@app.get("/health")
async def health():
    return {"status": "ok", "model": settings.default_model, "active_jobs": get_queue(settings.max_concurrent_jobs).active}


@app.post("/v1/audio/transcriptions")
async def transcribe(
    file: UploadFile = File(...),
    model: str = Form(...),
    language: str = Form("ru"),
):
    if model not in settings.models:
        raise HTTPException(status_code=400, detail=f"Модель не найдена: {model}")

    size = file.size or 0
    if size > settings.max_upload_mb * 1024 * 1024:
        raise HTTPException(status_code=413, detail=f"Файл больше {settings.max_upload_mb} MB")

    tmpdir = tempfile.mkdtemp(prefix="stt_")
    src_path = os.path.join(tmpdir, "upload" + _safe_suffix(file.filename))
    wav_path = os.path.join(tmpdir, "converted.wav")
    try:
        content = await file.read()
        if not content:
            raise HTTPException(status_code=400, detail="Пустой файл")
        with open(src_path, "wb") as f:
            f.write(content)

        await asyncio.get_running_loop().run_in_executor(None, functools.partial(convert_to_wav, src_path, wav_path))

        backend = await registry.get(model)

        segments = await asyncio.get_running_loop().run_in_executor(
            None,
            functools.partial(split_wav_by_silence, wav_path, tmpdir, settings.max_segment_seconds),
        )

        queue = get_queue(settings.max_concurrent_jobs)

        from .backends.gigaam import GigaAMBackend
        from .backends.faster_whisper import FasterWhisperBackend

        texts = []
        for seg in segments:
            async def _one(seg_=seg):
                return await _transcribe_one(backend, seg_, language)

            text = await queue.run(_one)
            if text:
                texts.append(text)

        result_text = " ".join(texts).strip()
        return {"text": result_text}
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("Ошибка при расшифровке")
        raise HTTPException(status_code=500, detail=f"Ошибка STT: {exc}")
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)


async def _transcribe_one(backend, wav_path: str, language: str) -> str:
    from .backends.gigaam import GigaAMBackend
    from .backends.faster_whisper import FasterWhisperBackend

    if isinstance(backend, GigaAMBackend):
        return await backend.transcribe(wav_path)
    if isinstance(backend, FasterWhisperBackend):
        return await backend.transcribe(wav_path)
    raise RuntimeError("Неизвестный backend")


def _safe_suffix(filename: str | None) -> str:
    if not filename:
        return ".bin"
    import re

    m = re.search(r"\.([a-zA-Z0-9]{1,10})$", filename)
    return "." + m.group(1) if m else ".bin"