# STT-сервер (FastAPI + sherpa-onnx GigaAM-v4 + faster-whisper)
FROM python:3.12-slim AS base

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1

RUN apt-get update && apt-get install -y --no-install-recommends \
        ffmpeg \
        git \
        curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# отдельный слой для зависимостей
COPY requirements.txt /app/requirements.txt
RUN pip install --upgrade pip && pip install -r /app/requirements.txt

COPY stt/ /app/stt/

# ВАЖНО: GigaAM-v4 отсутствует в зависимостях pip напрямую, т.к. требуется
# ONNX-конвертация. Мы используем готовую sherpa-onnx конвертацию
# (CaptainBlt/diktum-gigaam-v4-sherpa). Веса скачиваются в volume при
# первом запуске через скрипт download_models.py (см. README).

COPY scripts/ /app/scripts/

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
  CMD curl -fsS http://localhost:8000/health || exit 1

CMD ["uvicorn", "stt.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]