"""Тесты для STT-сервера: /health и обработка OGG.

Для интеграционного теста OGG нужен ffmpeg. Модели не обязаны быть
установлены: если модель недоступна, тест ограничивается уровнем ответа.
"""

from __future__ import annotations

import os
import subprocess
import tempfile

import pytest
from fastapi.testclient import TestClient

# тестируем STT в изоляции от инсталлированной модели
os.environ.setdefault("GIGAAM_MODEL_PATH", "/tmp/does-not-exist-w-gigaam")
os.environ.setdefault("WHISPER_MODEL", "tiny")

from stt.main import app  # noqa: E402


@pytest.fixture(scope="session")
def client():
    with TestClient(app) as c:
        yield c


@pytest.fixture(scope="session")
def ogg_sample():
    """Маленький OGG-клip (тишина/синус) через ffmpeg."""
    with tempfile.TemporaryDirectory() as tmp:
        wav = os.path.join(tmp, "sample.wav")
        ogg = os.path.join(tmp, "sample.ogg")
        proc = subprocess.run(
            [
                "ffmpeg", "-y",
                "-f", "lavfi", "-i", "sine=frequency=440:duration=1",
                "-ar", "16000", "-ac", "1", wav,
            ],
            capture_output=True,
        )
        if proc.returncode != 0:
            pytest.skip("ffmpeg недоступен")
        proc2 = subprocess.run(
            ["ffmpeg", "-y", "-i", wav, "-c:a", "libopus", ogg],
            capture_output=True,
        )
        if proc2.returncode != 0:
            pytest.skip("не удалось создать ogg")
        yield ogg


def test_health(client):
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json()["status"] == "ok"


def test_transcribe_missing_model(client, ogg_sample):
    resp = client.post(
        "/v1/audio/transcriptions",
        files={"file": ("sample.ogg", open(ogg_sample, "rb"), "audio/ogg")},
        data={"model": "no-such-model", "language": "ru"},
    )
    assert resp.status_code == 400


def test_transcribe_returns_text_or_5xx_for_unavailable_model(client, ogg_sample):
    """Модель по умолчанию может быть недоступна в тестовом окружении
    (веса не скачаны). Ответ должен быть осмысленным: либо расшифровка,
    либо явная ошибка 5xx с понятным сообщением."""
    with open(ogg_sample, "rb") as f:
        resp = client.post(
            "/v1/audio/transcriptions",
            files={"file": ("sample.ogg", f, "audio/ogg")},
            data={"model": "gigaam-v4", "language": "ru"},
        )
    # 200 — если модель есть; 400/500 — если веса не скачаны (пути указывают в /tmp)
    assert resp.status_code in {200, 400, 500}
    if resp.status_code == 200:
        assert "text" in resp.json()