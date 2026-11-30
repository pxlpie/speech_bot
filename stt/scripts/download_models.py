#!/usr/bin/env python3
"""Скачивание весов моделей в volume /models.

GigaAM-v4:
  - sherpa-onnx конвертация: CaptainBlt/diktum-gigaam-v4-sherpa
    (encoder int8 + decoder + joint + tokens + bpe.vocab, MIT)
  Используется sherpa-onnx OfflineRecognizer (nemo_transducer).

faster-whisper:
  - модель скачивается автоматически при первом использовании,
    для предзагрузки можно задать WHISPER_MODEL.
"""

from __future__ import annotations

import logging
import os
import shutil
import sys
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("download_models")

# Файлы GigaAM-v4 (sherpa-onnx NeMo transducer int8). Ключ: имя файла на HF.
GIGAAM_FILES = {
    "gigaam_v4_e2e_rnnt_encoder_int8.onnx": (242_000_000,),
    "gigaam_v4_e2e_rnnt_decoder.onnx": (None,),
    "gigaam_v4_e2e_rnnt_joint.onnx": (None,),
    "gigaam_v4_e2e_rnnt_tokens.txt": (None,),
    "bpe.vocab": (None,),
}

HF_REPO = "CaptainBlt/diktum-gigaam-v4-sherpa"


def download_hf_file(repo: str, filename: str, dest_dir: Path) -> Path:
    """Скачать один файл из HF-репозитория, пропуская если уже есть."""
    dest = dest_dir / filename
    if dest.exists() and dest.stat().st_size > 0:
        logger.info("Уже есть: %s", filename)
        return dest

    # предпочитаем huggingface_hub, если установлен, иначе — wget/curl
    try:
        from huggingface_hub import hf_hub_download
        logger.info("Скачиваю %s из %s ...", filename, repo)
        hf_hub_download(repo_id=repo, filename=filename, local_dir=str(dest_dir))
    except ImportError:
        url = f"https://huggingface.co/{repo}/resolve/main/{filename}"
        logger.info("Скачиваю %s через curl ...", url)
        if shutil.which("curl"):
            rc = os.system(f'curl -L --fail -o "{dest}" "{url}"')
        else:
            rc = os.system(f'wget -O "{dest}" "{url}"')
        if rc != 0:
            raise RuntimeError(f"Не удалось скачать {filename}")
    logger.info("Готово: %s", dest)
    return dest


def main() -> None:
    dest_dir = Path(os.environ.get("GIGAAM_MODEL_PATH", "/models/gigaam-v4"))
    dest_dir.mkdir(parents=True, exist_ok=True)

    for filename in GIGAAM_FILES:
        download_hf_file(HF_REPO, filename, dest_dir)

    logger.info("GigaAM-v4 готов в %s", dest_dir)

    # faster-whisper: предзагрузка по имени модели, если задано
    whisper = os.environ.get("WHISPER_MODEL")
    if whisper:
        try:
            from faster_whisper import download_model
            from faster_whisper.utils import default_download_root
            logger.info("Предзагружаю faster-whisper модель: %s", whisper)
            download_model(whisper)
        except Exception as exc:  # pragma: no cover
            logger.warning("Не удалось предзагрузить faster-whisper: %s", exc)


if __name__ == "__main__":
    sys.exit(main())