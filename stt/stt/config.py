"""Конфигурация STT-сервера.

Все настройки читаются из переменных окружения. Модели могут работать
на CPU или CUDA, RNN-T целевой backend — sherpa-onnx (int8), fallback —
faster-whisper.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field


@dataclass
class ModelConfig:
    """Описание одной STT-модели."""

    name: str
    model_path: str
    backend: str  # "gigaam" | "faster-whisper"
    device: str  # "cpu" | "cuda"
    compute_type: str  # "int8" | "float16" | "int8_float16"
    language: str = "ru"

    @classmethod
    def from_dict(cls, cfg: dict) -> "ModelConfig":
        return cls(
            name=cfg["name"],
            model_path=cfg.get("model_path", ""),
            backend=cfg.get("backend", "gigaam"),
            device=cfg.get("device", "cpu"),
            compute_type=cfg.get("compute_type", "int8"),
            language=cfg.get("language", "ru"),
        )


def _str_to_bool(value: str | None, default: bool = False) -> bool:
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


@dataclass
class Settings:
    host: str = "0.0.0.0"
    port: int = 8000
    max_concurrent_jobs: int = 1
    max_upload_mb: int = 200  # верхний предел размера файла на STT-сервере
    max_segment_seconds: int = 30  # длина сегмента для чанкинга

    # GigaAM (sherpa-onnx NeMo transducer)
    gigaam_encoder: str = ""
    gigaam_decoder: str = ""
    gigaam_joiner: str = ""
    gigaam_tokens: str = ""
    gigaam_bpe_vocab: str = ""
    gigaam_hotwords_file: str = ""

    # faster-whisper
    whisper_model: str = "small"
    whisper_path: str = ""  # если указано — модель в папке, иначе имя с HF

    device: str = "cpu"
    compute_type: str = "int8"

    default_model: str = "gigaam-v4"

    models: dict[str, ModelConfig] = field(default_factory=dict)

    @property
    def gigaam_available(self) -> bool:
        return bool(self.gigaam_encoder and self.gigaam_tokens)

    @classmethod
    def from_env(cls) -> "Settings":
        # Один дефолтный конфиг моделей. Можно расширить через MODELS_JSON,
        # который должен содержать список словарей вида config.models.
        dflt_models = [
            ModelConfig(
                name="gigaam-v4",
                model_path=os.environ.get("GIGAAM_MODEL_PATH", "/models/gigaam-v4"),
                backend="gigaam",
                device=os.environ.get("DEVICE", "cpu"),
                compute_type=os.environ.get("COMPUTE_TYPE", "int8"),
                language="ru",
            ),
            ModelConfig(
                name="whisper-small",
                model_path=os.environ.get("WHISPER_MODEL", "small"),
                backend="faster-whisper",
                device=os.environ.get("DEVICE", "cpu"),
                compute_type=os.environ.get("COMPUTE_TYPE", "int8"),
                language="ru",
            ),
        ]

        models: dict[str, ModelConfig] = {}
        raw_models = os.environ.get("MODELS_JSON")
        if raw_models:
            try:
                parsed = json.loads(raw_models)
                for item in parsed:
                    mc = ModelConfig.from_dict(item)
                    models[mc.name] = mc
            except json.JSONDecodeError:
                # не валидный JSON — остаёмся на дефолтах
                models = {}
        if not models:
            for mc in dflt_models:
                models[mc.name] = mc

        gigaam_path = os.environ.get("GIGAAM_MODEL_PATH", "/models/gigaam-v4")

        return cls(
            host=os.environ.get("STT_HOST", "0.0.0.0"),
            port=int(os.environ.get("STT_PORT", "8000")),
            max_concurrent_jobs=_str_to_bool(os.environ.get("ENABLE_QUEUE"), True)
            and int(os.environ.get("MAX_CONCURRENT_JOBS", "1")),
            max_upload_mb=int(os.environ.get("MAX_UPLOAD_MB", "200")),
            max_segment_seconds=int(os.environ.get("MAX_SEGMENT_SECONDS", "30")),
            gigaam_encoder=os.environ.get(
                "GIGAAM_ENCODER", f"{gigaam_path}/gigaam_v4_e2e_rnnt_encoder_int8.onnx"
            ),
            gigaam_decoder=os.environ.get(
                "GIGAAM_DECODER", f"{gigaam_path}/gigaam_v4_e2e_rnnt_decoder.onnx"
            ),
            gigaam_joiner=os.environ.get(
                "GIGAAM_JOINER", f"{gigaam_path}/gigaam_v4_e2e_rnnt_joint.onnx"
            ),
            gigaam_tokens=os.environ.get(
                "GIGAAM_TOKENS", f"{gigaam_path}/gigaam_v4_e2e_rnnt_tokens.txt"
            ),
            gigaam_bpe_vocab=os.environ.get("GIGAAM_BPE_VOCAB", f"{gigaam_path}/bpe.vocab"),
            gigaam_hotwords_file=os.environ.get("GIGAAM_HOTWORDS_FILE", ""),
            whisper_model=os.environ.get("WHISPER_MODEL", "small"),
            whisper_path=os.environ.get("WHISPER_MODEL_PATH", ""),
            device=os.environ.get("DEVICE", "cpu"),
            compute_type=os.environ.get("COMPUTE_TYPE", "int8"),
            default_model=os.environ.get("DEFAULT_MODEL", "gigaam-v4"),
            models=models,
        )


settings = Settings.from_env()