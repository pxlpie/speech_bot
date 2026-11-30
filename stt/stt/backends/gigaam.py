"""Backend GigaAM-v4 через sherpa-onnx (NeMo transducer, int8).

Согласно проверенным источникам (2026):
- официальные веса: ai-sage/GigaAM-v4 (MIT) / salute-developers/GigaAM;
- готовая ONNX-конвертация в sherpa-onnx NeMo transducer layout:
  CaptainBlt/diktum-gigaam-v4-sherpa (encoder int8 + decoder + joint + tokens).

Модель загружается один раз при создании объекта и переиспользуется.
"""

from __future__ import annotations

import logging
import os
from typing import Optional

logger = logging.getLogger("stt.backends.gigaam")


class GigaAMBackend:
    """Инференс GigaAM-v4 через sherpa-onnx OfflineRecognizer.

    Не требует PyTorch: работает на onnxruntime через sherpa-onnx,
    оптимально для CPU (int8), при желании можно CUDA.
    """

    SUPPORTED_DEVICES = ("cpu", "cuda", "coreml")

    def __init__(
        self,
        encoder: str,
        decoder: str,
        joiner: str,
        tokens: str,
        device: str = "cpu",
        compute_type: str = "int8",
        hotwords_file: str = "",
        bpe_vocab: str = "",
        language: str = "ru",
    ) -> None:
        self.encoder = encoder
        self.decoder = decoder
        self.joiner = joiner
        self.tokens = tokens
        self.device = device
        self.compute_type = compute_type
        self.hotwords_file = hotwords_file
        self.bpe_vocab = bpe_vocab
        self.language = language
        self._recognizer = None

    def _check_files(self) -> None:
        missing = [p for p in (self.encoder, self.decoder, self.joiner, self.tokens) if not p or not os.path.exists(p)]
        if missing:
            raise FileNotFoundError(
                "GigaAM-v4 модель не найдена. Убедитесь, что веса скачаны. Отсутствуют: "
                + ", ".join(missing)
            )

    def load(self) -> None:
        if self._recognizer is not None:
            return
        try:
            import sherpa_onnx  # noqa: F401
        except ImportError as e:  # pragma: no cover
            raise RuntimeError(
                "sherpa-onnx не установлен. Для GigaAM backend нужен sherpa-onnx."
            ) from e

        self._check_files()

        if self.device not in self.SUPPORTED_DEVICES:
            raise ValueError(f"Неподдерживаемое устройство для GigaAM: {self.device}")

        opts = {
            "encoder": self.encoder,
            "decoder": self.decoder,
            "joiner": self.joiner,
            "tokens": self.tokens,
            "num_threads": max(1, _default_threads()),
            "model_type": "nemo_transducer",
            "feature_dim": 64,
        }
        # hotwords и bpe-словарь включаем только если они реально есть
        if self.hotwords_file and os.path.exists(self.hotwords_file):
            opts["decoding_method"] = "modified_beam_search"
            opts["hotwords_file"] = self.hotwords_file
            opts["hotwords_score"] = 1.5
            if self.bpe_vocab and os.path.exists(self.bpe_vocab):
                opts["modeling_unit"] = "bpe"
                opts["bpe_vocab"] = self.bpe_vocab

        self._recognizer = sherpa_onnx.OfflineRecognizer.from_transducer(**opts)
        logger.info("GigaAM-v4 загружен (device=%s, compute=%s)", self.device, self.compute_type)

    async def transcribe(self, wav_path: str) -> str:
        """Расшифровать WAV 16 кГц mono. Синхронный яд ос выполняется в пуле потоков."""
        import asyncio

        if self._recognizer is None:
            self.load()

        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(None, self._transcribe_sync, wav_path)

    def _transcribe_sync(self, wav_path: str) -> str:
        import wave

        with wave.open(wav_path, "rb") as w:
            channels = w.getnchannels()
            rate = w.getframerate()
            frames = w.readframes(w.getnframes())
            sample_width = w.getsampwidth()

        # чтобы sherpa-onnx принял, гарантируем 16-bit mono 16k
        if rate != 16000 or channels != 1 or sample_width != 2:
            raise ValueError(f"Недопустимый WAV: rate={rate}, channels={channels}, width={sample_width}")

        # floats в диапазоне [-1, 1]
        import numpy as np

        audio = np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0

        stream = self._recognizer.create_stream()
        stream.accept_waveform(16000, audio)
        # для оффлайн RNN-T (sherpa-onnx) завершение ввода или separate-метод
        # input_finished не нужны; decode_stream обработает принятый сигнал.
        self._recognizer.decode_stream(stream)
        return stream.result.text.strip()


def _default_threads() -> int:
    try:
        import os as _os
        return int(_os.environ.get("NUM_THREADS", "4"))
    except Exception:
        return 4


def build_backend(cfg) -> GigaAMBackend:
    """Сборка backend из ModelConfig."""
    return GigaAMBackend(
        encoder=cfg.model_path + "/gigaam_v4_e2e_rnnt_encoder_int8.onnx",
        decoder=cfg.model_path + "/gigaam_v4_e2e_rnnt_decoder.onnx",
        joiner=cfg.model_path + "/gigaam_v4_e2e_rnnt_joint.onnx",
        tokens=cfg.model_path + "/gigaam_v4_e2e_rnnt_tokens.txt",
        device=cfg.device,
        compute_type=cfg.compute_type,
        language=cfg.language,
        hotwords_file=os.environ.get("GIGAAM_HOTWORDS_FILE", ""),
        bpe_vocab=os.environ.get("GIGAAM_BPE_VOCAB", cfg.model_path + "/bpe.vocab"),
    )