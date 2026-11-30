"""Обработка аудио: конвертация в WAV 16 кГц mono и нарезка на сегменты."""

from __future__ import annotations

import logging
import os
import subprocess
import tempfile
import wave
from typing import Optional

logger = logging.getLogger("stt.audio")

VAD_DONE = "done"
VAD_SPEECH = "speech"
VAD_SILENCE = "silence"


def convert_to_wav(src_path: str, dst_path: str) -> None:
    """Конвертация любого аудио/видео в WAV PCM16 16 кГц mono через ffmpeg.

    Ошибки поднимаются как AudioError.
    """
    cmd = [
        "ffmpeg",
        "-y",
        "-i",
        src_path,
        "-vn",
        "-ac",
        "1",
        "-ar",
        "16000",
        "-c:a",
        "pcm_s16le",
        "-f",
        "wav",
        dst_path,
    ]
    logger.debug("ffmpeg: %s", " ".join(cmd))
    proc = subprocess.run(cmd, capture_output=True)
    if proc.returncode != 0 or not os.path.exists(dst_path):
        raise RuntimeError(
            "ffmpeg failed: " + (proc.stderr.decode("utf-8", "ignore") or "unknown error")
        )


def wav_duration_seconds(path: str) -> float:
    """Длительность WAV в секундах."""
    with wave.open(path, "rb") as w:
        frames = w.getnframes()
        rate = w.getframerate()
        if rate <= 0:
            return 0.0
        return frames / float(rate)


def split_wav_by_silence(
    wav_path: str,
    workdir: str,
    max_segment: int = 30,
    min_silence: float = 0.6,
    silence_threshold_db: int = -30,
) -> list[str]:
    """Нарезка длинного WAV на куски по тишине через ffmpeg silencedetect.

    Режем длинные записи, чтобы не падать по памяти. Возвращает список
    путей к WAV-сегментам. Если файл короткий и один сегмент — вернёт его.
    """
    dur = wav_duration_seconds(wav_path)
    if dur <= max_segment:
        return [wav_path]

    # Получаем интервалы тишины
    cmd = ["ffmpeg", "-i", wav_path, "-af", f"silencedetect=n={silence_threshold_db}dB:d={min_silence}", "-f", "null", "-"]
    proc = subprocess.run(cmd, capture_output=True)
    stderr = proc.stderr.decode("utf-8", "ignore")

    # парсим времена silence_start / silence_end
    events = []
    lines = stderr.splitlines()
    i = 0
    while i < len(lines):
        line = lines[i]
        if "silence_start:" in line:
            start = float(line.split("silence_start:")[-1].strip().split()[0])
            end = None
            # ищем silence_end дальше
            j = i + 1
            while j < len(lines):
                if "silence_end:" in lines[j]:
                    end = float(lines[j].split("silence_end:")[-1].strip().split()[0])
                    break
                if "silence_start:" in lines[j]:
                    break
                j += 1
            events.append((start, end))
            i = j if end is not None else i + 1
        else:
            i += 1

    if not events:
        # тишины нет — режем жёстко по max_segment
        return _hard_split(wav_path, workdir, max_segment)

    cuts = [0.0]
    for start, end in events:
        if end is not None and end - start >= min_silence:
            mid = start + (end - start) / 2.0
            if mid > cuts[-1] + 1.0:
                cuts.append(mid)
    cuts.append(dur)

    segments = []
    with tempfile.NamedTemporaryFile(mode="w", delete=True, suffix=".txt", dir=workdir) as f:
        for idx in range(len(cuts) - 1):
            start = cuts[idx]
            length = cuts[idx + 1] - start
            if length < 0.5:
                continue
            seg_path = os.path.join(workdir, f"seg_{idx:04d}.wav")
            subprocess.run(
                [
                    "ffmpeg", "-y",
                    "-ss", f"{start:.3f}",
                    "-i", wav_path,
                    "-t", f"{length:.3f}",
                    "-c", "copy",
                    seg_path,
                ],
                capture_output=True,
            )
            segments.append(seg_path)

    # слепляем слишком короткие хвостовые сегменты
    merged = _merge_tiny(segments, workdir)
    return merged if merged else [wav_path]


def _hard_split(wav_path: str, workdir: str, max_segment: int) -> list[str]:
    dur = wav_duration_seconds(wav_path)
    segments = []
    n = int(dur // max_segment) + (1 if dur % max_segment else 0)
    for idx in range(n):
        start = idx * max_segment
        seg_path = os.path.join(workdir, f"hard_{idx:04d}.wav")
        subprocess.run(
            [
                "ffmpeg", "-y",
                "-ss", f"{start}",
                "-i", wav_path,
                "-t", str(max_segment),
                "-c", "copy",
                seg_path,
            ],
            capture_output=True,
        )
        segments.append(seg_path)
    return segments


def _merge_tiny(segments: list[str], workdir: str) -> list[str]:
    if len(segments) <= 1:
        return segments
    merged = []
    buffer = [segments[0]]
    for seg in segments[1:]:
        # если предыдущий буфер суммарно короткий и текущий тоже — копим
        if _total_duration(buffer) + wav_duration_seconds(seg) <= 5:
            buffer.append(seg)
        else:
            merged.append(_concat(buffer, workdir))
            buffer = [seg]
    if buffer:
        merged.append(_concat(buffer, workdir))
    return merged


def _total_duration(segments: list[str]) -> float:
    return sum(wav_duration_seconds(s) for s in segments)


def _concat(segments: list[str], workdir: str) -> str:
    if len(segments) == 1:
        return segments[0]
    list_file = os.path.join(workdir, "concat.txt")
    with open(list_file, "w") as f:
        for s in segments:
            f.write(f"file '{os.path.abspath(s)}'\n")
    out = os.path.join(workdir, f"merged_{os.getpid()}_{len(segments)}.wav")
    proc = subprocess.run(
        ["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", list_file, "-c", "copy", out],
        capture_output=True,
    )
    if proc.returncode != 0:
        # fallback: вернуть самый длинный
        return max(segments, key=wav_duration_seconds)
    return out