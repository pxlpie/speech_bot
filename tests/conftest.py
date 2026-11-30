"""Настройка sys.path для запуска тестов из каталога tests/."""

from __future__ import annotations

import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))

# пакет `bot` лежит в ROOT/bot  -> добавляем ROOT
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

# пакет `stt` лежит в ROOT/stt/stt -> добавляем ROOT/stt
stt_parent = os.path.join(ROOT, "stt")
if stt_parent not in sys.path:
    sys.path.insert(0, stt_parent)