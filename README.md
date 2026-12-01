# Self-hosted Telegram-бот для расшифровки голосовых

> **Вайб-кодинг проект (vibe coding).** Собран в основном голосовым/быстрым
> прототипированием с ассистентом — перед запуском в проде рекомендуется
> самостоятельно проверить код, безопасность и лимиты.

Полностью локальный (self-hosted) стек: **Telegram-бот на aiogram 3** +
**STT-сервер с OpenAI-совместимым API `/v1/audio/transcriptions`**, работающий на
своих STT-моделях (**GigaAM-v4** от Сбера и **faster-whisper**) на вашем сервере.

**Никаких облачных API** (OpenAI, Groq, ElevenLabs и т.п.) — всё аудио
обрабатывается локально и никуда не отправляется.

---

## Оглавление

- [Что умеет бот](#что-умеет-бот)
- [Архитектура](#архитектура)
- [Структура проекта](#структура-проекта)
- [Быстрый старт](#быстрый-старт)
- [Как получить BOT_TOKEN через @BotFather](#как-получить-bot_token-через-botfather)
- [Настройка доступа](#настройка-доступа)
- [Команды админа](#команды-админа)
- [Работа в группах](#работа-в-группах)
- [Добавление/смена STT-модели](#добавлениесмена-stt-модели)
- [Проверка работоспособности](#проверка-работоспособности)
- [Локальный запуск без Docker (macOS)](#локальный-запуск-без-docker-macos)
- [CUDA (GPU)](#cuda-gpu)
- [Тесты](#тесты)
- [Лицензия](#лицензия)

---

## Что умеет бот

- Расшифровывает **голосовые**, **аудио**, **видео**, **видеокружки** и
  **документы с аудио/видео** в текст.
- Результат приходит в виде **свёрнутой цитаты** (`<blockquote expandable>`) —
  длинный текст не занимает весь экран, его можно раскрыть тапом.
- Работает в **личке** (только для разрешённых пользователей) и в **группах**
  (для всех участников разрешённой группы).
- **Автоматически разрешает группу** при добавлении в неё — без ручных команд.
- **Пауза** и **статус** — управляются админом командами в личке.
- Хранит состояние (разрешённые группы, пауза) в JSON-файле, который переживает
  перезапуск.
- Длинные записи режутся на сегменты (VAD/чанкинг), чтобы не падать по памяти.
- Всё локально, без облачных сервисов.

---

## Архитектура

```
Telegram --> bot (aiogram) --> HTTP POST /v1/audio/transcriptions --> STT-сервер (модель)
                ^                                                                  |
                +-------------- ответ текстом {"text": "..."} <--------------------+
```

- **bot/** — aiogram-бот: принимает медиа, скачивает во временный каталог,
  отправляет на STT и отвечает текстом + обрабатывает доступ/паузу/группы.
- **stt/** — FastAPI-сервер: конвертирует файл в WAV 16 кГц mono через ffmpeg,
  режет длинные записи, запускает выбранную модель и возвращает текст.

Оба сервиса живут в одной docker-сети (`stt_net`). Порт STT **не публикуется
наружу** (`expose`, без `ports`) — обратиться к нему извне нельзя.

---

## Структура проекта

```
.
├── bot/
│   ├── main.py            # точка входа aiogram (long polling)
│   ├── config.py          # настройки бота из окружения
│   ├── handlers.py        # приём медиа, доступ, пауза, группы, команды админа
│   ├── state.py           # JSON-хранилище (разрешённые группы, пауза)
│   ├── stt_client.py      # клиент OpenAI-совместимого STT API
│   ├── requirements.txt
│   └── Dockerfile
├── stt/
│   ├── main.py            # FastAPI-сервер, /v1/audio/transcriptions + /health
│   ├── config.py          # конфиг моделей из окружения
│   ├── audio.py           # ffmpeg -> WAV 16k mono, VAD/чанкинг
│   ├── queue.py           # ограничение параллельных задач
│   ├── backends/
│   │   ├── gigaam.py          # GigaAM-v4 через sherpa-onnx
│   │   └── faster_whisper.py  # faster-whisper (fallback)
│   ├── scripts/download_models.py   # скачивание весов в volume
│   ├── requirements.txt
│   └── Dockerfile
├── docker-compose.yml
├── .env.example
├── README.md
└── tests/
```

---

## Быстрый старт

Требования: **Docker** и **docker compose** (plugin).

1. **Получите токен бота** (см. [ниже](#как-получить-bot_token-через-botfather)).
2. Скопируйте и заполните конфиг:
   ```bash
   cp .env.example .env
   # отредактируйте .env: BOT_TOKEN, ALLOWED_USERS
   ```
3. Соберите и запустите:
   ```bash
   docker compose up -d --build
   ```
   При первом старте сервис `stt` скачает веса GigaAM-v4 в Docker volume
   (`stt_models`, ~260 МБ). Повторные старты веса не перекачивают.
4. Логи: `docker compose logs -f`.
5. Отправьте боту голосовое — получите расшифровку.

Остановка: `docker compose down`. С удалением volume с моделями:
`docker compose down -v`.

> **Внимание (вайб-кодинг):** установленные в файлах версии зависимостей и
> сервисные настройки рассчитаны на типовой сценарий. Проверьте лимиты
> (`MAX_FILE_MB`, `MAX_CONCURRENT_JOBS`) под вашу нагрузку.

---

## Как получить BOT_TOKEN через @BotFather

1. Откройте в Telegram [@BotFather](https://t.me/BotFather).
2. `/newbot` → введите имя бота, затем username, оканчивающийся на `bot`.
3. BotFather вернёт токен вида `123456789:AAE...` — вставьте его в `.env`
   как `BOT_TOKEN=...`.
4. (Опционально) `/setprivacy` → `Disable`, если хотите, чтобы бот работал в группах.

---

## Настройка доступа

| Переменная | По умолчанию | Описание |
|---|---|---|
| `BOT_TOKEN` | — | Обязательная. Токен от @BotFather. |
| `STT_URL` | `http://stt:8000/v1/audio/transcriptions` | Адрес STT-сервера. |
| `STT_MODEL` | `gigaam-v4` | Модель по умолчанию. |
| `ALLOWED_USERS` | — | ID через запятую, которым доступен бот **в личке**. |
| `ADMIN_ID` | `ALLOWED_USERS` | ID админов (управление паузой/группами). Если не задан — админы = ALLOWED_USERS. |
| `MAX_FILE_MB` | `25` | Максимальный размер медиафайла. |
| `MAX_CONCURRENT_JOBS` | `1` | Параллельных расшифровок. |
| `ALLOWED_LANGUAGES` | `ru` | Язык распознавания. |
| `STATE_FILE` | `bot_state.json` | Путь к файлу состояния (в Docker — в volume). |

**Как это работает:**
- **Личка:** бот отвечает только тем, кто есть в `ALLOWED_USERS`. Остальным — «Доступ запрещён».
- **Группы:** при добавлении бота группа автоматически разрешается, и распознавание
  становится доступно **всем участникам** (без проверки `ALLOWED_USERS`).

---

## Команды админа

Доступны **только в личке** и **только администраторам** (по умолчанию — те же
`ALLOWED_USERS`). Не-админ в личке получает «Доступ запрещён».

| Команда | Описание |
|---|---|
| `/start` | Краткое описание бота (в группе отвечает всем) |
| `/pause` | Приостановить бота (молчит везде) |
| `/resume` | Возобновить работу |
| `/status` | Статус: ✅/⛔ + список разрешённых групп (название и `id`) |
| `/listgroups` | Список разрешённых групп (название и `id`) |
| `/allowgroup <chat_id>` | Добавить группу по её числовому ID |
| `/revokegroup <chat_id>` | Отозвать доступ группы по её ID |

---

## Работа в группах

1. Добавьте бота в группу — он **сразу** заносит её в список разрешённых и
   пишет приветствие. В приветствии выводится **ID группы** (его можно
   использовать в `/allowgroup` и `/revokegroup`).
2. Теперь бот расшифровывает голосовые/аудио/видео **всем участникам** группы.
3. Если группа была добавлена боту до деплоя — она разрешится автоматически
   при первом же сообщении.
4. Список разрешённых групп — командой `/listgroups` (или `/status`).
5. Добавить/отозвать группу вручную по ID — `/allowgroup <chat_id>` и
   `/revokegroup <chat_id>`.

---

## Добавление/смена STT-модели

По умолчанию зарегистрированы:

| Имя | Backend | Примечание |
|---|---|---|
| `gigaam-v4` | gigaam (sherpa-onnx) | Основная русская модель, int8 |
| `whisper-small` | faster-whisper | fallback |

Переключить модель по умолчанию — `DEFAULT_MODEL` в `.env`. Добавить новую —
описать её в списке `models` в `stt/stt/config.py`.

GigaAM-v4: сервер ожидает sherpa-onnx **NeMo transducer** layout (int8):
```
gigaam_v4_e2e_rnnt_encoder_int8.onnx
gigaam_v4_e2e_rnnt_decoder.onnx
gigaam_v4_e2e_rnnt_joint.onnx
gigaam_v4_e2e_rnnt_tokens.txt
bpe.vocab
```
Эти файлы скачивает скрипт `stt/scripts/download_models.py` из репозитория
`CaptainBlt/diktum-gigaam-v4-sherpa` (MIT, основан на официальных весах
`ai-sage/GigaAM-v4`).

---

## Проверка работоспособности

STT-сервер не публикует порт наружу, поэтому для проверки с хоста используйте
`docker compose exec`:

```bash
docker compose exec stt curl -s http://localhost:8000/health
# => {"status":"ok","model":"gigaam-v4","active_jobs":0}
```

Проверка расшифровки OGG:

```bash
docker compose cp /tmp/test.ogg stt:/tmp/test.ogg
docker compose exec stt curl -X POST http://localhost:8000/v1/audio/transcriptions \
  -F "file=@/tmp/test.ogg" -F "model=gigaam-v4" -F "language=ru"
```

Проверка бота: напишите боту голосовое в личке (если вы в `ALLOWED_USERS`) или
добавьте его в группу и отправьте голосовое там.

---

## Локальный запуск без Docker (macOS)

```bash
# 1. venv и зависимости
python3 -m venv .venv
.venv/bin/pip install -U pip
.venv/bin/pip install fastapi "uvicorn[standard]" python-multipart numpy httpx aiogram sherpa-onnx faster-whisper huggingface_hub

# 2. веса модели
mkdir -p models/gigaam-v4
GIGAAM_MODEL_PATH="$PWD/models/gigaam-v4" .venv/bin/python stt/scripts/download_models.py

# 3. env и запуск
set -a && . ./.env && set +a
PYTHONPATH="stt" .venv/bin/uvicorn stt.main:app --host 127.0.0.1 --port 8000 &   # STT
.venv/bin/python -m bot.main &                                                 # бот
```

> **Почему `PYTHONPATH="stt"`:** пакет лежит в `stt/stt/`, поэтому модуль
> `stt.main:app` импортируется только если каталог `stt/` в пути. В Docker
> (`WORKDIR=/app`) это работает автоматически.

---

## CUDA (GPU)

По умолчанию всё работает на **CPU** (`DEVICE=cpu`, `COMPUTE_TYPE=int8`).
Для CUDA: задайте `DEVICE=cuda`, `COMPUTE_TYPE=float16`, установите NVIDIA
runtime и добавьте в `docker-compose.yml` для сервиса `stt`:

```yaml
deploy:
  resources:
    reservations:
      devices:
        - driver: nvidia
          count: all
          capabilities: [gpu]
```

---

## Тесты

```bash
cd tests && python -m pytest -q
```

Покрытие: `/health`, обработка OGG, ошибка при недоступном STT, ограничение по
`ALLOWED_USERS`, логика состояния (пауза/группы).

---

## Лицензия

MIT. Проект является **вайб-кодинг** разработкой; модель GigaAM-v4 и её ONNX —
MIT / Apache-2.0 (см. репозитории моделей).
