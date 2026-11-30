# Telegram-бот (aiogram, long polling)
FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

COPY requirements.txt /app/requirements.txt
RUN pip install --upgrade pip && pip install -r /app/requirements.txt

# Файлы складываем в /app/bot/, чтобы сформировать пакет `bot`
# (main.py использует относительные импорты, запуск через -m bot.main)
COPY . /app/bot/

WORKDIR /app

# не запускаем ничего до передачи BOT_TOKEN из compose
CMD ["python", "-m", "bot.main"]