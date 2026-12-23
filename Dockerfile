FROM python:3.13-slim

ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 ORT_DISABLE_TELEMETRY=1
WORKDIR /srv

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY models ./models
COPY alembic.ini ./
COPY migrations ./migrations
COPY app ./app

# сервис работает от обычного пользователя, а файлы приложения принадлежат root и доступны только на чтение
RUN useradd --no-create-home --uid 1000 guide
USER guide

EXPOSE 8000

# миграции и начальные данные при каждом старте: повторный запуск ничего не ломает
CMD ["sh", "-c", "alembic upgrade head && python -m app.seed && exec uvicorn app.main:create_app --factory --host 0.0.0.0 --port 8000"]
