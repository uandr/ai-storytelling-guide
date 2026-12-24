"""Сборка приложения: настройки, база данных, модель и маршруты."""

from collections import deque
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from time import perf_counter

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from starlette.middleware.base import RequestResponseEndpoint
from starlette.responses import Response

from app.api import auth, info, predictions
from app.api.errors import validation_error_handler
from app.config import Settings
from app.ml.classifier import TopicClassifier


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    settings: Settings = app.state.settings
    engine = create_engine(settings.database_url, pool_pre_ping=True)
    app.state.session_factory = sessionmaker(engine)
    app.state.classifier = TopicClassifier(settings.model_dir)
    app.state.forward_calls = 0
    app.state.forward_times_ms = deque(maxlen=1000)
    yield
    engine.dispose()


def create_app() -> FastAPI:
    app = FastAPI(
        title="AI-гид по Москве",
        version="1.0.0",
        description=(
            "Определяет темы интересов для фрагментов о достопримечательностях. "
            "Для удаления истории нажмите Authorize и введите логин и пароль администратора."
        ),
        lifespan=lifespan,
    )
    app.state.settings = Settings()

    @app.middleware("http")
    async def measure_forward(request: Request, call_next: RequestResponseEndpoint) -> Response:
        if request.method != "POST" or request.scope["path"] != "/forward":
            return await call_next(request)
        started = perf_counter()
        try:
            return await call_next(request)
        finally:
            app.state.forward_times_ms.append((perf_counter() - started) * 1000)
            app.state.forward_calls += 1

    app.add_exception_handler(RequestValidationError, validation_error_handler)
    app.include_router(info.router)
    app.include_router(auth.router)
    app.include_router(predictions.router)
    return app
