"""Сборка приложения: настройки, база данных, модель и маршруты."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.exceptions import RequestValidationError
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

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
    app.add_exception_handler(RequestValidationError, validation_error_handler)
    app.include_router(info.router)
    app.include_router(auth.router)
    app.include_router(predictions.router)
    return app
