"""Зависимости, которые FastAPI передаёт в маршруты через Depends."""

from collections.abc import Iterator
from typing import Annotated

from fastapi import Depends, HTTPException, Request, status
from fastapi.security import OAuth2PasswordBearer
from sqlalchemy.orm import Session

from app.config import Settings
from app.db.models import User
from app.ml.classifier import TopicClassifier
from app.services import auth

oauth2_scheme = OAuth2PasswordBearer(tokenUrl="auth/token")


def get_session(request: Request) -> Iterator[Session]:
    with request.app.state.session_factory() as session:
        yield session


def get_settings(request: Request) -> Settings:
    return request.app.state.settings


def get_classifier(request: Request) -> TopicClassifier:
    return request.app.state.classifier


SessionDep = Annotated[Session, Depends(get_session)]
SettingsDep = Annotated[Settings, Depends(get_settings)]
ClassifierDep = Annotated[TopicClassifier, Depends(get_classifier)]


def get_current_user(token: Annotated[str, Depends(oauth2_scheme)], session: SessionDep, settings: SettingsDep) -> User:
    user = auth.get_user_by_token(session, token, settings)
    if user is None:
        raise HTTPException(
            status.HTTP_401_UNAUTHORIZED, "Токен неверный или просрочен", headers={"WWW-Authenticate": "Bearer"}
        )
    return user


CurrentUser = Annotated[User, Depends(get_current_user)]
