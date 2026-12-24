"""Проверка пароля, выдача и проверка JWT."""

from datetime import UTC, datetime, timedelta

import jwt
from pwdlib import PasswordHash
from sqlalchemy.orm import Session

from app.config import Settings
from app.db import repository
from app.db.models import User

ALGORITHM = "HS256"
password_hasher = PasswordHash.recommended()
# сверяем пароль и тогда, когда логина нет в базе, чтобы время ответа не выдавало существующие логины
_DUMMY_HASH = password_hasher.hash("dummy-password")


def authenticate(session: Session, username: str, password: str) -> User | None:
    user = repository.get_user_by_username(session, username) if username.isprintable() else None
    password_ok = password_hasher.verify(password, user.password_hash if user else _DUMMY_HASH)
    return user if user and password_ok else None


def create_access_token(user: User, settings: Settings) -> str:
    now = datetime.now(UTC)
    payload = {"sub": str(user.id), "iat": now, "exp": now + timedelta(minutes=settings.jwt_expire_minutes)}
    return jwt.encode(payload, settings.jwt_secret.get_secret_value(), algorithm=ALGORITHM)


def get_user_by_token(session: Session, token: str, settings: Settings) -> User | None:
    """None, если подпись неверная, срок истёк или пользователя больше нет."""
    try:
        payload = jwt.decode(
            token,
            settings.jwt_secret.get_secret_value(),
            algorithms=[ALGORITHM],
            options={"require": ["sub", "exp"]},
        )
        return repository.get_user(session, int(payload["sub"]))
    except (jwt.InvalidTokenError, ValueError):
        return None
