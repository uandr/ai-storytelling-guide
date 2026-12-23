"""Начальные данные: администратор из переменных ADMIN_USERNAME и ADMIN_PASSWORD.

Запуск: python -m app.seed. Повторный запуск безопасен, он только обновит пароль.
"""

from sqlalchemy import create_engine
from sqlalchemy.orm import Session

from app.config import SeedSettings
from app.db import repository
from app.db.models import User
from app.services.auth import password_hasher


def main() -> None:
    settings = SeedSettings()
    with Session(create_engine(settings.database_url)) as session:
        user = repository.get_user_by_username(session, settings.admin_username)
        if user is None:
            user = User(username=settings.admin_username)
            session.add(user)
        user.password_hash = password_hasher.hash(settings.admin_password.get_secret_value())
        session.commit()
    print(f"Администратор {settings.admin_username} готов")


if __name__ == "__main__":
    main()
