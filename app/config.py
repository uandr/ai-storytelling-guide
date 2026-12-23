"""Настройки из переменных окружения или файла .env."""

from pathlib import Path

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class DatabaseSettings(BaseSettings):
    """Нужны всем: сервису, миграциям и загрузке начальных данных."""

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    database_url: str


class Settings(DatabaseSettings):
    jwt_secret: SecretStr = Field(min_length=32)
    jwt_expire_minutes: int = Field(default=60, gt=0)
    model_dir: Path = Path("models/textcnn-v1")


class SeedSettings(DatabaseSettings):
    admin_username: str = Field(min_length=1, max_length=50)
    admin_password: SecretStr = Field(min_length=8)
