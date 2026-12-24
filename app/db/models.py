"""Таблицы базы данных (SQLAlchemy ORM)."""

from datetime import datetime

from sqlalchemy import DateTime, ForeignKey, MetaData, String, Text, func
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


class Base(DeclarativeBase):
    metadata = MetaData(
        naming_convention={
            "ix": "ix_%(table_name)s_%(column_0_name)s",
            "uq": "uq_%(table_name)s_%(column_0_name)s",
            "fk": "fk_%(table_name)s_%(column_0_name)s_%(referred_table_name)s",
            "pk": "pk_%(table_name)s",
        }
    )


class User(Base):
    __tablename__ = "users"

    id: Mapped[int] = mapped_column(primary_key=True)
    username: Mapped[str] = mapped_column(String(50), unique=True)
    password_hash: Mapped[str] = mapped_column(String(255))


class Prediction(Base):
    """Один вызов модели: что прислали и какой версией модели ответили."""

    __tablename__ = "predictions"

    id: Mapped[int] = mapped_column(primary_key=True)
    text: Mapped[str] = mapped_column(Text)
    truncated: Mapped[bool]
    model_version: Mapped[str] = mapped_column(String(50), index=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())

    scores: Mapped[list["PredictionScore"]] = relationship(
        back_populates="prediction",
        cascade="all, delete-orphan",
        passive_deletes=True,
        order_by="PredictionScore.score.desc()",
    )

    @property
    def topics(self) -> list[str]:
        return [s.topic for s in self.scores if s.selected]


class PredictionScore(Base):
    """Оценка одной темы для одного предсказания, по 14 строк на вызов."""

    __tablename__ = "prediction_scores"

    prediction_id: Mapped[int] = mapped_column(ForeignKey("predictions.id", ondelete="CASCADE"), primary_key=True)
    topic: Mapped[str] = mapped_column(String(50), primary_key=True)
    score: Mapped[float]
    selected: Mapped[bool]

    prediction: Mapped[Prediction] = relationship(back_populates="scores")
