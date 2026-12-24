"""Все запросы к базе данных."""

from sqlalchemy import delete, func, select
from sqlalchemy.orm import Session, selectinload

from app.db.models import Prediction, PredictionScore, User


def get_user(session: Session, user_id: int) -> User | None:
    return session.get(User, user_id)


def get_user_by_username(session: Session, username: str) -> User | None:
    return session.scalar(select(User).where(User.username == username))


def add_prediction(session: Session, prediction: Prediction) -> Prediction:
    session.add(prediction)
    session.commit()
    return prediction


def get_prediction(session: Session, prediction_id: int) -> Prediction | None:
    return session.get(Prediction, prediction_id)


def list_predictions(
    session: Session, *, topic: str | None, model_version: str | None, limit: int, offset: int
) -> tuple[list[Prediction], int]:
    """Сначала фильтры, потом страница. Порядок по id, поэтому страницы не пересекаются."""
    query = select(Prediction)
    if topic is not None:
        query = query.where(Prediction.scores.any((PredictionScore.topic == topic) & PredictionScore.selected))
    if model_version is not None:
        query = query.where(Prediction.model_version == model_version)

    total = session.scalar(select(func.count()).select_from(query.subquery())) or 0
    page = query.options(selectinload(Prediction.scores)).order_by(Prediction.id.desc()).limit(limit).offset(offset)
    return list(session.scalars(page)), total


def delete_predictions(session: Session) -> int:
    session.execute(delete(PredictionScore))
    deleted = session.connection().execute(delete(Prediction)).rowcount
    session.commit()
    return deleted
