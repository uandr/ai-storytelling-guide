"""Основной сценарий: определить темы фрагмента и сохранить результат."""

from sqlalchemy.orm import Session

from app.db import repository
from app.db.models import Prediction, PredictionScore
from app.ml.classifier import TopicClassifier


def classify_and_save(session: Session, classifier: TopicClassifier, text: str) -> Prediction:
    result = classifier.predict(text)
    prediction = Prediction(
        text=text,
        truncated=result.truncated,
        model_version=classifier.version,
        scores=[PredictionScore(topic=t.topic, score=t.score, selected=t.selected) for t in result.topics],
    )
    return repository.add_prediction(session, prediction)
