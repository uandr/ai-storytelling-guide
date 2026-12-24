from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Path, Query, status

from app.api.deps import ClassifierDep, SessionDep, get_current_user
from app.db import repository
from app.ml.topics import Topic
from app.schemas.common import ErrorResponse
from app.schemas.predictions import DeleteResponse, ForwardRequest, HistoryItem, HistoryPage, PredictionResponse
from app.services import predictions

router = APIRouter()
MAX_INT = 2**31 - 1  # верхняя граница целых чисел в PostgreSQL


@router.post("/forward", tags=["Модель"], summary="Определить темы фрагмента")
def forward(body: ForwardRequest, session: SessionDep, classifier: ClassifierDep) -> PredictionResponse:
    """Возвращает темы, которым подходит фрагмент, и сохраняет результат в историю."""
    prediction = predictions.classify_and_save(session, classifier, body.text)
    return PredictionResponse.model_validate(prediction)


@router.get("/history", tags=["История"], summary="История предсказаний, новые сверху")
def history(
    session: SessionDep,
    topic: Annotated[Topic | None, Query(description="Только фрагменты, для которых выбрана эта тема")] = None,
    model_version: Annotated[str | None, Query(max_length=50, pattern=r"^[\w.-]+$")] = None,
    limit: Annotated[int, Query(gt=0, le=100)] = 20,
    offset: Annotated[int, Query(ge=0, le=MAX_INT)] = 0,
) -> HistoryPage:
    items, total = repository.list_predictions(
        session, topic=topic, model_version=model_version, limit=limit, offset=offset
    )
    return HistoryPage(
        total=total, limit=limit, offset=offset, items=[HistoryItem.model_validate(item) for item in items]
    )


@router.get(
    "/history/{prediction_id}",
    tags=["История"],
    summary="Одна запись истории",
    responses={404: {"model": ErrorResponse, "description": "Записи нет"}},
)
def history_item(session: SessionDep, prediction_id: Annotated[int, Path(gt=0, le=MAX_INT)]) -> HistoryItem:
    prediction = repository.get_prediction(session, prediction_id)
    if prediction is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Запись не найдена")
    return HistoryItem.model_validate(prediction)


@router.delete(
    "/history",
    tags=["История"],
    summary="Удалить всю историю, нужен JWT",
    dependencies=[Depends(get_current_user)],
    responses={401: {"model": ErrorResponse, "description": "Токена нет, он неверный или просрочен"}},
)
def delete_history(session: SessionDep) -> DeleteResponse:
    return DeleteResponse(deleted=repository.delete_predictions(session))
