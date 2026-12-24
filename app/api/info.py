import numpy as np
from fastapi import APIRouter, HTTPException, Request, status
from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError

from app.api.deps import ClassifierDep, SessionDep
from app.schemas.common import ErrorResponse
from app.schemas.info import HealthResponse, InfoResponse, StatsResponse

router = APIRouter(tags=["Сервис"])


@router.get("/info", summary="Что делает сервис и какая модель внутри")
def info(classifier: ClassifierDep) -> InfoResponse:
    return InfoResponse(
        name="AI-гид по Москве: темы фрагментов",
        description=(
            "Сервис определяет, каким интересам туриста подходит фрагмент текста о достопримечательности. "
            "По этим темам AI-гид отбирает фрагменты для персонального рассказа."
        ),
        model=classifier.config,
    )


@router.get(
    "/health",
    summary="Готов ли сервис отвечать",
    responses={503: {"model": ErrorResponse, "description": "База данных недоступна"}},
)
def health(session: SessionDep) -> HealthResponse:
    try:
        session.execute(text("SELECT 1"))
    except SQLAlchemyError as exc:
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, "База данных недоступна") from exc
    return HealthResponse()


@router.get("/stats", summary="Число вызовов /forward и время обработки в миллисекундах")
async def stats(request: Request) -> StatsResponse:
    state = request.app.state
    times = list(state.forward_times_ms)
    p50, p95 = np.percentile(times, [50, 95]).tolist() if times else (None, None)
    return StatsResponse(total_calls=state.forward_calls, sample_size=len(times), p50_ms=p50, p95_ms=p95)
