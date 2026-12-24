from typing import Literal

from pydantic import BaseModel, Field

from app.ml.topics import Topic


class TopicInfo(BaseModel):
    name: Topic
    threshold: float = Field(description="Тема выбирается, если её оценка не ниже порога")


class ModelMetrics(BaseModel):
    macro_ap: float
    macro_f1: float
    micro_f1: float


class ModelInfo(BaseModel):
    version: str
    architecture: str
    max_words: int = Field(description="Сколько первых слов текста видит модель")
    topics: list[TopicInfo]
    test_metrics: ModelMetrics


class InfoResponse(BaseModel):
    name: str
    description: str
    model: ModelInfo


class HealthResponse(BaseModel):
    status: Literal["ok"] = "ok"


class StatsResponse(BaseModel):
    total_calls: int
    sample_size: int
    p50_ms: float | None
    p95_ms: float | None
