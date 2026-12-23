import re
from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field, field_validator

from app.ml.topics import Topic

EXAMPLE_TEXT = (
    "В 1901 году в Большом зале консерватории прошёл первый симфонический концерт. "
    "Здесь выступали Рахманинов и Скрябин, а оркестром дирижировал Сафонов."
)


class ForwardRequest(BaseModel):
    model_config = ConfigDict(
        extra="forbid", str_strip_whitespace=True, json_schema_extra={"examples": [{"text": EXAMPLE_TEXT}]}
    )

    text: str = Field(min_length=1, max_length=10_000, description="Фрагмент описания достопримечательности на русском")

    @field_validator("text")
    @classmethod
    def check_text(cls, value: str) -> str:
        if "\x00" in value:
            raise ValueError("текст содержит недопустимый символ")
        if not re.search("[а-яё]", value, re.IGNORECASE):
            raise ValueError("нужен текст на русском языке")
        return value


class TopicScore(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    topic: Topic
    score: float = Field(ge=0, le=1, description="Оценка модели, чем больше, тем увереннее")
    selected: bool = Field(description="Оценка не ниже порога темы")


class PredictionResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    model_version: str
    created_at: datetime
    truncated: bool = Field(description="Текст длиннее 160 слов, модель видела только начало")
    topics: list[Topic] = Field(description="Выбранные темы, от самой уверенной")
    scores: list[TopicScore] = Field(description="Оценки по всем темам")


class HistoryItem(PredictionResponse):
    text: str


class HistoryPage(BaseModel):
    total: int = Field(description="Сколько записей подходит под фильтры")
    limit: int
    offset: int
    items: list[HistoryItem]


class DeleteResponse(BaseModel):
    deleted: int = Field(description="Сколько записей удалено")
