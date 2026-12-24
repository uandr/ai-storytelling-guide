"""Обученная модель: загрузка весов и предсказание."""

import json
from dataclasses import dataclass
from pathlib import Path

import onnxruntime as ort  # type: ignore[import-untyped]

from app.ml.tokenizer import PAD_ID, UNK_ID, encode, tokenize
from app.ml.topics import TOPICS


@dataclass(frozen=True)
class TopicResult:
    topic: str
    score: float
    selected: bool


@dataclass(frozen=True)
class Classification:
    topics: list[TopicResult]
    truncated: bool


class TopicClassifier:
    def __init__(self, model_dir: Path):
        self.config = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
        words = (model_dir / "vocab.txt").read_text(encoding="utf-8").split("\n")
        self.vocab = {word: i for i, word in enumerate(words)}
        self.session = ort.InferenceSession(model_dir / "model.onnx", providers=["CPUExecutionProvider"])
        if [t["name"] for t in self.config["topics"]] != list(TOPICS):
            raise ValueError("Темы в config.json не совпадают со списком тем сервиса")
        if self.vocab.get("<pad>") != PAD_ID or self.vocab.get("<unk>") != UNK_ID:
            raise ValueError("Словарь vocab.txt повреждён")

    @property
    def version(self) -> str:
        return self.config["version"]

    def predict(self, text: str) -> Classification:
        """Оценки по всем темам, от самой уверенной к наименее уверенной."""
        tokens = tokenize(text)
        max_words = self.config["max_words"]
        batch = encode(tokens, self.vocab, max_words)[None, :]
        scores = self.session.run(None, {"tokens": batch})[0][0]
        topics = [
            TopicResult(topic["name"], round(float(score), 4), bool(score >= topic["threshold"]))
            for topic, score in zip(self.config["topics"], scores, strict=True)
        ]
        topics.sort(key=lambda t: t.score, reverse=True)
        return Classification(topics=topics, truncated=len(tokens) > max_words)
