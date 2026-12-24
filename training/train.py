"""Обучение TextCNN из ML.ipynb и сохранение весов для сервиса.

Запуск из корня репозитория: python -m training.train
Данные, разбиение, архитектура и seed те же, что в ноутбуке (seed 0).
"""

import copy
import json
import os
import random
from collections import Counter
from pathlib import Path

import natasha
import numpy as np
import onnxruntime as ort
import pandas as pd
import torch
from navec import Navec
from sklearn.metrics import average_precision_score, f1_score
from sklearn.model_selection import GroupShuffleSplit
from torch import nn

from app.ml.tokenizer import MAX_LEN, encode, tokenize
from app.ml.topics import TOPICS

DATA = Path("data")
OUT = Path("models/textcnn-v1")
MODEL_VERSION = "textcnn-v1"
SEED = 0
EPOCHS, PATIENCE, LR, BATCH = 15, 3, 2e-3, 64
LABELS = list(TOPICS)


class TextCNN(nn.Module):
    def __init__(self, emb, n_out=14, proj=128, filters=128, ks=(3, 5, 7), drop=0.3):
        super().__init__()
        self.emb = nn.Embedding.from_pretrained(torch.tensor(emb), freeze=True, padding_idx=0)
        self.proj = nn.Linear(emb.shape[1], proj)
        self.convs = nn.ModuleList([nn.Conv1d(proj, filters, k, padding=k // 2) for k in ks])
        self.drop = nn.Dropout(drop)
        self.out = nn.Linear(filters * len(ks), n_out)

    def forward(self, x):
        h = torch.relu(self.proj(self.emb(x)))
        return self.head(x, h)

    def head(self, x, h):
        mask = (x > 0).unsqueeze(1)
        h = h.transpose(1, 2)
        pooled = [torch.relu(c(h)).masked_fill(~mask, -1e4).max(2).values for c in self.convs]
        return self.out(self.drop(torch.cat(pooled, 1)))


class ServingModel(nn.Module):
    """Та же сеть для сервиса.

    Эмбеддинги navec заморожены, поэтому слой proj посчитан заранее для всего словаря:
    вместо 300 чисел на слово хранятся 128, а ответы не меняются.
    """

    def __init__(self, model: TextCNN):
        super().__init__()
        with torch.no_grad():
            table = torch.relu(model.proj(model.emb.weight))
        self.emb = nn.Embedding.from_pretrained(table, freeze=True)
        self.model = copy.deepcopy(model)
        del self.model.emb, self.model.proj

    def forward(self, x):
        return torch.sigmoid(self.model.head(x, self.emb(x)))


def load_data():
    df = (
        pd.read_csv(DATA / "fragments.csv")
        .merge(pd.read_csv(DATA / "labels_llm.csv", keep_default_na=False), on="fragment_id")
        .merge(pd.read_csv(DATA / "split.csv"), on="fragment_id")
    )
    df = df[df.junk == 0].reset_index(drop=True)
    y = np.array([[int(label in s.split(";")) for label in LABELS] for s in df.labels_llm], dtype=np.float32)
    in_train = df.split.eq("train").values
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.15, random_state=7)
    tr, va = next(splitter.split(df[in_train], groups=df[in_train].poi_id))
    idx = np.flatnonzero(in_train)
    return df, y, idx[tr], idx[va], np.flatnonzero(~in_train)


def build_vocab(tokens):
    navec = Navec.load(os.path.join(os.path.dirname(natasha.__file__), "data/emb/navec_news_v1_1B_250K_300d_100q.tar"))
    vocab = {"<pad>": 0, "<unk>": 1}
    for word in Counter(w for t in tokens for w in t):
        if word in navec:
            vocab.setdefault(word, len(vocab))
    emb = np.zeros((len(vocab), 300), dtype=np.float32)
    for word, i in vocab.items():
        if i > 1:
            emb[i] = navec[word]
    return vocab, emb


def predict(model, x):
    model.eval()
    with torch.no_grad():
        return np.concatenate([torch.sigmoid(model(x[i : i + 512])).numpy() for i in range(0, len(x), 512)])


def train(emb, x, y, tr, va):
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    model = TextCNN(emb)
    opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=LR)
    pos = y[tr].sum(0)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor((len(tr) - pos) / np.maximum(pos, 1), dtype=torch.float32))
    x_tr, y_tr = x[tr], torch.tensor(y[tr])
    best, best_state, bad = -1.0, None, 0
    for epoch in range(EPOCHS):
        model.train()
        order = torch.randperm(len(tr))
        for i in range(0, len(order), BATCH):
            b = order[i : i + BATCH]
            opt.zero_grad()
            loss_fn(model(x_tr[b]), y_tr[b]).backward()
            opt.step()
        ap = average_precision_score(y[va], predict(model, x[va]), average="macro")
        print(f"эпоха {epoch + 1}: macro-AP на валидации {ap:.3f}")
        if ap > best:
            best, bad = ap, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= PATIENCE:
                break
    model.load_state_dict(best_state)
    return model


def tune_thresholds(y, p):
    """Для каждой темы порог, при котором F1 на валидации максимальный."""
    grid = np.linspace(0.05, 0.95, 19)
    return np.array(
        [grid[np.argmax([f1_score(y[:, j], p[:, j] >= t, zero_division=0) for t in grid])] for j in range(y.shape[1])]
    )


def main():
    df, y, tr, va, te = load_data()
    tokens = [tokenize(t) for t in df.text]
    vocab, emb = build_vocab(tokens)
    x = torch.tensor(np.stack([encode(t, vocab) for t in tokens]))
    model = train(emb, x, y, tr, va)
    thresholds = tune_thresholds(y[va], predict(model, x[va]))

    OUT.mkdir(parents=True, exist_ok=True)
    serving = ServingModel(model).eval()
    torch.onnx.export(
        serving,
        (x[:2],),
        OUT / "model.onnx",
        input_names=["tokens"],
        output_names=["scores"],
        dynamic_shapes=({0: torch.export.Dim("batch")},),
        external_data=False,
    )
    (OUT / "vocab.txt").write_text("\n".join(vocab), encoding="utf-8")

    # метрики считаем уже по сохранённому файлу, то есть по той модели, которая отвечает в сервисе
    session = ort.InferenceSession(OUT / "model.onnx", providers=["CPUExecutionProvider"])
    scores = session.run(None, {"tokens": x[te].numpy()})[0]
    print("расхождение ONNX и PyTorch:", float(np.abs(scores - predict(model, x[te])).max()))
    selected = scores >= thresholds
    config = {
        "version": MODEL_VERSION,
        "architecture": "TextCNN поверх эмбеддингов navec",
        "max_words": MAX_LEN,
        "topics": [{"name": n, "threshold": round(float(t), 2)} for n, t in zip(LABELS, thresholds, strict=True)],
        "test_metrics": {
            "macro_ap": round(float(average_precision_score(y[te], scores, average="macro")), 3),
            "macro_f1": round(float(f1_score(y[te], selected, average="macro", zero_division=0)), 3),
            "micro_f1": round(float(f1_score(y[te], selected, average="micro", zero_division=0)), 3),
        },
    }
    (OUT / "config.json").write_text(json.dumps(config, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("метрики на тесте:", config["test_metrics"])


if __name__ == "__main__":
    main()
