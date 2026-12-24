"""Подготовка текста. Этот код используют и обучение, и сервис, поэтому тексты обрабатываются одинаково."""

import re
import unicodedata

import numpy as np

PAD_ID, UNK_ID = 0, 1
MAX_LEN = 160  # столько слов видит модель, остальное отбрасывается

_TOKEN = re.compile(r"[а-яёa-z]+|\d+")
_STRESS_MARK = "\u0301"


def tokenize(text: str) -> list[str]:
    text = unicodedata.normalize("NFC", text).replace(_STRESS_MARK, "")
    return _TOKEN.findall(text.lower().replace("ё", "е"))


def encode(tokens: list[str], vocab: dict[str, int], max_len: int = MAX_LEN) -> np.ndarray:
    """Номера слов из словаря, дополненные нулями до max_len."""
    ids = [vocab.get(token, UNK_ID) for token in tokens[:max_len]]
    return np.array(ids + [PAD_ID] * (max_len - len(ids)), dtype=np.int64)
