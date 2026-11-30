"""Embedding backends.

The default is a pure-Python TF-IDF vectorizer: zero dependencies, fully
deterministic, and surprisingly strong for keyword-heavy document Q&A.
A sentence-transformers backend can be plugged in via the same protocol
when semantic recall matters more than footprint.
"""
from __future__ import annotations

import math
import re
from collections import Counter
from typing import Iterable, Protocol

_TOKEN_RE = re.compile(r"[a-z0-9]+")

Vector = list[float]

# Very common English words carry no topical signal. Without this filter a
# question like "What is X?" matches any chunk containing "is" or "the".
STOPWORDS = frozenset(
    "a an the is are was were be been of in on at to for and or but with by as "
    "it its this that these those what which who how does do did can could "
    "should would will from into than then there their about".split()
)


class Embedder(Protocol):
    def fit(self, corpus: Iterable[str]) -> None: ...
    def embed(self, text: str) -> Vector: ...
    @property
    def dims(self) -> int: ...


def tokenize(text: str) -> list[str]:
    return [t for t in _TOKEN_RE.findall(text.lower()) if t not in STOPWORDS]


class TfidfEmbedder:
    """TF-IDF embedder over a fitted vocabulary, with L2-normalised vectors."""

    def __init__(self) -> None:
        self.vocab: dict[str, int] = {}
        self.idf: list[float] = []

    @property
    def dims(self) -> int:
        return len(self.vocab)

    def fit(self, corpus: Iterable[str]) -> None:
        docs = [tokenize(t) for t in corpus]
        df: Counter[str] = Counter()
        for toks in docs:
            df.update(set(toks))
        # stable ordering keeps vectors reproducible across runs
        terms = sorted(df)
        self.vocab = {t: i for i, t in enumerate(terms)}
        n = max(len(docs), 1)
        self.idf = [math.log((1 + n) / (1 + df[t])) + 1.0 for t in terms]

    def embed(self, text: str) -> Vector:
        if not self.vocab:
            raise RuntimeError("embedder is not fitted; call fit() first")
        tf: Counter[str] = Counter(tokenize(text))
        vec = [0.0] * len(self.vocab)
        for term, count in tf.items():
            i = self.vocab.get(term)
            if i is not None:
                vec[i] = (1.0 + math.log(count)) * self.idf[i]
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]


def cosine(a: Vector, b: Vector) -> float:
    return sum(x * y for x, y in zip(a, b))
