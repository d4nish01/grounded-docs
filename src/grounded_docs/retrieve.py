"""Rank stored chunks against a query."""
from __future__ import annotations

from dataclasses import dataclass

from .embeddings import Embedder, cosine
from .store import DocumentStore, StoredChunk


@dataclass(frozen=True)
class Hit:
    chunk: StoredChunk
    score: float


def retrieve(query: str, store: DocumentStore, embedder: Embedder, k: int = 5, min_score: float = 0.05) -> list[Hit]:
    qvec = embedder.embed(query)
    hits = [Hit(chunk=c, score=cosine(qvec, c.vector)) for c in store.all_chunks()]
    hits.sort(key=lambda h: h.score, reverse=True)
    return [h for h in hits[:k] if h.score > min_score]
