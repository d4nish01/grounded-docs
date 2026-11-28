"""Split documents into overlapping chunks that respect paragraph and word bounds."""
from __future__ import annotations

import re
from dataclasses import dataclass

_PARAGRAPH_RE = re.compile(r"\n\s*\n")


@dataclass(frozen=True)
class Chunk:
    text: str
    index: int  # position of the chunk within its source document


def _words(text: str) -> list[str]:
    return text.split()


def chunk_text(text: str, max_words: int = 220, overlap_words: int = 40) -> list[Chunk]:
    """Split *text* into chunks of at most *max_words* words.

    Paragraphs are kept whole where possible; chunks overlap by
    *overlap_words* words so facts that span a boundary are not lost.
    """
    if max_words <= 0:
        raise ValueError("max_words must be positive")
    if overlap_words >= max_words:
        raise ValueError("overlap_words must be smaller than max_words")

    text = text.strip()
    if not text:
        return []

    paragraphs = [p.strip() for p in _PARAGRAPH_RE.split(text) if p.strip()]

    chunks: list[str] = []
    current: list[str] = []
    current_len = 0

    def flush() -> None:
        nonlocal current, current_len
        if current:
            chunks.append(" ".join(current))
            # keep the tail words for overlap with the next chunk
            tail = " ".join(current).split()[-overlap_words:]
            current = list(tail)
            current_len = len(tail)

    for para in paragraphs:
        words = _words(para)
        if len(words) > max_words:
            # a single oversized paragraph: hard-split on word count
            start = 0
            while start < len(words):
                piece = words[start : start + max_words]
                if current and current_len + len(piece) > max_words:
                    flush()
                current.extend(piece)
                current_len += len(piece)
                flush()
                start += max_words - overlap_words
            continue
        if current_len + len(words) > max_words:
            flush()
        current.extend(words)
        current_len += len(words)

    if current and (chunks == [] or " ".join(current) not in chunks):
        # drop a trailing chunk that is only overlap words
        if current_len > overlap_words or not chunks:
            chunks.append(" ".join(current))

    return [Chunk(text=c, index=i) for i, c in enumerate(chunks)]
