"""Build grounded answers from retrieved chunks.

Two modes:
- "extractive": no LLM needed. Returns the top passages stitched together,
  each with its [n] citation. Always available, always grounded.
- "llm": sends the chunks and question to any OpenAI-compatible chat
  endpoint with instructions to answer only from the context and cite [n].
"""
from __future__ import annotations

import json
import os
import re
import urllib.request

from .retrieve import Hit

SYSTEM_PROMPT = (
    "You are GroundedDocs. Answer the user's question using ONLY the numbered "
    "context passages below. Cite the passage number in square brackets, like "
    "[1] or [2], right after each claim. If the passages do not contain the "
    "answer, say exactly: \"I don't have enough information in the documents "
    "to answer that.\" Never use outside knowledge."
)

_CITATION_RE = re.compile(r"\[(\d+)\]")


def build_prompt(question: str, hits: list[Hit]) -> str:
    parts = []
    for i, h in enumerate(hits, 1):
        parts.append(f"[{i}] (from {h.chunk.title}) {h.chunk.text}")
    context = "\n\n".join(parts)
    return f"Context passages:\n{context}\n\nQuestion: {question}"


def citations_used(answer: str) -> set[int]:
    return {int(n) for n in _CITATION_RE.findall(answer)}


def validate_citations(answer: str, n_passages: int) -> list[str]:
    """Return problems: citations that point at passages that do not exist."""
    bad = [n for n in citations_used(answer) if n < 1 or n > n_passages]
    return [f"citation [{n}] has no matching passage" for n in sorted(bad)]


def answer_extractive(question: str, hits: list[Hit]) -> str:
    if not hits:
        return "I don't have enough information in the documents to answer that."
    lines = []
    for i, h in enumerate(hits, 1):
        snippet = h.chunk.text.strip()
        if len(snippet) > 400:
            snippet = snippet[:397].rsplit(" ", 1)[0] + "..."
        lines.append(f"{snippet} [{i}]")
    return "\n\n".join(lines)


def answer_llm(
    question: str,
    hits: list[Hit],
    model: str = "gpt-4o-mini",
    base_url: str | None = None,
    api_key: str | None = None,
    timeout: float = 60.0,
) -> str:
    """Call an OpenAI-compatible /chat/completions endpoint."""
    base = (base_url or os.environ.get("OPENAI_BASE_URL") or "https://api.openai.com/v1").rstrip("/")
    key = api_key or os.environ.get("OPENAI_API_KEY")
    if not key:
        raise RuntimeError("no API key: set OPENAI_API_KEY or use --mode extractive")
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": build_prompt(question, hits)},
        ],
        "temperature": 0,
    }
    req = urllib.request.Request(
        f"{base}/chat/completions",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {key}"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode())
    return data["choices"][0]["message"]["content"].strip()


def sources_block(hits: list[Hit]) -> list[dict]:
    return [
        {
            "n": i,
            "title": h.chunk.title,
            "source": h.chunk.source,
            "chunk_index": h.chunk.chunk_index,
            "score": round(h.score, 4),
        }
        for i, h in enumerate(hits, 1)
    ]
