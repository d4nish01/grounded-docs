# GroundedDocs

Ask questions over your own documents and get answers **with citations** - every claim points back to the exact passage it came from. No hallucinated sources: when the documents don't contain the answer, GroundedDocs says so.

Built with a pure-Python core (zero required dependencies), SQLite storage, a CLI, and an optional FastAPI server. Answers come from a built-in extractive mode that works fully offline, or from any OpenAI-compatible LLM endpoint with citation validation on top.

## Why it exists

RAG demos usually stop at "embed docs, call GPT". This project is built around the part that matters in production: **grounding**. Every answer is checked against the retrieved passages, out-of-range citations are flagged, and the system refuses to answer when there is no evidence.

## Quickstart

```bash
pip install -e ".[dev]"        # or: pip install -e .  for the minimal core
gdocs ingest examples/sample_docs/
gdocs ask "How does Raft elect a leader?"
```

Output:

```
A candidate must collect votes from a majority of servers to become leader. [1]

Raft is a consensus algorithm designed to be understandable. It elects a leader through randomized election timeouts. [2]

--- Sources ---
[1] raft-notes (chunk 1, score 0.4123)  examples/sample_docs/raft-notes.md
[2] raft-notes (chunk 0, score 0.3871)  examples/sample_docs/raft-notes.md
```

LLM mode (needs `OPENAI_API_KEY`, works with any OpenAI-compatible endpoint):

```bash
export OPENAI_API_KEY=sk-...
gdocs ask "How does Raft elect a leader?" --mode llm
```

HTTP API:

```bash
gdocs serve --port 8000
curl -X POST localhost:8000/ingest -d 'path=examples/sample_docs'
curl -X POST localhost:8000/ask -H 'Content-Type: application/json' \
     -d '{"question": "What is SQLite?"}'
```

## How it works

```
ingest:  files (.txt/.md/.pdf) -> chunk_text -> DocumentStore (SQLite)
index:   corpus -> TfidfEmbedder.fit -> vectors stored per chunk
ask:     question -> embed -> cosine over all chunk vectors -> top-k hits
         -> extractive answer OR LLM prompt with numbered passages
         -> validate_citations checks every [n] against the passages
```

- **Chunking** (`chunking.py`): paragraph-aware splitting with word overlap so facts spanning a boundary survive.
- **Embeddings** (`embeddings.py`): TF-IDF with L2-normalised vectors behind an `Embedder` protocol - swap in sentence-transformers without touching retrieval.
- **Storage** (`store.py`): SQLite, one file, documents + chunks with JSON vectors.
- **Answering** (`answer.py`): the LLM is instructed to cite `[n]` and decline when evidence is missing; `validate_citations` catches citations to passages that don't exist.

Design notes and trade-offs: [docs/architecture.md](docs/architecture.md).
How it was built, day by day: [docs/day-plan.md](docs/day-plan.md).

## Development

```bash
pip install -e ".[dev]"
pytest -q
```

CI runs the test suite on Python 3.10-3.12 via GitHub Actions.

## Roadmap

- [ ] sentence-transformers embedding backend (same `Embedder` protocol)
- [ ] hybrid BM25 + dense retrieval with reciprocal rank fusion
- [ ] streaming answers in the API
- [ ] incremental re-indexing (only re-fit changed documents)
