<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10%20|%203.11%20|%203.12-3776AB?style=for-the-badge&logo=python&logoColor=white" />
  <img src="https://img.shields.io/badge/FastAPI-optional-009688?style=for-the-badge&logo=fastapi&logoColor=white" />
  <img src="https://img.shields.io/badge/SQLite-storage-003B57?style=for-the-badge&logo=sqlite&logoColor=white" />
  <img src="https://img.shields.io/badge/Core%20dependencies-0-success?style=for-the-badge" />
  <img src="https://img.shields.io/badge/tests-pytest-0A9EDC?style=for-the-badge&logo=pytest&logoColor=white" />
  <img src="https://img.shields.io/badge/License-MIT-blue?style=for-the-badge" />
</p>

<h1 align="center">GroundedDocs</h1>

<p align="center">
  Ask questions over your own documents and get answers where every claim carries a numbered citation you can check — built to be small, deterministic and honest about what it knows.
</p>

<p align="center">
  <a href="#overview">Overview</a> •
  <a href="#features">Features</a> •
  <a href="#architecture">Architecture</a> •
  <a href="#how-a-question-is-answered">Pipeline</a> •
  <a href="#project-structure">Structure</a> •
  <a href="#setup-and-usage">Setup</a> •
  <a href="#api-reference">API</a> •
  <a href="#testing-and-ci">Testing</a> •
  <a href="#design-decisions">Design</a> •
  <a href="#limitations-and-roadmap">Roadmap</a>
</p>

---

## Overview

LLMs answer confidently even when they have no evidence. GroundedDocs is a retrieval-augmented generation (RAG) pipeline built around one rule: **an answer is only useful if you can trace it back to the text it came from.**

You point it at a folder of `.txt`, `.md` or `.pdf` files. It splits them into overlapping passages, indexes them with TF-IDF, stores everything in a single SQLite file, and answers questions by retrieving the closest passages and citing them as `[1]`, `[2]`, … alongside a Sources block (title, file, chunk, score).

It has two answer modes:

| Mode | Needs a model? | What it does |
|------|----------------|--------------|
| `extractive` (default) | No | Returns the top passages in the documents' own words, each tagged with its `[n]` citation. Nothing is generated, so nothing can be invented. |
| `llm` | Any OpenAI-compatible chat endpoint | Sends the numbered passages plus a strict prompt (cite every claim, refuse if the context lacks the answer, no outside knowledge) at `temperature=0`. |

In both modes, `validate_citations` checks every `[n]` in the answer against the passages that were actually retrieved and reports any citation that points at a passage that does not exist.

> This is a personal portfolio project. It is built to demonstrate RAG fundamentals, grounding and testing, not to be a production search product.

---

## Features

- **Paragraph-aware chunking** — 220-word chunks with 40-word overlap by default; paragraphs are kept whole where possible, oversized paragraphs are hard-split by word count (`chunking.py`).
- **Zero-dependency retrieval** — a hand-written TF-IDF embedder (stopword-filtered tokens, sorted vocabulary, smoothed IDF, `1 + log(tf)` weighting, L2-normalised vectors) and cosine similarity (`embeddings.py`).
- **Swappable embedder** — the `Embedder` protocol (`fit` / `embed` / `dims`) is the single seam for a dense-embedding backend later.
- **SQLite store** — `documents` and `chunks` tables with foreign-key cascade; vectors stored as JSON (`store.py`). Re-ingesting a source replaces its earlier rows, so the same file is never stored twice.
- **Cited answers** — numbered passages, `[n]` citations, and a structured Sources block (`answer.py`).
- **Citation validation** — range-checks each citation against the retrieved passage count.
- **Provider-agnostic LLM mode** — plain `urllib` call to an OpenAI-compatible `/chat/completions` endpoint; no vendor SDK.
- **Two interfaces** — a `gdocs` CLI and an optional FastAPI service.
- **Tested and CI'd** — 24 pytest tests, GitHub Actions matrix on Python 3.10, 3.11 and 3.12.

---

## Architecture

```
┌─────────────────────────────────────────────────────────────────────┐
│                  INTERFACES  (thin wrappers)                        │
│  gdocs CLI (cli.py)               FastAPI app (api.py)              │
│  ingest | ask | list | serve      /documents  /ingest  /ask         │
└─────────────────────────────────────────────────────────────────────┘
                                   |
                                   v
┌─────────────────────────────────────────────────────────────────────┐
│                       INGEST PIPELINE                               │
│                                                                     │
│  .txt/.md/.pdf -> ingest.py -> chunking.py -> store.py              │
│                   load text     220 words,     SQLite:              │
│                   (pypdf for    40 overlap,    documents +          │
│                   PDF)          by paragraph   chunks               │
│                                                    |                │
│                                                    v                │
│  embeddings.py: fit TF-IDF on the whole corpus, re-embed every      │
│  chunk, save vectors as JSON in the chunks table                    │
└─────────────────────────────────────────────────────────────────────┘
                                   |
                                   v
┌─────────────────────────────────────────────────────────────────────┐
│                        ASK PIPELINE                                 │
│                                                                     │
│  question -> embeddings.py -> retrieve.py -> answer.py              │
│              embed query       cosine vs all   mode?                │
│              (stopwords        chunks, top-k,  |- extractive:       │
│              ignored)          score > 0.05    |    passages + [n]  │
│                                                '- llm: OpenAI-      │
│                                                     compatible API, │
│                                                     temperature 0   │
│                                  |                                  │
│                                  v                                  │
│  validate_citations: each [n] must be within 1..passages sent       │
│                                  |                                  │
│                                  v                                  │
│  Answer + Sources (n, title, file, chunk, score) + warnings         │
└─────────────────────────────────────────────────────────────────────┘
```

Every box is one small module with one job. The CLI (`cli.py`) and the FastAPI app (`api.py`) are thin wrappers over the same functions.

---

## How a question is answered

1. **Fit.** The embedder is fitted on all stored chunks to build the vocabulary and IDF weights.
2. **Embed the query** into the same vector space.
3. **Retrieve.** Cosine similarity against every stored chunk, sort descending, keep the top `k` (default 5), drop anything at or below `min_score` (default 0.05). Common stopwords ("is", "the", "what"...) are ignored when tokenising, so a generic question word cannot create a match.
4. **Answer.**
   - *extractive:* each retrieved chunk is trimmed to about 400 characters and tagged `[i]`. If nothing was retrieved, it returns the fixed refusal line.
   - *llm:* the passages are numbered `[1]…[k]` in the prompt, and the system prompt tells the model to cite after each claim and to say exactly "I don't have enough information in the documents to answer that." when the passages do not contain the answer.
5. **Validate.** Every `[n]` found in the answer is checked to be between 1 and the number of passages sent. Violations come back as warnings (CLI: stderr; API: the `warnings` field).
6. **Return** the answer and a Sources list: `n`, `title`, `source` path, `chunk_index`, `score`.

---

## Tech table

| Concern | Choice | Why |
|---------|--------|-----|
| Language | Python 3.10+ | Type hints, `dataclass`, `from __future__ import annotations` |
| Core dependencies | **none** | Runs anywhere Python runs |
| Embeddings | Custom TF-IDF | Deterministic, no model download, exact tests |
| Storage | SQLite (stdlib `sqlite3`) | One file, ACID, inspectable |
| LLM access | `urllib` to `/chat/completions` | Works with any OpenAI-compatible server, no SDK lock-in |
| PDF input | `pypdf` (optional extra) | Only loaded when a PDF is ingested |
| HTTP API | FastAPI + uvicorn (optional extra) | Only needed for `gdocs serve` |
| Tests | pytest (+ httpx for the API client) | |
| CI | GitHub Actions | Python 3.10 / 3.11 / 3.12 matrix |

---

## Project structure

```
grounded-docs/
├── src/grounded_docs/
│   ├── chunking.py      # paragraph-aware overlapping chunker
│   ├── embeddings.py    # Embedder protocol, TfidfEmbedder, cosine
│   ├── store.py         # SQLite documents + chunks store
│   ├── ingest.py        # load .txt/.md/.pdf, walk directories
│   ├── retrieve.py      # cosine ranking, top-k, min_score filter
│   ├── answer.py        # prompt, extractive + LLM answers, citation validation
│   ├── cli.py           # gdocs ingest | ask | list | serve
│   └── api.py           # FastAPI app factory (create_app)
├── tests/               # chunking, embeddings, store, retrieve, answer, api
├── examples/sample_docs/  # two small docs to try it on
├── docs/architecture.md   # design notes and trade-offs
├── .github/workflows/ci.yml
└── pyproject.toml
```

---

## Setup and usage

### Install

```bash
git clone https://github.com/d4nish01/grounded-docs.git
cd grounded-docs
pip install -e .                 # core, no dependencies
pip install -e ".[pdf]"          # + PDF ingestion
pip install -e ".[serve]"        # + FastAPI server
pip install -e ".[dev]"          # everything needed to run the tests
```

### Try it

```bash
gdocs ingest examples/sample_docs
gdocs list
gdocs ask "How does Raft elect a leader?"
```

Example output shape (extractive mode):

```
<top passage text> [1]

<next passage text> [2]

--- Sources ---
[1] raft-notes (chunk 0, score 0.3938)  examples/sample_docs/raft-notes.md
[2] sqlite-notes (chunk 0, score 0.0769)  examples/sample_docs/sqlite-notes.md
```

### Use an LLM for answers

Any OpenAI-compatible endpoint works. Set the key (and optionally the base URL), then pass `--mode llm`:

```bash
export OPENAI_API_KEY=...
export OPENAI_BASE_URL=https://api.openai.com/v1   # default; change it for another compatible endpoint
gdocs ask "How does Raft elect a leader?" --mode llm --model gpt-4o-mini
```

### Run the HTTP API

```bash
pip install -e ".[serve]"
gdocs serve --host 127.0.0.1 --port 8000
# interactive docs at http://127.0.0.1:8000/docs
```

---

## API reference

### CLI

Global option: `--db PATH` (SQLite file, default `grounded_docs.db`).

| Command | Options | Behaviour |
|---------|---------|-----------|
| `gdocs ingest PATH` | `--max-words` (220), `--overlap` (40) | Ingest a file or every supported file under a directory, then rebuild all vectors |
| `gdocs ask "QUESTION"` | `-k` (5), `--mode extractive\|llm` (extractive), `--model` (gpt-4o-mini) | Retrieve, answer, print the Sources block; citation problems go to stderr |
| `gdocs list` | | List documents with id, title, chunk count, source |
| `gdocs serve` | `--host` (127.0.0.1), `--port` (8000) | Start the FastAPI app |

### FastAPI endpoints

| Method | Path | Input | Response |
|--------|------|-------|----------|
| `GET` | `/documents` | none | List of documents (`id`, `source`, `title`, `ingested_at`, `chunks`) |
| `POST` | `/ingest` | query param `path` (a file or directory on the server) | `{"ingested": <document count>}`; `404` if no supported documents |
| `POST` | `/ask` | JSON `{"question": str, "k": 5, "mode": "extractive"}` | `{"answer": str, "sources": [...], "warnings": [...]}`; `400` if nothing is ingested |

```bash
curl -s -X POST "http://127.0.0.1:8000/ingest?path=examples/sample_docs"
curl -s -X POST http://127.0.0.1:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "How does Raft elect a leader?", "k": 3}'
```

---

## Testing and CI

```bash
pip install -e ".[dev]"
pytest -q
```

24 tests cover:

- **Chunking** — empty input, size limits, overlap, no content lost, invalid arguments
- **Embeddings** — tokenisation, unit-length vectors, similar texts score higher, unfitted-embedder error
- **Store** — insert/read round trip, list and delete, re-ingesting a source replaces it instead of duplicating it
- **Retrieval** — relevant chunk ranks first, a query sharing no terms returns nothing, stopword-only overlap ("What is photosynthesis?") returns nothing, `min_score` filters weak matches
- **Answers** — **out-of-range citation is flagged**, prompt numbers passages, extractive output cites every passage, no hits gives the refusal line
- **API** — ingest, ask and documents through FastAPI's test client

GitHub Actions (`.github/workflows/ci.yml`) installs `.[dev]` and runs `pytest -q` on Python 3.10, 3.11 and 3.12 for every push to `main` and every pull request.

---

## Design decisions

| Decision | Reasoning | Trade-off |
|----------|-----------|-----------|
| **Grounding over generation** — citations, refusal text and validation are core features | The point is trust, not fluency | Answers are plainer than a free-form LLM response |
| **TF-IDF before dense embeddings** | Zero dependencies, deterministic, strong for keyword-heavy questions, exact tests | Misses paraphrases and synonyms; stopword list is a small hand-written English list |
| **`Embedder` protocol** | Dense backend plugs in without touching retrieval, store or API | One more abstraction for a single implementation |
| **Extractive mode as default** | The most grounded answer is the document's own words; works offline | Reads like stitched excerpts, not a synthesised answer |
| **Provider-agnostic LLM call over plain `urllib`** | No SDK lock-in; any OpenAI-compatible endpoint | No retries, streaming or fallback providers |
| **`temperature=0`** | Reproducible answers for the same context | Less varied phrasing |
| **SQLite with JSON vectors** | One inspectable file, no services | Full scan per query; not for very large corpora |
| **Validate citations against retrieved passages** | A model can print `[9]` when only 2 passages exist | See limitations: it checks the range, not whether the claim is true |

More detail in [`docs/architecture.md`](docs/architecture.md).

---

## Limitations and roadmap

Current limitations, stated plainly:

- **The refusal is a heuristic, not a guarantee.** Extractive mode refuses (with the fixed line) when no chunk clears the retrieval filter: stopwords are ignored and a chunk needs a cosine score above `min_score` (0.05). A question that shares a real topical word with a document will still return that passage, even if it does not truly answer the question. In `llm` mode the refusal depends on the model following the prompt.
- **Citation validation checks range only.** It catches a citation to a passage that does not exist. It does not verify that the cited passage actually supports the claim.
- **Lexical retrieval only.** TF-IDF misses paraphrases ("car" vs "automobile").
- **Whole-index refit.** The vocabulary and every vector are rebuilt after ingest (CLI `ask` also refits), so cost grows with corpus size.
- **No evaluation set yet.** Behaviour is verified by unit tests, not by a labelled question set.
- **LLM mode is minimal.** One endpoint, no retries, caching, fallback provider or spend limit.
- **`POST /ingest` reads a path on the server's filesystem** and has no authentication; run it locally only.

Roadmap (next steps, not built):

1. **Evaluation set** — 30 to 50 questions with expected source and answer, measuring retrieval hit rate, citation precision and refusal correctness.
2. **Dense-embedding backend** behind the existing `Embedder` protocol.
3. **Incremental indexing** with document versioning and de-duplication.
4. **Dockerfile** for one-command deployment.
5. **LLM hardening** — retries, response caching, fallback provider, spend limits.

---

## License

MIT — see [LICENSE](LICENSE).
