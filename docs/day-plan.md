# Day-wise build plan

## Day 1 - skeleton and chunking
- Project scaffolding: src layout, pyproject, pytest, CI.
- `chunking.py`: paragraph-aware chunker with overlap.
- Tests: empty input, single chunk, max-words bound, overlap correctness,
  no content lost across a 500-token document.

## Day 2 - embeddings and storage
- `embeddings.py`: TF-IDF with L2 normalisation behind the `Embedder` protocol.
- `store.py`: SQLite schema (documents, chunks), add/list/delete.
- Tests: unit-norm vectors, similarity ordering, store round-trip.

## Day 3 - retrieval
- `retrieve.py`: cosine ranking over stored vectors, zero-score filtering.
- Test: relevant chunk ranks first; garbage query returns nothing.

## Day 4 - answering and grounding
- `answer.py`: numbered-passage prompt, extractive fallback, citation
  validation, OpenAI-compatible client with stdlib urllib.
- Tests: prompt shape, citation extraction, out-of-range citation detection,
  refusal when no hits.

## Day 5 - CLI and ingest
- `ingest.py` (.txt/.md/.pdf), `cli.py` with ingest/ask/list/serve.
- Index rebuild after ingest so vectors match the final vocabulary.

## Day 6 - HTTP API
- `api.py`: FastAPI app factory with /documents, /ingest, /ask.
- TestClient tests for the full ingest -> ask round trip and the
  ask-before-ingest error.

## Day 7 - polish
- README with quickstart output, architecture doc, sample docs, license,
  CI matrix across Python 3.10-3.12.
