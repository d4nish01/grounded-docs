# Architecture and trade-offs

## Retrieval: why TF-IDF first

The default embedder is a hand-rolled TF-IDF vectorizer. Deliberate choice:

1. **Zero dependencies** - the core runs anywhere Python runs, including
   restricted environments where downloading model weights is impossible.
2. **Deterministic** - same corpus, same vectors, every time. Tests are exact.
3. **Strong baseline** - for keyword-heavy document Q&A ("what port does X
   use", "where does Y store chunks") lexical overlap carries most of the
   signal dense models capture.

The `Embedder` protocol (`fit` / `embed` / `dims`) is the seam: a
sentence-transformers backend plugs in without changing `retrieve.py`,
the store, or the API.

## Grounding over generation

The LLM prompt numbers each passage and demands `[n]` citations plus an
explicit refusal when evidence is missing. `validate_citations` then checks
every citation against the passages actually sent, so a citation to a
passage the retriever never produced is caught and reported as a warning.

Extractive mode exists because the most grounded answer is the document's
own words: it stitches the top passages with their citations, no model
involved, nothing to hallucinate.

## Storage: SQLite

One file, zero services, ACID, and the whole corpus is inspectable with any
SQLite browser. Vectors are stored as JSON per chunk; the corpus is re-fit
after ingest so the vocabulary and IDF stay consistent. At portfolio scale
(tens of thousands of chunks) a full scan with Python cosine is fast enough;
the swap-out point for a vector index is behind `retrieve()`.

## Known limits

- Re-fitting the whole index on every ingest is O(corpus). Fine at this
  scale; the roadmap item is incremental indexing with document versioning.
- TF-IDF misses paraphrases ("automobile" vs "car"). That is exactly the
  case the dense-embedding backend is for.
