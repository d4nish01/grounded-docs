from grounded_docs.chunking import chunk_text
from grounded_docs.embeddings import TfidfEmbedder
from grounded_docs.retrieve import retrieve
from grounded_docs.store import DocumentStore


def _store(tmp_path):
    store = DocumentStore(tmp_path / "t.db")
    docs = {
        "python": "Python is a high level programming language. It uses indentation.",
        "cooking": "A good risotto needs arborio rice, stock and constant stirring.",
    }
    all_chunks = []
    for title, text in docs.items():
        for c in chunk_text(text):
            all_chunks.append((title, c))
    emb = TfidfEmbedder()
    emb.fit(c.text for _, c in all_chunks)
    for title, c in all_chunks:
        store.add_document(f"{title}.txt", title, [(c.index, c.text, emb.embed(c.text))])
    return store, emb


def test_retrieve_ranks_relevant_chunk_first(tmp_path):
    store, emb = _store(tmp_path)
    hits = retrieve("what programming language uses indentation?", store, emb, k=2)
    assert hits
    assert hits[0].chunk.title == "python"
    assert hits[0].score > 0
    store.close()


def test_unrelated_query_returns_nothing(tmp_path):
    store, emb = _store(tmp_path)
    hits = retrieve("zzz qqq nonexistentterm", store, emb, k=2)
    assert hits == []
    store.close()


def test_generic_question_words_do_not_create_matches(tmp_path):
    store, emb = _store(tmp_path)
    # "what is" shares only stopwords with the python chunk ("is"); no topical overlap
    hits = retrieve("What is photosynthesis?", store, emb, k=2)
    assert hits == []
    store.close()


def test_min_score_filters_weak_matches(tmp_path):
    store, emb = _store(tmp_path)
    assert retrieve("programming", store, emb, k=2, min_score=0.99) == []
    assert retrieve("programming", store, emb, k=2)
    store.close()
