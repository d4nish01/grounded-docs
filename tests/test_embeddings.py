import math

from grounded_docs.embeddings import TfidfEmbedder, cosine, tokenize


def test_tokenize_lowercases_and_splits():
    assert tokenize("Hello, World! 42") == ["hello", "world", "42"]


def test_fit_then_embed_gives_unit_vector():
    emb = TfidfEmbedder()
    emb.fit(["the cat sat", "the dog ran", "cats and dogs"])
    vec = emb.embed("the cat")
    norm = math.sqrt(sum(v * v for v in vec))
    assert abs(norm - 1.0) < 1e-9
    assert len(vec) == emb.dims


def test_similar_texts_score_higher():
    emb = TfidfEmbedder()
    emb.fit(["python is a programming language", "french is a spoken language",
             "pythons are large snakes"])
    q = emb.embed("python programming")
    a = emb.embed("python is a programming language")
    b = emb.embed("french is a spoken language")
    assert cosine(q, a) > cosine(q, b)


def test_unfitted_embedder_raises():
    import pytest
    emb = TfidfEmbedder()
    with pytest.raises(RuntimeError):
        emb.embed("anything")
