from grounded_docs.chunking import chunk_text


def test_empty_text_gives_no_chunks():
    assert chunk_text("") == []
    assert chunk_text("   \n\n  ") == []


def test_short_text_is_one_chunk():
    chunks = chunk_text("hello world from grounded docs")
    assert len(chunks) == 1
    assert chunks[0].text == "hello world from grounded docs"
    assert chunks[0].index == 0


def test_long_text_splits_within_max_words():
    text = "\n\n".join("word " * 100 for _ in range(5))
    chunks = chunk_text(text, max_words=120, overlap_words=20)
    assert len(chunks) > 1
    for c in chunks:
        assert len(c.text.split()) <= 120 + 20  # overlap tail can carry over


def test_overlap_shares_words_between_chunks():
    text = " ".join(f"w{i}" for i in range(300))
    chunks = chunk_text(text, max_words=100, overlap_words=10)
    assert len(chunks) >= 3
    first_tail = chunks[0].text.split()[-10:]
    second_head = chunks[1].text.split()[:10]
    assert first_tail == second_head


def test_no_content_is_lost():
    words = [f"tok{i}" for i in range(500)]
    text = " ".join(words)
    chunks = chunk_text(text, max_words=150, overlap_words=30)
    covered = set()
    for c in chunks:
        covered.update(c.text.split())
    assert covered == set(words)


def test_invalid_params_raise():
    import pytest
    with pytest.raises(ValueError):
        chunk_text("hello", max_words=0)
    with pytest.raises(ValueError):
        chunk_text("hello", max_words=10, overlap_words=10)
