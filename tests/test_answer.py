from grounded_docs.answer import (answer_extractive, build_prompt,
                                  citations_used, validate_citations)
from grounded_docs.retrieve import Hit
from grounded_docs.store import StoredChunk


def _hit(i, title, text, score=0.9):
    chunk = StoredChunk(chunk_id=i, document_id=i, source=f"{title}.txt",
                        title=title, chunk_index=0, text=text, vector=[])
    return Hit(chunk=chunk, score=score)


def test_prompt_numbers_passages():
    prompt = build_prompt("q?", [_hit(1, "a", "alpha text"), _hit(2, "b", "beta text")])
    assert "[1] (from a) alpha text" in prompt
    assert "[2] (from b) beta text" in prompt
    assert "Question: q?" in prompt


def test_extractive_cites_every_passage():
    hits = [_hit(1, "a", "alpha text"), _hit(2, "b", "beta text")]
    answer = answer_extractive("q?", hits)
    assert citations_used(answer) == {1, 2}
    assert validate_citations(answer, len(hits)) == []


def test_extractive_no_hits_declines():
    assert "don't have enough information" in answer_extractive("q?", [])


def test_validate_catches_out_of_range_citation():
    problems = validate_citations("claim [1] another [9]", n_passages=2)
    assert problems == ["citation [9] has no matching passage"]
