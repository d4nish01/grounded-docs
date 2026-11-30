"""FastAPI wrapper around the library."""
from __future__ import annotations

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from .answer import answer_extractive, answer_llm, sources_block, validate_citations
from .embeddings import TfidfEmbedder
from .ingest import iter_documents
from .chunking import chunk_text
from .retrieve import retrieve
from .store import DocumentStore


class AskRequest(BaseModel):
    question: str
    k: int = 5
    mode: str = "extractive"


class AskResponse(BaseModel):
    answer: str
    sources: list[dict]
    warnings: list[str]


def create_app(db_path: str = "grounded_docs.db") -> FastAPI:
    app = FastAPI(title="GroundedDocs", version="0.1.0")

    def _index() -> tuple[DocumentStore, TfidfEmbedder]:
        store = DocumentStore(db_path)
        emb = TfidfEmbedder()
        chunks = store.all_chunks()
        if chunks:
            emb.fit(c.text for c in chunks)
        return store, emb

    @app.get("/documents")
    def documents() -> list[dict]:
        store = DocumentStore(db_path)
        try:
            return store.list_documents()
        finally:
            store.close()

    @app.post("/ingest")
    def ingest(path: str) -> dict:
        store, _ = _index()
        try:
            docs = iter_documents(path)
            if not docs:
                raise HTTPException(status_code=404, detail=f"no supported documents at {path}")
            count = 0
            for source, title, text in docs:
                chunks = chunk_text(text)
                store.add_document(source, title, [(c.index, c.text, []) for c in chunks])
                count += 1
            # rebuild vectors with the fresh vocabulary
            emb = TfidfEmbedder()
            allc = store.all_chunks()
            emb.fit(c.text for c in allc)
            import json as _json
            for c in allc:
                store.conn.execute("UPDATE chunks SET vector = ? WHERE id = ?",
                                   (_json.dumps(emb.embed(c.text)), c.chunk_id))
            store.conn.commit()
            return {"ingested": count}
        finally:
            store.close()

    @app.post("/ask", response_model=AskResponse)
    def ask(req: AskRequest) -> AskResponse:
        store, emb = _index()
        try:
            if not store.all_chunks():
                raise HTTPException(status_code=400, detail="no documents ingested yet")
            hits = retrieve(req.question, store, emb, k=req.k)
            if req.mode == "llm":
                answer = answer_llm(req.question, hits)
            else:
                answer = answer_extractive(req.question, hits)
            return AskResponse(
                answer=answer,
                sources=sources_block(hits),
                warnings=validate_citations(answer, len(hits)),
            )
        finally:
            store.close()

    return app
