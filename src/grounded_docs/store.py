"""SQLite-backed document and chunk store."""
from __future__ import annotations

import json
import sqlite3
import time
from dataclasses import dataclass
from pathlib import Path

_SCHEMA = """
CREATE TABLE IF NOT EXISTS documents (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    source TEXT NOT NULL,
    title TEXT NOT NULL,
    ingested_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS chunks (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    document_id INTEGER NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    chunk_index INTEGER NOT NULL,
    text TEXT NOT NULL,
    vector TEXT NOT NULL  -- JSON list of floats
);
CREATE INDEX IF NOT EXISTS idx_chunks_document ON chunks(document_id);
"""


@dataclass(frozen=True)
class StoredChunk:
    chunk_id: int
    document_id: int
    source: str
    title: str
    chunk_index: int
    text: str
    vector: list[float]


class DocumentStore:
    def __init__(self, path: str | Path = "grounded_docs.db") -> None:
        self.path = str(path)
        self.conn = sqlite3.connect(self.path)
        self.conn.execute("PRAGMA foreign_keys = ON")
        self.conn.executescript(_SCHEMA)

    def close(self) -> None:
        self.conn.close()

    def add_document(self, source: str, title: str, chunks: list[tuple[int, str, list[float]]]) -> int:
        """Insert one document and its (chunk_index, text, vector) rows.

        Re-ingesting a source replaces its earlier rows, so a file that is
        ingested twice is stored once and its chunks are never duplicated.
        """
        self.conn.execute("DELETE FROM documents WHERE source = ?", (source,))
        cur = self.conn.execute(
            "INSERT INTO documents (source, title, ingested_at) VALUES (?, ?, ?)",
            (source, title, time.time()),
        )
        doc_id = cur.lastrowid
        assert doc_id is not None
        self.conn.executemany(
            "INSERT INTO chunks (document_id, chunk_index, text, vector) VALUES (?, ?, ?, ?)",
            [(doc_id, idx, text, json.dumps(vec)) for idx, text, vec in chunks],
        )
        self.conn.commit()
        return doc_id

    def all_chunks(self) -> list[StoredChunk]:
        rows = self.conn.execute(
            """
            SELECT c.id, c.document_id, d.source, d.title, c.chunk_index, c.text, c.vector
            FROM chunks c JOIN documents d ON d.id = c.document_id
            ORDER BY c.id
            """
        ).fetchall()
        return [
            StoredChunk(
                chunk_id=r[0], document_id=r[1], source=r[2], title=r[3],
                chunk_index=r[4], text=r[5], vector=json.loads(r[6]),
            )
            for r in rows
        ]

    def list_documents(self) -> list[dict]:
        rows = self.conn.execute(
            """
            SELECT d.id, d.source, d.title, d.ingested_at, COUNT(c.id)
            FROM documents d LEFT JOIN chunks c ON c.document_id = d.id
            GROUP BY d.id ORDER BY d.id
            """
        ).fetchall()
        return [
            {"id": r[0], "source": r[1], "title": r[2], "ingested_at": r[3], "chunks": r[4]}
            for r in rows
        ]

    def delete_document(self, doc_id: int) -> bool:
        cur = self.conn.execute("DELETE FROM documents WHERE id = ?", (doc_id,))
        self.conn.commit()
        return cur.rowcount > 0
