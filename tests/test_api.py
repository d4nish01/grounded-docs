import pytest

fastapi = pytest.importorskip("fastapi")
from fastapi.testclient import TestClient

from grounded_docs.api import create_app


@pytest.fixture()
def client(tmp_path):
    app = create_app(db_path=str(tmp_path / "api.db"))
    return TestClient(app), tmp_path


def test_ingest_and_ask(client):
    c, tmp_path = client
    doc = tmp_path / "doc.txt"
    doc.write_text("GroundedDocs stores chunks in SQLite. Retrieval uses TF-IDF vectors.")
    r = c.post("/ingest", params={"path": str(doc)})
    assert r.status_code == 200
    assert r.json()["ingested"] == 1

    r = c.post("/ask", json={"question": "where are chunks stored?"})
    assert r.status_code == 200
    body = r.json()
    assert "SQLite" in body["answer"]
    assert body["sources"][0]["title"] == "doc"


def test_ask_before_ingest_is_400(client):
    c, _ = client
    r = c.post("/ask", json={"question": "anything"})
    assert r.status_code == 400


def test_documents_endpoint(client):
    c, tmp_path = client
    doc = tmp_path / "d.txt"
    doc.write_text("some content here")
    c.post("/ingest", params={"path": str(doc)})
    docs = c.get("/documents").json()
    assert docs[0]["title"] == "d"
