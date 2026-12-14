from grounded_docs.store import DocumentStore


def test_add_and_read_back(tmp_path):
    store = DocumentStore(tmp_path / "t.db")
    doc_id = store.add_document("f.txt", "f", [(0, "hello world", [1.0, 0.0]),
                                               (1, "second chunk", [0.0, 1.0])])
    chunks = store.all_chunks()
    assert len(chunks) == 2
    assert chunks[0].document_id == doc_id
    assert chunks[1].text == "second chunk"
    assert chunks[1].vector == [0.0, 1.0]
    store.close()


def test_list_and_delete(tmp_path):
    store = DocumentStore(tmp_path / "t.db")
    doc_id = store.add_document("a.md", "a", [(0, "text", [0.5])])
    docs = store.list_documents()
    assert docs[0]["title"] == "a"
    assert docs[0]["chunks"] == 1
    assert store.delete_document(doc_id) is True
    assert store.all_chunks() == []
    assert store.delete_document(999) is False
    store.close()


def test_reingesting_a_source_replaces_it(tmp_path):
    store = DocumentStore(tmp_path / "t.db")
    store.add_document("notes.md", "notes", [(0, "first version", [1.0])])
    store.add_document("notes.md", "notes", [(0, "second version", [0.0, 1.0]),
                                             (1, "second chunk", [1.0, 0.0])])
    docs = store.list_documents()
    assert len(docs) == 1
    assert docs[0]["chunks"] == 2
    assert [c.text for c in store.all_chunks()] == ["second version", "second chunk"]
    store.close()
