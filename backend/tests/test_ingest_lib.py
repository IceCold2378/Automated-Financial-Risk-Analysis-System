"""Tests for the Airflow-free ingestion logic (real ChromaDB, fake embeddings and DB)."""
import sys
from pathlib import Path

import pytest
from langchain_community.vectorstores import Chroma
from langchain_core.embeddings import DeterministicFakeEmbedding

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "orchestration"))

import ingest_lib  # noqa: E402


class FakeConn:
    """Records the parameters of every statement; returns `rows` for selects."""

    def __init__(self, rows=()):
        self.rows, self.params = list(rows), []

    def cursor(self):
        return self

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def execute(self, sql, params=None):
        if params:
            self.params.append(params)

    def fetchall(self):
        return self.rows

    def commit(self):
        pass


@pytest.fixture
def ingest(tmp_path, monkeypatch):
    # Treat the "PDF" bytes as plain text: PDF parsing is the app's own, tested elsewhere.
    monkeypatch.setattr("app.services.document_service.extract_text", lambda name, data: data.decode())
    embeddings = DeterministicFakeEmbedding(size=16)
    options = {"embeddings": embeddings, "persist_dir": str(tmp_path / "chroma"),
               "collection": "test_ingest", "chunk_size": 50, "chunk_overlap": 0}
    store = Chroma(collection_name="test_ingest", embedding_function=embeddings,
                   persist_directory=options["persist_dir"])
    store.add_texts(["base guideline"], metadatas=[{"source": "HUD Handbook 4000.1"}], ids=["base"])
    pdf = tmp_path / "policy.pdf"

    def run(text, conn=None):
        pdf.write_text(text)
        return ingest_lib.ingest_pdf(str(pdf), conn or FakeConn(), **options)

    return run, store


def test_reingest_does_not_duplicate(ingest):
    run, store = ingest
    first = run("word " * 60)
    total = len(store.get()["ids"])
    run("word " * 60)
    assert first["chunks"] > 1
    assert len(store.get()["ids"]) == total == first["chunks"] + 1


def test_updated_file_replaces_old_chunks(ingest):
    run, store = ingest
    run("old " * 60)
    result = run("new text")
    documents = store.get()["documents"]
    assert result["chunks"] == 1
    assert sorted(documents) == ["base guideline", "new text"]


def test_failure_is_logged_raised_and_keeps_old_chunks(ingest, monkeypatch):
    run, store = ingest
    run("good text")

    def broken(name, data):
        raise ValueError("unreadable")

    monkeypatch.setattr("app.services.document_service.extract_text", broken)
    conn = FakeConn()
    with pytest.raises(RuntimeError, match="unreadable"):
        run("changed", conn)
    assert conn.params[0][3] == "failed"
    assert "good text" in store.get()["documents"]


def test_find_new_pdfs_skips_logged_content(tmp_path):
    (tmp_path / "done.pdf").write_text("a")
    (tmp_path / "new.pdf").write_text("b")
    (tmp_path / "notes.txt").write_text("c")
    conn = FakeConn(rows=[(ingest_lib.sha256_of(tmp_path / "done.pdf"),)])
    assert ingest_lib.find_new_pdfs(str(tmp_path), conn) == [str(tmp_path / "new.pdf")]
