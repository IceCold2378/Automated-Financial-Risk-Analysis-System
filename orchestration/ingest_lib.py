"""Pure ingestion logic used by the Airflow DAG (kept Airflow-free so it is unit-testable).

Flow per file: sha256 -> skip if already logged -> extract text -> chunk -> embed ->
upsert to ChromaDB with deterministic ids (re-runs never duplicate) -> drop chunks left over
from an older version of the same file -> log to Postgres.
Requires backend/ on PYTHONPATH (reuses the app's own extraction/chunking services).
"""
import hashlib
import time
from pathlib import Path

DDL = """
create table if not exists ingestion_log (
    id serial primary key,
    filename text not null,
    sha256 char(64) not null unique,
    chunks integer not null,
    status text not null,
    duration_s double precision,
    error text,
    ingested_at timestamp default now()
)"""


def sha256_of(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def ensure_table(conn) -> None:
    with conn.cursor() as cur:
        cur.execute(DDL)
    conn.commit()


def find_new_pdfs(inbox: str, conn) -> list[str]:
    """PDFs in inbox whose content hash was not already ingested successfully."""
    ensure_table(conn)
    with conn.cursor() as cur:
        cur.execute("select sha256 from ingestion_log where status = 'ok'")
        done = {r[0].strip() for r in cur.fetchall()}
    return sorted(str(p) for p in Path(inbox).glob("*.pdf") if sha256_of(p) not in done)


def ingest_pdf(path: str, conn, *, embeddings, persist_dir: str, collection: str,
               chunk_size: int, chunk_overlap: int) -> dict:
    from langchain_community.vectorstores import Chroma
    from langchain_core.documents import Document
    from app.services.document_service import extract_text
    from app.services.vector_service import split_documents

    p, start, digest = Path(path), time.time(), sha256_of(Path(path))
    try:
        text = extract_text(p.name, p.read_bytes())
        chunks = split_documents([Document(page_content=text, metadata={"source": p.name})],
                                 chunk_size, chunk_overlap)
        ids = [f"{digest[:16]}-{i}" for i in range(len(chunks))]
        store = Chroma(collection_name=collection, embedding_function=embeddings,
                       persist_directory=persist_dir)
        old_ids = store.get(where={"source": p.name})["ids"]
        store.add_texts([c.page_content for c in chunks],
                        metadatas=[c.metadata for c in chunks], ids=ids)  # same ids -> upsert
        # Delete only after the new chunks are stored, so a failed embed keeps the old version.
        stale = sorted(set(old_ids) - set(ids))
        if stale:
            store.delete(ids=stale)
        status, err = "ok", None
    except Exception as exc:  # logged, then re-raised so Airflow retries the task
        status, err, chunks = "failed", str(exc)[:500], []
    duration = round(time.time() - start, 2)
    with conn.cursor() as cur:
        cur.execute("""insert into ingestion_log (filename, sha256, chunks, status, duration_s, error)
                       values (%s,%s,%s,%s,%s,%s)
                       on conflict (sha256) do update set chunks=excluded.chunks, status=excluded.status,
                       duration_s=excluded.duration_s, error=excluded.error, ingested_at=now()""",
                    (p.name, digest, len(chunks), status, duration, err))
    conn.commit()
    if status != "ok":
        raise RuntimeError(f"ingest failed for {p.name}: {err}")
    return {"file": p.name, "chunks": len(chunks), "duration_s": duration}


# ── Entry points for the DAG tasks (settings come from the environment) ────────

def connect():
    import os
    import psycopg2
    return psycopg2.connect(host=os.getenv("PGHOST", "localhost"), port=os.getenv("PGPORT", "5432"),
                            user=os.getenv("PGUSER", "postgres"), password=os.environ["PGPASSWORD"],
                            dbname=os.getenv("PGDATABASE", "underwriting"))


def detect_new(inbox: str) -> list[str]:
    with connect() as conn:
        found = find_new_pdfs(inbox, conn)
    if found:
        # The app only loads the guidelines into an EMPTY collection, so make sure they are
        # there before adding anything. Done here (one task) to avoid a race between ingests.
        from app.services.vector_service import build_vector_db
        build_vector_db()
    return found


def ingest_one(path: str) -> dict:
    import re
    from app.config import get_settings
    from app.services.vector_service import get_embeddings
    st = get_settings()
    # Same collection naming as vector_service.build_vector_db, so the app reads what we write.
    slug = re.sub(r"[^a-zA-Z0-9]+", "-", st.EMBEDDING_MODEL).strip("-")
    collection = f"{st.CHROMA_COLLECTION_NAME}_{slug}_{st.CHUNK_SIZE}_{st.CHUNK_OVERLAP}"[:100]
    with connect() as conn:
        return ingest_pdf(path, conn, embeddings=get_embeddings(), persist_dir=st.CHROMA_PERSIST_DIR,
                          collection=collection, chunk_size=st.CHUNK_SIZE, chunk_overlap=st.CHUNK_OVERLAP)
