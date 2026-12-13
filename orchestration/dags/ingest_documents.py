"""Airflow DAG: ingest new PDFs from an inbox into ChromaDB and log counts to Postgres."""
import os
from datetime import datetime, timedelta

from airflow.sdk import dag, task

DEFAULTS = {"retries": 3, "retry_delay": timedelta(minutes=1), "retry_exponential_backoff": True}


def _conn():
    import psycopg2
    return psycopg2.connect(host=os.getenv("PGHOST", "localhost"), port=os.getenv("PGPORT", "5432"),
                            user=os.getenv("PGUSER", "postgres"), password=os.environ["PGPASSWORD"],
                            dbname=os.getenv("PGDATABASE", "underwriting"))


@dag(schedule="@hourly", start_date=datetime(2026, 1, 1), catchup=False, default_args=DEFAULTS,
     max_active_runs=1, tags=["ingestion"])
def ingest_documents():
    @task
    def detect() -> list[str]:
        from ingest_lib import find_new_pdfs
        with _conn() as conn:
            found = find_new_pdfs(os.getenv("INGEST_INBOX", "/opt/airflow/inbox"), conn)
        if found:
            # The app only loads the guidelines into an EMPTY collection, so make sure they are
            # there before adding anything. Done here (one task) to avoid a race between ingests.
            from app.services.vector_service import build_vector_db
            build_vector_db()
        return found

    @task
    def ingest(path: str) -> dict:
        import re
        from app.config import get_settings
        from app.services.vector_service import get_embeddings
        from ingest_lib import ingest_pdf
        st = get_settings()
        # Same collection naming as vector_service.build_vector_db, so the app reads what we write.
        slug = re.sub(r"[^a-zA-Z0-9]+", "-", st.EMBEDDING_MODEL).strip("-")
        collection = f"{st.CHROMA_COLLECTION_NAME}_{slug}_{st.CHUNK_SIZE}_{st.CHUNK_OVERLAP}"[:100]
        with _conn() as conn:
            return ingest_pdf(path, conn, embeddings=get_embeddings(), persist_dir=st.CHROMA_PERSIST_DIR,
                              collection=collection, chunk_size=st.CHUNK_SIZE, chunk_overlap=st.CHUNK_OVERLAP)

    @task(trigger_rule="all_done")
    def summarize(results: list) -> None:
        ok = [r for r in results if isinstance(r, dict)]
        print(f"ingested {len(ok)} files, {sum(r['chunks'] for r in ok)} chunks")

    summarize(ingest.expand(path=detect()))


ingest_documents()
