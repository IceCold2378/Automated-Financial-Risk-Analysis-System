"""Airflow DAG: ingest new PDFs from an inbox into ChromaDB and log counts to Postgres.

The app's packages clash with Airflow's (FastAPI vs. Starlette), so on a server set APP_PYTHON to the
interpreter of a second virtualenv and the two app tasks run there. Unset, they run in Airflow's own.
"""
import os
from datetime import datetime, timedelta

from airflow.sdk import dag, task

DEFAULTS = {"retries": 3, "retry_delay": timedelta(minutes=1), "retry_exponential_backoff": True}
APP_PYTHON = os.getenv("APP_PYTHON")


# Task bodies are plain functions with local imports: external_python runs their source on its own.
def detect_new_pdfs() -> list[str]:
    import os
    import ingest_lib
    return ingest_lib.detect_new(os.getenv("INGEST_INBOX", "/opt/airflow/inbox"))


def ingest_one_pdf(path: str) -> dict:
    import ingest_lib
    return ingest_lib.ingest_one(path)


def app_task(fn, task_id: str):
    if APP_PYTHON:
        return task.external_python(task_id=task_id, python=APP_PYTHON, expect_airflow=False)(fn)
    return task(task_id=task_id)(fn)


@dag(schedule="@hourly", start_date=datetime(2026, 1, 1), catchup=False, default_args=DEFAULTS,
     max_active_runs=1, tags=["ingestion"])
def ingest_documents():
    detect = app_task(detect_new_pdfs, "detect")
    ingest = app_task(ingest_one_pdf, "ingest")

    @task(trigger_rule="all_done")
    def summarize(results: list) -> None:
        ok = [r for r in results if isinstance(r, dict)]
        print(f"ingested {len(ok)} files, {sum(r['chunks'] for r in ok)} chunks")

    summarize(ingest.expand(path=detect()))


ingest_documents()
