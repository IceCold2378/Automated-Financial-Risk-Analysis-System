# Orchestration: Airflow ingestion + dbt

- `dags/ingest_documents.py`: hourly DAG. detect new PDFs (by SHA-256) -> extract/chunk/embed -> upsert to ChromaDB -> log to `ingestion_log`. 3 retries with backoff.
- `ingest_lib.py`: the logic, Airflow-free. Re-runs are idempotent (deterministic chunk ids + hash log).
- `../analytics/`: dbt project (staging views + `mart_risk_analysis_daily`, 16 tests).

Run dbt: `PGPASSWORD=... dbt build --profiles-dir analytics --project-dir analytics`
Run Airflow: Linux/WSL2/EC2 only (not native Windows). Set `PYTHONPATH=backend:orchestration`, `AIRFLOW__CORE__DAGS_FOLDER=orchestration/dags`, `INGEST_INBOX`, `PG*` env vars, then `airflow standalone`.\nThe task environment also needs `backend/requirements.txt`, the app's LLM provider settings, and `CHROMA_PERSIST_DIR` set to the same **absolute** path the app uses (the default is relative to the working directory).
Status: ingest logic is unit-tested (`backend/tests/test_ingest_lib.py`, fake embeddings). CI runs the DAG with an empty inbox; a run that ingests real files has not been done yet.
