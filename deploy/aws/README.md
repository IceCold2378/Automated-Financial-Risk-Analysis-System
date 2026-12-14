# AWS stack (us-east-2)

Run these from the repo root (AWS CLI profile `fintech`).

| Command | What it does |
|---|---|
| `.\deploy\aws\fintech up` | Start the database and server. Airflow starts automatically. |
| `.\deploy\aws\fintech down` | Stop both. Data is kept. |
| `.\deploy\aws\fintech status` | Show whether each is on. |
| `.\deploy\aws\fintech airflow on\|off\|status\|ui` | Switch Airflow on or off (kept until changed); `ui` opens a tunnel to http://localhost:8080. |
| `.\deploy\aws\fintech deploy` | Upload code changes; the server installs them on boot (reboots it if running). |

- The server stops itself and the database 4 hours after boot.
- AWS restarts a stopped database after 7 days, so check the status weekly.
- To ingest a file, upload it to `s3://fintech-assistant-inbox-<account id>/inbox/`. The DAG runs hourly.
- Ingesting needs your OpenRouter key in Parameter Store as `/fintech-assistant/openrouter-api-key` (type SecureString).
- Cost: about $10/month at 10 hours a week, about $82 if left running, about $5 when off.
- `bootstrap.sh` is the server's EC2 user data (with `__BUCKET__` filled in). Setup output appears in the instance's system log.
- Run Command (`ssm send-command`) returns AccessDenied in this AWS project, so nothing here relies on it.
- The web app itself is not deployed on this server yet.
