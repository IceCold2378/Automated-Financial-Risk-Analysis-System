#!/usr/bin/env bash
# Run as root on the Ubuntu 24.04 server by bootstrap.sh. Safe to re-run.
set -euo pipefail
BUCKET="$1"
ROOT=/opt/fintech
AIRFLOW_VERSION=3.4.1
export DEBIAN_FRONTEND=noninteractive

if [ ! -f /swapfile ]; then
  fallocate -l 2G /swapfile && chmod 600 /swapfile && mkswap /swapfile && swapon /swapfile
  echo '/swapfile none swap sw 0 0' >> /etc/fstab
fi
apt-get update -q
apt-get install -y -q python3-venv python3-pip
id fintech >/dev/null 2>&1 || useradd --system --create-home --home-dir $ROOT/home fintech
mkdir -p $ROOT/inbox $ROOT/data $ROOT/airflow

[ -d $ROOT/venv-app ] || python3 -m venv $ROOT/venv-app
$ROOT/venv-app/bin/pip install -q --upgrade pip
$ROOT/venv-app/bin/pip install -q -r $ROOT/app/backend/requirements.txt psycopg2-binary pendulum
printf '%s\n' $ROOT/app/backend $ROOT/app/orchestration \
  > "$($ROOT/venv-app/bin/python -c 'import sysconfig; print(sysconfig.get_path("purelib"))')/fintech.pth"

[ -d $ROOT/venv-airflow ] || python3 -m venv $ROOT/venv-airflow
$ROOT/venv-airflow/bin/pip install -q --upgrade pip
$ROOT/venv-airflow/bin/pip install -q "apache-airflow==$AIRFLOW_VERSION" psycopg2-binary \
  --constraint "https://raw.githubusercontent.com/apache/airflow/constraints-$AIRFLOW_VERSION/constraints-3.12.txt"

cat > /etc/fintech.env <<ENV
BUCKET=$BUCKET
AWS_REGION=us-east-2
DB_ID=fintech-db
ENV

# Secrets are read from Parameter Store at start-up and never written to disk.
cat > $ROOT/env.sh <<'ENVSH'
AWS=/usr/local/bin/aws
param() { $AWS ssm get-parameter --region "$AWS_REGION" --name "/fintech-assistant/$1" --with-decryption --query Parameter.Value --output text; }
export PGHOST="$($AWS rds describe-db-instances --region "$AWS_REGION" --db-instance-identifier "$DB_ID" --query 'DBInstances[0].Endpoint.Address' --output text)"
export PGUSER=fintech_admin PGDATABASE=underwriting PGSSLMODE=require
export PGPASSWORD="$(param db-password)"
export OPENROUTER_API_KEY="$(param openrouter-api-key 2>/dev/null || true)"
export LLM_PROVIDER=openrouter ENVIRONMENT=production DEBUG=false
export CHROMA_PERSIST_DIR=/opt/fintech/data/chroma INGEST_INBOX=/opt/fintech/inbox
export APP_PYTHON=/opt/fintech/venv-app/bin/python
export AIRFLOW_HOME=/opt/fintech/airflow
export AIRFLOW__CORE__DAGS_FOLDER=/opt/fintech/app/orchestration/dags
export AIRFLOW__CORE__LOAD_EXAMPLES=false
export AIRFLOW__CORE__DAGS_ARE_PAUSED_AT_CREATION=false
# No login screen: the UI listens on localhost only and is reached through an AWS tunnel.
export AIRFLOW__CORE__SIMPLE_AUTH_MANAGER_ALL_ADMINS=true
export AIRFLOW__API__HOST=127.0.0.1
export PATH=/opt/fintech/venv-airflow/bin:$PATH
ENVSH
cat > $ROOT/start-airflow.sh <<'START'
#!/usr/bin/env bash
set -euo pipefail
. /opt/fintech/env.sh
exec airflow standalone
START
chmod 755 $ROOT/start-airflow.sh
chmod 644 $ROOT/env.sh

# Applies the on/off switch kept in Parameter Store (set by `fintech airflow on|off`).
cat > $ROOT/airflow-switch.sh <<'SWITCH'
#!/usr/bin/env bash
want="$(/usr/local/bin/aws ssm get-parameter --region "$AWS_REGION" --name /fintech-assistant/airflow --query Parameter.Value --output text 2>/dev/null || echo on)"
before="$(systemctl is-active fintech-airflow || true)"
if [ "$want" = off ]; then
  systemctl stop fintech-airflow
else
  systemctl start fintech-airflow
fi
after="$(systemctl is-active fintech-airflow || true)"
# Changes go to the system log, readable from outside with `aws ec2 get-console-output`.
if [ "$before" != "$after" ]; then
  echo "[fintech] $(date -u +%H:%M:%S) airflow switch=$want service: $before -> $after" > /dev/console
fi
SWITCH
chmod 755 $ROOT/airflow-switch.sh
chown -R fintech:fintech $ROOT/inbox $ROOT/data $ROOT/airflow $ROOT/home

cat > /etc/systemd/system/fintech-airflow.service <<UNIT
[Unit]
Description=Airflow (ingestion DAG)
After=network-online.target
Wants=network-online.target
[Service]
User=fintech
EnvironmentFile=/etc/fintech.env
WorkingDirectory=$ROOT
ExecStart=$ROOT/start-airflow.sh
Restart=on-failure
RestartSec=30
UNIT

cat > /etc/systemd/system/fintech-switch.service <<UNIT
[Unit]
Description=Apply the Airflow on/off switch
[Service]
Type=oneshot
EnvironmentFile=/etc/fintech.env
ExecStart=$ROOT/airflow-switch.sh
UNIT
cat > /etc/systemd/system/fintech-switch.timer <<UNIT
[Unit]
Description=Check the Airflow switch every minute
[Timer]
OnBootSec=30s
OnUnitActiveSec=1min
[Install]
WantedBy=timers.target
UNIT

cat > /etc/systemd/system/fintech-inbox.service <<UNIT
[Unit]
Description=Copy new PDFs from S3 to the inbox
[Service]
Type=oneshot
User=fintech
EnvironmentFile=/etc/fintech.env
ExecStart=/usr/local/bin/aws s3 sync s3://$BUCKET/inbox/ $ROOT/inbox --region us-east-2 --only-show-errors
UNIT
cat > /etc/systemd/system/fintech-inbox.timer <<UNIT
[Unit]
Description=Check the S3 inbox every 5 minutes
[Timer]
OnBootSec=1min
OnUnitActiveSec=5min
[Install]
WantedBy=timers.target
UNIT

# Safety net: stop the database and this server 4 hours after boot.
cat > /etc/systemd/system/fintech-autostop.service <<UNIT
[Unit]
Description=Stop the database and the server
[Service]
Type=oneshot
EnvironmentFile=/etc/fintech.env
ExecStart=-/usr/local/bin/aws rds stop-db-instance --region us-east-2 --db-instance-identifier fintech-db
ExecStart=/usr/sbin/shutdown -h now
UNIT
cat > /etc/systemd/system/fintech-autostop.timer <<UNIT
[Unit]
Description=Auto-stop 4 hours after boot
[Timer]
OnBootSec=4h
[Install]
WantedBy=timers.target
UNIT

systemctl daemon-reload
systemctl enable --now fintech-inbox.timer fintech-autostop.timer fintech-switch.timer
if systemctl is-active --quiet fintech-airflow; then systemctl restart fintech-airflow; fi

# Smoke test: one real run of the DAG against the database (the result shows in the server console).
runuser -u fintech -- bash -c 'set -a; . /etc/fintech.env; . /opt/fintech/env.sh; export AIRFLOW_HOME=/tmp/airflow-smoke; cd /tmp
  airflow db migrate >/dev/null 2>&1; airflow dags test ingest_documents > /tmp/dag-test.log 2>&1' || true
grep -E "state=|ingested [0-9]+ files|Error|ERROR" /tmp/dag-test.log | tail -12 || true

# Start the service now (respecting the on/off switch) and report its health.
(set -a; . /etc/fintech.env; $ROOT/airflow-switch.sh)
for _ in $(seq 1 36); do
  health="$(curl -sf http://127.0.0.1:8080/api/v2/monitor/health || true)"
  [ -n "$health" ] && break
  sleep 5
done
echo "airflow service: $(systemctl is-active fintech-airflow || true)"
echo "airflow health: ${health:-no answer}"
echo "setup complete"
