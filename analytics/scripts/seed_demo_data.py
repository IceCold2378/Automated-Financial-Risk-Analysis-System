"""Insert SYNTHETIC demo rows so the dbt pipeline has data to run on.
Not real underwriting data. Never report metrics derived from these rows.
Usage: python seed_demo_data.py   (reads PG* env vars)"""
import os, random
from datetime import datetime, timedelta
import psycopg2

random.seed(42)
conn = psycopg2.connect(host=os.getenv("PGHOST", "localhost"), port=os.getenv("PGPORT", "5432"),
                        user=os.getenv("PGUSER", "postgres"), password=os.environ["PGPASSWORD"],
                        dbname=os.getenv("PGDATABASE", "underwriting"))
cur = conn.cursor()
cur.execute("select count(*) from analysis_records")
if cur.fetchone()[0]:
    raise SystemExit("analysis_records not empty; refusing to seed")
for i in range(1, 4):
    cur.execute("insert into users (email, hashed_password, full_name, role, is_active) values (%s,'x',%s,'analyst',1)",
                (f"demo{i}@example.com", f"Demo User {i}"))
cur.execute("select id from users")
uids = [r[0] for r in cur.fetchall()]
levels = [("low", 20, 40), ("moderate", 40, 65), ("high", 65, 85), ("critical", 85, 100)]
recs = {"low": "Approve", "moderate": "Manual Review", "high": "Manual Review", "critical": "Deny"}
now = datetime.utcnow()
for n in range(120):
    lvl, lo, hi = random.choices(levels, weights=[4, 3, 2, 1])[0]
    ts = now - timedelta(days=random.randint(0, 13), hours=random.randint(0, 23))
    cur.execute("""insert into analysis_records (user_id, filename, overall_risk_score, overall_risk_level,
        recommendation, guidelines_checked, processing_time_seconds, llm_provider, llm_model, created_at)
        values (%s,%s,%s,%s,%s,%s,%s,'demo','synthetic',%s)""",
        (random.choice(uids), f"synthetic_{n}.pdf", random.randint(lo, hi), lvl, recs[lvl],
         random.randint(3, 12), round(random.uniform(8, 40), 2), ts))
    cur.execute("insert into audit_logs (user_id, action, resource, created_at) values (%s,'analyze',%s,%s)",
                (random.choice(uids), f"synthetic_{n}.pdf", ts))
conn.commit()
print("seeded 3 users, 120 analyses, 120 audit rows (SYNTHETIC)")
