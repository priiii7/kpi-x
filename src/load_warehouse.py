#!/usr/bin/env python3
"""
Minimal raw -> warehouse loader (Phase 2 proof that the DDL holds the data).
The full validation/quality-score pipeline arrives in Phase 4; here we apply the obvious
deterministic fixes and LOG every rejected row so nothing disappears silently.

Usage: python src/load_warehouse.py
"""
import os, json, duckdb

ROOT = os.path.join(os.path.dirname(__file__), "..")
RAW, DB = os.path.join(ROOT, "data", "raw"), os.path.join(ROOT, "data", "kpix.duckdb")
if os.path.exists(DB): os.remove(DB)
con = duckdb.connect(DB)
con.execute(open(os.path.join(ROOT, "sql", "schema.sql")).read().split("-- Indexes")[0])  # tables + constraints first
rp = lambda n: f"read_parquet('{RAW}/{n}.parquet')"
rejects = {}


def load(table, select, reject_where=None, cols=None):
    """Insert `select` into table; count rows excluded by reject_where (SQL over the raw view)."""
    if reject_where:
        rejects[table] = con.execute(f"SELECT count(*) FROM ({select}) WHERE {reject_where}").fetchone()[0]
        select = f"SELECT {cols or '*'} FROM ({select}) WHERE NOT ({reject_where})"
    con.execute(f"INSERT INTO {table} {select}")


for t in ["regions", "products", "marketing_campaigns", "experiments"]:
    load(t, f"SELECT * FROM {rp(t)}")
load("dates", f"SELECT * FROM {rp('dates')}")
# schema drift: 'spend' vs 'spend_usd'
load("marketing_spend", f"""SELECT campaign_id, spend_date, spend AS spend_usd, coalesce(impressions, clicks * 40) AS impressions, clicks
                            FROM {rp('marketing_spend_2024_2025H1')}
                            UNION ALL SELECT campaign_id, spend_date, spend_usd, coalesce(impressions, clicks * 40), clicks
                            FROM {rp('marketing_spend_2025H2')}""")
# customers: dedupe on PK (keep first)
load("customers", f"SELECT DISTINCT ON (customer_id) * FROM {rp('customers')} ORDER BY customer_id")
load("subscriptions", f"SELECT * FROM {rp('subscriptions')}")
# `med` = median charge of the same subscription+product; a charge >10x its own median is a keying error (100x injected),
# not a real upsell (seat changes are not modelled). Single-charge subscriptions cannot be tested this way (Phase 4 adds more checks).
load("transactions", f"""SELECT DISTINCT ON (transaction_id) transaction_id, customer_id, subscription_id, product_id, txn_ts,
                                CAST(txn_ts AS DATE) AS txn_date, txn_type, amount_usd, cogs_usd, status,
                                median(abs(amount_usd)) OVER (PARTITION BY subscription_id, product_id) AS med
                         FROM {rp('transactions')} ORDER BY transaction_id""",
     reject_where="amount_usd <= 0 OR txn_date < DATE '2024-01-01' OR txn_date > DATE '2025-12-31' OR amount_usd > 10 * med",
     cols="transaction_id, customer_id, subscription_id, product_id, txn_ts, txn_date, txn_type, amount_usd, cogs_usd, status")
load("sessions", f"""SELECT session_id, visitor_id, customer_id, session_ts, CAST(session_ts AS DATE) AS session_date, session_type,
                            duration_sec, device, channel, campaign_id, region_id
                     FROM (SELECT * FROM {rp('sessions_acq')} UNION ALL SELECT * FROM {rp('sessions_prod')})""",
     reject_where="duration_sec <= 0 OR duration_sec > 86400")
load("events", f"""SELECT DISTINCT ON (event_id) event_id, session_id, customer_id, event_ts, event_name, feature_name
                   FROM {rp('events')} ORDER BY event_id""",
     reject_where="customer_id NOT IN (SELECT customer_id FROM customers) OR session_id NOT IN (SELECT session_id FROM sessions)")
load("support_tickets", f"SELECT * FROM {rp('support_tickets')}")
load("experiment_events", f"SELECT * FROM {rp('experiment_events')}")
con.execute(open(os.path.join(ROOT, "sql", "schema.sql")).read().split("-- Indexes")[1].split("\n", 1)[1])  # indexes last (faster bulk load)

print("rows loaded:")
for (t,) in con.execute("SHOW TABLES").fetchall():
    print(f"  {t:22s}{con.execute(f'SELECT count(*) FROM {t}').fetchone()[0]:>12,}")
print("rejected by loader:", json.dumps(rejects))
