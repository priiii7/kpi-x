#!/usr/bin/env python3
"""
Phase 4 -- data-quality pipeline: raw -> validation -> cleaning -> warehouse, with reconciliation, scoring, evaluation and monitoring.
Replaces the minimal loader (src/load_warehouse.py).

  python src/dq_pipeline.py detect      # register raw sources (contract + schema-drift mapping), evaluate every rule        (~2 min)
  python src/dq_pipeline.py build       # apply quarantine / dedupe / repair actions into the constrained warehouse tables   (~2 min)
  python src/dq_pipeline.py finalize    # indexes, reconciliation, impact analysis + score, detection evaluation, monitoring
  python src/dq_pipeline.py all
Everything is stored in the warehouse file itself (schema `dq`): rule_results, violations, quarantine, repair_log, schema_drift, reconciliation, score, evaluation, monitoring.
"""
import os, sys, time
import numpy as np, pandas as pd, duckdb
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dq_rules import CONTRACT, RULES, TABLE_VIEW, TYPE_FAMILY

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
RAW, DB, ART = os.path.join(ROOT, "data", "raw"), os.path.join(ROOT, "data", "kpix.duckdb"), os.path.join(ROOT, "data", "artifacts")
LOAD_ORDER = ["regions", "dates", "products", "marketing_campaigns", "customers", "subscriptions", "marketing_spend", "experiments", "experiment_events", "transactions", "sessions", "events", "support_tickets"]


def connect(fresh=False):
    if fresh and os.path.exists(DB): os.remove(DB)
    con = duckdb.connect(DB); os.makedirs("/tmp/duck_tmp", exist_ok=True)
    con.execute("PRAGMA memory_limit='2GB'"); con.execute("PRAGMA temp_directory='/tmp/duck_tmp'"); con.execute("PRAGMA threads=2"); return con


def family(t):
    t = t.upper().split("(")[0]
    if t.startswith("TIMESTAMP"): t = "TIMESTAMP"
    return TYPE_FAMILY.get(t, "other")


# ---------------- stage 1: register sources with contract + drift handling ----------------
def register(con):
    con.execute("CREATE SCHEMA IF NOT EXISTS dq")
    con.execute("CREATE OR REPLACE TABLE dq.schema_drift (source_file VARCHAR, logical_table VARCHAR, expected_column VARCHAR, found_column VARCHAR, expected_type VARCHAR, found_type VARCHAR, status VARCHAR, action VARCHAR)")
    for lt, c in CONTRACT.items():
        selects = []
        for i, f in enumerate(c["files"]):
            path = os.path.join(RAW, f + ".parquet"); found = {r[0]: r[1] for r in con.execute(f"DESCRIBE SELECT * FROM read_parquet('{path}')").fetchall()}; cols = []
            for col, fam in c["cols"].items():
                alias = next((a for a in c.get("aliases", {}).get(col, []) if a in found), None)
                if col in found: src, status, act = col, "OK", "none"
                elif alias: src, status, act = alias, "SCHEMA_DRIFT", f"mapped '{alias}' -> '{col}'"
                else: src, status, act = None, "MISSING", "column absent: filled with NULL, BLOCKING"
                ft = family(found[src]) if src else None
                if src and ft != fam and fam != "any" and ft != "any":
                    status = status + "+TYPE_MISMATCH" if status != "OK" else "TYPE_MISMATCH"; act = (act + "; " if act != "none" else "") + f"expected {fam}, found {ft}"
                con.execute("INSERT INTO dq.schema_drift VALUES (?,?,?,?,?,?,?,?)", [f, lt, col, src, fam, found.get(src), status, act])
                cols.append(f"{src} AS {col}" if src and src != col else (col if src else f"NULL AS {col}"))
            extra = [k for k in found if k not in c["cols"] and not any(k in v for v in c.get("aliases", {}).values())]
            for k in extra: con.execute("INSERT INTO dq.schema_drift VALUES (?,?,?,?,?,?,?,?)", [f, lt, None, k, None, found[k], "EXTRA_COLUMN", "ignored"])
            selects.append(f"SELECT {', '.join(cols)}, {i} * 1000000000 + file_row_number AS _rn, '{f}' AS _src FROM read_parquet('{path}', file_row_number=true)")
        con.execute(f"CREATE OR REPLACE VIEW {TABLE_VIEW[lt]} AS " + " UNION ALL BY NAME ".join(selects))


# ---------------- stage 1b: evaluate every rule ----------------
def detect(con):
    con.execute("CREATE OR REPLACE TABLE dq.violations (tbl VARCHAR, rule VARCHAR, key VARCHAR, rn BIGINT)"); res = []
    rows_checked = {t: con.execute(f"SELECT count(*) FROM {v}").fetchone()[0] for t, v in TABLE_VIEW.items()}
    for r in RULES:
        t0 = time.time(); con.execute(f"INSERT INTO dq.violations SELECT '{r.table}', '{r.id}', CAST({r.key} AS VARCHAR), t._rn {r.frm}")
        n, nk = con.execute("SELECT count(*), count(DISTINCT key) FROM dq.violations WHERE rule = ?", [r.id]).fetchone()
        res.append(dict(rule=r.id, table=r.table, dimension=r.dimension, severity=r.severity, action=r.action, rows_checked=rows_checked[r.table], violating_rows=n, violating_keys=nk, violation_rate=n / rows_checked[r.table], description=r.desc, seconds=round(time.time() - t0, 1)))
        print(f"  {r.id:38s}{n:>9,}  {time.time() - t0:5.1f}s", flush=True)
    d = pd.DataFrame(res); con.execute("CREATE OR REPLACE TABLE dq.rule_results AS SELECT * FROM d"); return rows_checked


# ---------------- stage 2: build the warehouse ----------------
def ddl_parts():
    s = open(os.path.join(ROOT, "sql", "schema.sql")).read(); a, b = s.split("-- Indexes"); return a, "-- Indexes" + b


def quarantine_rules(t): return [r.id for r in RULES if r.table == t and r.action == "quarantine"]


def _pk(t):
    c = CONTRACT[t]; pk = ", ".join(c["pk"]); tup = f"({pk})" if len(c["pk"]) > 1 else pk; tpk = ", ".join("t." + k for k in c["pk"]); ttup = f"({tpk})" if len(c["pk"]) > 1 else tpk; return pk, tup, ttup


def _qin(t):
    q = quarantine_rules(t); return "(" + ",".join(f"'{x}'" for x in q) + ")" if q else "('__none__')"


def clean_select(t, cols, extra_from="", where_extra="1=1"):
    """Rows that survive: not quarantined, and for duplicate keys only the best copy (a valid copy is preferred over a corrupted one)."""
    view = TABLE_VIEW[t]; pk, tup, ttup = _pk(t)
    return f"""WITH q AS (SELECT DISTINCT rn FROM dq.violations WHERE tbl = '{t}' AND rule IN {_qin(t)}),
      dupk AS (SELECT {pk} FROM {view} GROUP BY {pk} HAVING count(*) > 1),
      best AS (SELECT {pk}, arg_min(_rn, (CASE WHEN _rn IN (SELECT rn FROM q) THEN 1000000000000 ELSE 0 END) + _rn) AS best_rn FROM {view} WHERE {tup} IN (SELECT {tup} FROM dupk) GROUP BY {pk})
      SELECT {cols} FROM {view} t {extra_from}
      WHERE t._rn NOT IN (SELECT rn FROM q) AND ({ttup} NOT IN (SELECT {tup} FROM dupk) OR t._rn IN (SELECT best_rn FROM best)) AND {where_extra}"""


def classify_sql(t):
    """Exclusive, exhaustive classification of every raw row: loaded / duplicate_removed / quarantined."""
    view = TABLE_VIEW[t]; pk, tup, ttup = _pk(t); keyexpr = " || '|' || ".join(f"CAST(t.{k} AS VARCHAR)" for k in CONTRACT[t]["pk"])
    return f"""WITH q AS (SELECT rn, string_agg(DISTINCT rule, ',') AS why FROM dq.violations WHERE tbl = '{t}' AND rule IN {_qin(t)} GROUP BY rn),
      dupk AS (SELECT {pk} FROM {view} GROUP BY {pk} HAVING count(*) > 1),
      best AS (SELECT {pk}, arg_min(_rn, (CASE WHEN _rn IN (SELECT rn FROM q) THEN 1000000000000 ELSE 0 END) + _rn) AS best_rn FROM {view} WHERE {tup} IN (SELECT {tup} FROM dupk) GROUP BY {pk})
      SELECT t._rn AS rn, {keyexpr} AS key,
             CASE WHEN {ttup} IN (SELECT {tup} FROM dupk) AND t._rn NOT IN (SELECT best_rn FROM best) THEN 'duplicate_removed' WHEN t._rn IN (SELECT rn FROM q) THEN 'quarantined' ELSE 'loaded' END AS fate,
             q.why AS why FROM {view} t LEFT JOIN q ON q.rn = t._rn"""


def build(con):
    a, _ = ddl_parts(); con.execute("DROP TABLE IF EXISTS dq.reconciliation"); con.execute("CREATE OR REPLACE TABLE dq.quarantine (tbl VARCHAR, key VARCHAR, rn BIGINT, fate VARCHAR, reason VARCHAR)")
    con.execute("CREATE OR REPLACE TABLE dq.repair_log (tbl VARCHAR, key VARCHAR, col VARCHAR, old_value VARCHAR, new_value VARCHAR, rule VARCHAR)")
    con.execute(a)                                                         # tables + constraints (indexes are created after the bulk load)
    recon = []
    for t in LOAD_ORDER:
        t0 = time.time(); cols = ", ".join(f"t.{c}" for c in CONTRACT[t]["cols"]); extra_from = ""; where = "1=1"
        if t == "transactions": cols = ", ".join(f"t.{c}" for c in ["transaction_id", "customer_id", "subscription_id", "product_id", "txn_ts"]) + ", CAST(t.txn_ts AS DATE) AS txn_date, t.txn_type, t.amount_usd, t.cogs_usd, t.status"
        if t == "sessions":
            cols = ("t.session_id, t.visitor_id, t.customer_id, t.session_ts, CAST(t.session_ts AS DATE) AS session_date, t.session_type, "
                    "CASE WHEN t.duration_sec <= 0 OR t.duration_sec > 86400 THEN NULL ELSE t.duration_sec END AS duration_sec, t.device, t.channel, t.campaign_id, COALESCE(t.region_id, cu.region_id) AS region_id")
            extra_from = "LEFT JOIN customers cu ON cu.customer_id = t.customer_id"
            con.execute("""INSERT INTO dq.repair_log SELECT 'sessions', CAST(v.key AS VARCHAR), 'duration_sec', CAST(t.duration_sec AS VARCHAR), NULL, v.rule FROM dq.violations v JOIN raw_sessions t ON t._rn = v.rn
                           WHERE v.rule IN ('SESSION_DURATION_NONPOSITIVE','SESSION_DURATION_IMPOSSIBLE')""")
            con.execute("""INSERT INTO dq.repair_log SELECT 'sessions', CAST(v.key AS VARCHAR), 'region_id', NULL, CAST(cu.region_id AS VARCHAR), v.rule FROM dq.violations v JOIN raw_sessions t ON t._rn = v.rn
                           JOIN (SELECT DISTINCT ON (customer_id) customer_id, region_id FROM raw_customers) cu ON cu.customer_id = t.customer_id WHERE v.rule = 'SESSION_REGION_MISSING'""")
        if t == "marketing_spend": cols = "t.campaign_id, t.spend_date, t.spend_usd, t.impressions, t.clicks"
        con.execute(f"INSERT INTO {t} {clean_select(t, cols, extra_from, where)}")
        con.execute(f"INSERT INTO dq.quarantine SELECT '{t}', key, rn, fate, coalesce(why, 'duplicate primary key (kept the best copy)') FROM ({classify_sql(t)}) WHERE fate <> 'loaded'")
        d = dict(con.execute(f"SELECT fate, count(*) FROM ({classify_sql(t)}) GROUP BY 1").fetchall()); raw_n = sum(d.values()); loaded = con.execute(f"SELECT count(*) FROM {t}").fetchone()[0]
        recon.append(dict(tbl=t, raw_rows=raw_n, loaded_rows=loaded, duplicates_removed=d.get("duplicate_removed", 0), quarantined=d.get("quarantined", 0), balanced=bool(raw_n == loaded + d.get("duplicate_removed", 0) + d.get("quarantined", 0) and loaded == d.get("loaded", 0))))
        print(f"  {t:22s} raw {raw_n:>11,} -> loaded {loaded:>11,}  (dups removed {d.get('duplicate_removed', 0):,}, quarantined {d.get('quarantined', 0):,}) {time.time() - t0:5.1f}s", flush=True)
    r = pd.DataFrame(recon); con.execute("CREATE OR REPLACE TABLE dq.reconciliation AS SELECT * FROM r")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "all"
    if cmd in ("detect", "all"):
        con = connect(fresh=True); register(con); print(con.execute("SELECT source_file, expected_column, found_column, status, action FROM dq.schema_drift WHERE status <> 'OK'").df().to_string(index=False)); detect(con); con.close()
    if cmd in ("build", "all"):
        con = connect(); build(con); con.close()
    if cmd in ("finalize", "all"):
        import dq_finalize; con = connect(); dq_finalize.run(con); con.close()
