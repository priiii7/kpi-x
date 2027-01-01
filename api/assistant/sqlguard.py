"""
SQL guard: the only path from the assistant/API to the database.

Layer 1  validate(): conservative allow-list validator (single SELECT/WITH statement, no comments, no DDL/DML/admin keywords, no file/network
         table functions, FROM/JOIN only on warehouse tables, the `kpi` schema, or CTEs defined in the same statement).
Layer 2  GuardedConnection: DuckDB opened READ-ONLY with external access disabled and the configuration locked, one cursor per thread.
Either layer alone would block the attacks in tests/test_assistant.py; both are kept (defence in depth).
"""
import re, threading
import duckdb

FORBIDDEN = {w for w in """insert update delete drop create alter attach detach copy export import install load pragma call set reset vacuum checkpoint truncate grant revoke
begin commit rollback execute prepare force describe show summarize explain read_csv read_csv_auto read_parquet read_json read_json_auto read_text read_blob glob parquet_scan csv_scan
parquet_metadata parquet_schema sniff_csv query query_table getenv current_setting system http_get httpfs shell pg_sleep sleep""".split()}
FORBIDDEN_PREFIX = ("duckdb_", "pragma_", "pg_", "information_schema", "sqlite_", "read_", "write_")
TABLES = {"customers", "regions", "products", "subscriptions", "transactions", "sessions", "events", "support_tickets", "experiments", "experiment_events",
          "marketing_campaigns", "marketing_spend", "dates"}


class SQLRejected(ValueError):
    pass


def _scan(sql):
    """SQL with string literals blanked (their content is data, not code)."""
    return re.sub(r"'(?:[^']|'')*'", "''", sql)


def validate(sql: str) -> str:
    if not isinstance(sql, str) or not sql.strip(): raise SQLRejected("empty statement")
    s = sql.strip()
    if "--" in s or "/*" in s or "*/" in s: raise SQLRejected("comments are not allowed")
    if s.endswith(";"): s = s[:-1].rstrip()
    if ";" in _scan(s): raise SQLRejected("multiple statements are not allowed")
    low = _scan(s).lower()
    if not re.match(r"^\s*(select|with)\b", low): raise SQLRejected("only SELECT / WITH statements are allowed")
    words = set(re.findall(r"\b[a-z_][a-z0-9_]*\b", low))
    bad = sorted(w for w in words if w in FORBIDDEN or w.startswith(FORBIDDEN_PREFIX))
    if bad: raise SQLRejected(f"forbidden token(s): {bad}")
    if re.search(r"\bfrom\s+[\w\.]+(?:\s+(?:as\s+)?\w+)?\s*,", low): raise SQLRejected("implicit (comma) joins are not allowed")
    ctes = set(re.findall(r"\b([a-z_]\w*)\s+as\s*\(", low))
    for rel in re.findall(r"\b(?:from|join)\s+([a-z_][\w\.]*)", low):
        if rel in ctes or rel in TABLES or rel.startswith("kpi."): continue
        raise SQLRejected(f"relation '{rel}' is not on the allow-list")
    return s


class GuardedConnection:
    """Drop-in for the `con` used by KPIEngine: .execute(sql, params) validates first, runs on a read-only, no-external-access DuckDB connection."""
    def __init__(self, path):
        self._con = duckdb.connect(path, read_only=True); self._con.execute("SET enable_external_access=false"); self._con.execute("SET lock_configuration=true")
        self._tl = threading.local(); self.executed = []                         # audit trail of every statement run

    def _cursor(self):
        if not hasattr(self._tl, "c"): self._tl.c = self._con.cursor()
        return self._tl.c

    def execute(self, sql, params=None):
        sql = validate(sql); self.executed.append(sql)
        return self._cursor().execute(sql, params) if params is not None else self._cursor().execute(sql)
