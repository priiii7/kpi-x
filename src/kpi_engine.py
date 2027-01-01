#!/usr/bin/env python3
"""
KPI engine. Reads KPI definitions from the `kpi.kpi_metadata` TABLE and generates SQL for any
(KPI, grain, group-by dimensions, filter). Nothing KPI-specific lives in this file.

  python src/kpi_engine.py build      # layer tables + metadata + kpi_values (one-way slices for every KPI)
  python src/kpi_engine.py catalog    # regenerate docs/kpi_catalog.md from the metadata table

Python:  eng = KPIEngine(); eng.df("churn", "month", group_by=["country","segment"], where="plan='Enterprise'")
"""
import json, os, sys, time
import duckdb, pandas as pd

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
DB = os.path.join(ROOT, "data", "kpix.duckdb")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from kpi_definitions import DEFINITIONS  # noqa: E402

KNOWN_DIMS = {"country", "segment", "channel", "device", "plan", "campaign", "feature"}
REQUIRED = ["kpi_name", "display_name", "category", "business_meaning", "formula_text", "unit", "additivity", "grains", "dimensions",
            "direction", "warn_z", "crit_z", "min_denominator", "interpretation"]
META_DDL = """
CREATE TABLE IF NOT EXISTS kpi.kpi_metadata (
  kpi_name VARCHAR PRIMARY KEY, display_name VARCHAR NOT NULL,
  category VARCHAR NOT NULL CHECK (category IN ('headline','component')),
  business_meaning VARCHAR NOT NULL, formula_text VARCHAR NOT NULL,
  base_relation VARCHAR, date_column VARCHAR, numerator_sql VARCHAR, denominator_sql VARCHAR,
  base_filter VARCHAR, dim_filter_overrides VARCHAR DEFAULT '{}',
  grains VARCHAR[] NOT NULL, dimensions VARCHAR[] NOT NULL,
  unit VARCHAR NOT NULL, additivity VARCHAR NOT NULL CHECK (additivity IN ('additive','ratio','distinct','derived')),
  censor_days INTEGER DEFAULT 0, derived_from VARCHAR[] DEFAULT [],
  derived_numerator VARCHAR, derived_denominator VARCHAR, derived_value VARCHAR,
  direction VARCHAR NOT NULL CHECK (direction IN ('higher_is_better','lower_is_better')),
  warn_z DOUBLE NOT NULL, crit_z DOUBLE NOT NULL, min_denominator INTEGER NOT NULL,
  interpretation VARCHAR NOT NULL, caveats VARCHAR DEFAULT '');
CREATE TABLE IF NOT EXISTS kpi.kpi_dimension_map (kpi_name VARCHAR NOT NULL, dim_name VARCHAR NOT NULL, PRIMARY KEY (kpi_name, dim_name));
"""
VALUES_DDL = """CREATE TABLE IF NOT EXISTS kpi.kpi_values (kpi_name VARCHAR, grain VARCHAR, period_start DATE, dim_name VARCHAR,
                dim_value VARCHAR, numerator DOUBLE, denominator DOUBLE, value DOUBLE)"""


class KPIEngine:
    def __init__(self, db=DB, read_only=False, con=None):
        self.con = con if con is not None else duckdb.connect(db, read_only=read_only)   # `con` lets the API inject a guarded, read-only connection
        self._meta = {}
        try:
            self.data_end = self.con.execute("SELECT max(date_id) FROM dates").fetchone()[0]
        except Exception:
            self.data_end = None

    # ---------------- setup ----------------
    def build_layer(self):
        self.con.execute(open(os.path.join(ROOT, "sql", "kpi_layer.sql")).read())

    def init_metadata(self):
        self.con.execute(META_DDL)

    def seed(self, defs=DEFINITIONS):
        self.init_metadata()
        self.con.execute("DELETE FROM kpi.kpi_dimension_map; DELETE FROM kpi.kpi_metadata")
        for d in defs: self.register_kpi(d)

    def register_kpi(self, d):
        """Add (or replace) a KPI. This is the ONLY step needed to add a metric."""
        miss = [f for f in REQUIRED if f not in d]
        if miss: raise ValueError(f"missing fields: {miss}")
        bad = set(d["dimensions"]) - KNOWN_DIMS
        if bad: raise ValueError(f"unknown dimensions {bad}")
        d = {**dict(base_relation=None, date_column=None, numerator_sql=None, denominator_sql=None, base_filter=None,
                    dim_filter_overrides={}, censor_days=0, derived_from=[], derived_numerator=None, derived_denominator=None,
                    derived_value=None, caveats=""), **d}
        if not d["derived_from"] and not (d["base_relation"] and d["numerator_sql"] and d["date_column"]):
            raise ValueError("atomic KPI needs base_relation, date_column, numerator_sql")
        self.con.execute("DELETE FROM kpi.kpi_dimension_map WHERE kpi_name = ?", [d["kpi_name"]])
        self.con.execute("DELETE FROM kpi.kpi_metadata WHERE kpi_name = ?", [d["kpi_name"]])
        cols = ["kpi_name", "display_name", "category", "business_meaning", "formula_text", "base_relation", "date_column", "numerator_sql",
                "denominator_sql", "base_filter", "dim_filter_overrides", "grains", "dimensions", "unit", "additivity", "censor_days",
                "derived_from", "derived_numerator", "derived_denominator", "derived_value", "direction", "warn_z", "crit_z",
                "min_denominator", "interpretation", "caveats"]
        vals = [json.dumps(d[c]) if c == "dim_filter_overrides" else d[c] for c in cols]
        self.con.execute(f"INSERT INTO kpi.kpi_metadata ({','.join(cols)}) VALUES ({','.join('?' * len(cols))})", vals)
        for dim in d["dimensions"]:
            self.con.execute("INSERT INTO kpi.kpi_dimension_map VALUES (?, ?)", [d["kpi_name"], dim])
        self._meta.pop(d["kpi_name"], None)

    def meta(self, name):
        if name not in self._meta:
            r = self.con.execute("SELECT * FROM kpi.kpi_metadata WHERE kpi_name = ?", [name]).df()
            if r.empty: raise KeyError(f"unknown KPI '{name}'")
            m = {k: (v.tolist() if hasattr(v, "tolist") else v) for k, v in r.iloc[0].to_dict().items()}
            m["dim_filter_overrides"] = json.loads(m["dim_filter_overrides"] or "{}")
            self._meta[name] = m
        return self._meta[name]

    def names(self, category=None):
        q = "SELECT kpi_name FROM kpi.kpi_metadata" + (f" WHERE category = '{category}'" if category else "") + " ORDER BY rowid"
        return [r[0] for r in self.con.execute(q).fetchall()]

    # ---------------- SQL generation ----------------
    def query(self, kpi, grain, group_by=(), where=None):
        """SQL returning: period_start, <group_by cols>, numerator, denominator, value."""
        m, group_by = self.meta(kpi), list(group_by)
        if grain not in m["grains"]: raise ValueError(f"{kpi} supports grains {m['grains']}, not '{grain}'")
        bad = [g for g in group_by if g not in m["dimensions"]]
        if bad: raise ValueError(f"{kpi} cannot be sliced by {bad}; allowed: {m['dimensions']}")
        if m["derived_from"]: return self._derived(m, grain, group_by, where)
        col = m["date_column"]
        per = f"CAST({col} AS DATE)" if grain == "day" else f"CAST(date_trunc('month', {col}) AS DATE)"
        filt = [f for f in [next((m["dim_filter_overrides"][g] for g in group_by if g in m["dim_filter_overrides"]), m["base_filter"]), where] if f]
        g_sel = "".join(f"{g}, " for g in group_by)
        pos = ", ".join(str(i) for i in range(1, len(group_by) + 2))
        den = m["denominator_sql"] or "CAST(NULL AS DOUBLE)"
        val = "numerator / nullif(denominator, 0)" if m["denominator_sql"] else "numerator"
        cens = self._censor(grain, int(m["censor_days"] or 0))
        return (f"SELECT period_start, {g_sel}numerator, denominator, {val} AS value FROM (\n"
                f"  SELECT {per} AS period_start, {g_sel}coalesce({m['numerator_sql']}, 0) AS numerator, {den} AS denominator\n"
                f"  FROM {m['base_relation']}{chr(10) + '  WHERE ' + ' AND '.join(f'({f})' for f in filt) if filt else ''}\n"
                f"  GROUP BY {pos}){cens}")

    def _censor(self, grain, c):
        """WHERE clause dropping periods whose observation window is still open."""
        if not c: return ""
        end = "CAST(period_start + INTERVAL 1 MONTH AS DATE) - 1" if grain == "month" else "period_start"
        return f"\nWHERE {end} + {c} <= DATE '{self.data_end}'"

    def _derived(self, m, grain, group_by, where):
        # Join over the UNION of keys so a slice missing from one component (e.g. a campaign with users but no revenue
        # this month) is kept. Missing ADDITIVE components are 0 (no revenue = $0), missing ratios stay NULL.
        comps = m["derived_from"]
        keys = ["period_start"] + group_by
        kl = ", ".join(keys)
        subs = {c: self.query(c, grain, group_by, where) for c in comps}
        spine = "\n  UNION\n  ".join(f"SELECT {kl} FROM ({q})" for q in subs.values())
        frm = ""
        for i, c in enumerate(comps):
            cm = self.meta(c)
            fill = cm["additivity"] in ("additive", "distinct")
            sel = (f"SELECT sp.*, coalesce(x.numerator, 0) AS numerator, x.denominator, coalesce(x.value, 0) AS value "
                   if fill else "SELECT sp.*, x.numerator, x.denominator, x.value ")
            piece = f"({sel}FROM spine sp LEFT JOIN ({subs[c]}) x USING ({kl})) AS {c}"
            frm += piece if i == 0 else f"\nJOIN {piece} USING ({kl})"
        g_sel = "".join(f"{g}, " for g in group_by)
        null = "CAST(NULL AS DOUBLE)"
        return (f"WITH spine AS (\n  {spine})\n"
                f"SELECT * FROM (SELECT period_start, {g_sel}{m['derived_numerator'] or null} AS numerator, "
                f"{m['derived_denominator'] or null} AS denominator, {m['derived_value']} AS value\nFROM {frm}){self._censor(grain, int(m['censor_days'] or 0))}")

    def df(self, kpi, grain, group_by=(), where=None):
        return self.con.execute(self.query(kpi, grain, group_by, where) + " ORDER BY 1").df()

    # ---------------- materialise one-way slices ----------------
    def compute_all(self, kpis=None, verbose=True):
        if kpis is None: self.con.execute("DROP TABLE IF EXISTS kpi.kpi_values")
        self.con.execute(VALUES_DDL)
        for k in kpis or self.names():
            self.con.execute("DELETE FROM kpi.kpi_values WHERE kpi_name = ?", [k])   # only this KPI's rows are replaced
            m, t0, n = self.meta(k), time.time(), 0
            for grain in m["grains"]:
                for dim in [None] + m["dimensions"]:
                    gb = [dim] if dim else []
                    sel = f"{'CAST(' + dim + ' AS VARCHAR)' if dim else chr(39) + 'all' + chr(39)}"
                    self.con.execute(f"""INSERT INTO kpi.kpi_values SELECT '{k}', '{grain}', period_start, '{dim or 'total'}', {sel},
                                         numerator, denominator, value FROM ({self.query(k, grain, gb)})""")
            n = self.con.execute("SELECT count(*) FROM kpi.kpi_values WHERE kpi_name = ?", [k]).fetchone()[0]
            if verbose: print(f"  {k:28s}{n:>9,} rows  {time.time() - t0:5.1f}s")

    # ---------------- documentation ----------------
    def catalog_md(self):
        out = ["# KPI Catalog", "",
               "_Generated from `kpi.kpi_metadata` by `python src/kpi_engine.py catalog`. Do not edit by hand._", "",
               "**Thresholds.** Every KPI starts with `warn_z = 2`, `crit_z = 3` (robust z-score vs a trailing baseline; about 5% and 0.3% "
               "two-sided false-alarm rates under normal noise). These are *starting points, not findings*: Phase 5 calibrates them by "
               "precision/recall against the planted anomalies and by sensitivity analysis. `min_denominator` suppresses alerts on slices "
               "too small to be reliable (binomial standard error ~ 1/sqrt(n)).", "",
               "**Slicing.** Dimension values are immutable per customer (signup-time attributes), so one-way slices are mutually exclusive "
               "and numerators/denominators add up to the total. This is what makes contribution-based root-cause analysis valid.", "",
               "| KPI | Unit | Grain | Type | Direction | Dimensions |", "|---|---|---|---|---|---|"]
        for k in self.names("headline") + self.names("component"):
            m = self.meta(k)
            out.append(f"| `{k}` | {m['unit']} | {'/'.join(m['grains'])} | {m['additivity']} | {m['direction'].replace('_', ' ')} | {', '.join(m['dimensions'])} |")
        for cat, title in [("headline", "Headline KPIs"), ("component", "Component KPIs (building blocks)")]:
            out += ["", f"## {title}"]
            for k in self.names(cat):
                m = self.meta(k)
                out += ["", f"### {m['display_name']} (`{k}`)", "",
                        f"- **Business meaning:** {m['business_meaning']}", f"- **Formula:** `{m['formula_text']}`"]
                if m["derived_from"]:
                    out += [f"- **Built from:** {', '.join(f'`{c}`' for c in m['derived_from'])}",
                            f"- **Numerator:** `{m['derived_numerator'] or 'n/a'}`", f"- **Denominator:** `{m['derived_denominator'] or 'n/a'}`"]
                else:
                    out += [f"- **Numerator:** `{m['numerator_sql']}`", f"- **Denominator:** `{m['denominator_sql'] or '1 (value = numerator)'}`"]
                out += [f"- **Grain:** {', '.join(m['grains'])}" + (f" (cohort: period = signup date; final after {m['censor_days']} days)" if m["censor_days"] else ""),
                        f"- **Dimensions:** {', '.join(m['dimensions'])}",
                        f"- **Thresholds:** warn z>={m['warn_z']:g}, critical z>={m['crit_z']:g} ({m['direction'].replace('_', ' ')}); ignore slices with denominator < {m['min_denominator']}",
                        f"- **Interpretation:** {m['interpretation']}"]
                if m["caveats"]: out.append(f"- **Caveats:** {m['caveats']}")
                g = m["grains"][-1]
                if m["derived_from"]:
                    parts = [f"-- component: {c}\n{self.query(c, g)}" for c in m["derived_from"]]
                    comb = f"-- combine (joined on period_start; missing additive components = 0)\nSELECT period_start, {m['derived_value']} AS {k}\nFROM {', '.join(m['derived_from'])}"
                    out += ["", f"SQL (generated, `{g}` grain, total; components shown separately):", "", "```sql", "\n\n".join(parts + [comb]), "```"]
                else:
                    out += ["", f"SQL (generated, `{g}` grain, total):", "", "```sql", self.query(k, g), "```"]
        return "\n".join(out) + "\n"


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "build"
    eng = KPIEngine()
    if cmd == "build":
        t = time.time(); print("building KPI layer..."); eng.build_layer(); print(f"  done {time.time() - t:.0f}s")
        eng.seed(); print("computing KPI values..."); eng.compute_all()
        print("total rows:", eng.con.execute("SELECT count(*) FROM kpi.kpi_values").fetchone()[0])
    if cmd in ("build", "catalog"):
        open(os.path.join(ROOT, "docs", "kpi_catalog.md"), "w").write(eng.catalog_md()); print("wrote docs/kpi_catalog.md")
