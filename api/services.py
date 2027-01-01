"""Service layer shared by the REST endpoints and the assistant tools. All database access goes through the guarded, read-only connection."""
import os, sys, json, re, functools
import numpy as np, pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "src")); sys.path.insert(0, ROOT)
from api.assistant.sqlguard import GuardedConnection        # noqa: E402
from kpi_engine import KPIEngine                              # noqa: E402
from rca import RCA                                           # noqa: E402
import anomaly as A                                           # noqa: E402
import experiments as X                                       # noqa: E402

ART = os.path.join(ROOT, "data", "artifacts")
DIMS = ["country", "segment", "channel", "device", "plan"]
UNIT = {"usd": "usd", "pct": "ratio", "count": "count", "seconds": "seconds", "ratio": "plain"}
FORECAST_METRICS = {"revenue": "revenue", "dau": "dau", "conversion": "conversion"}


class Context:
    def __init__(self, db=None):
        self.db = db or os.path.join(ROOT, "data", "kpix.duckdb"); self.con = GuardedConnection(self.db); self.eng = KPIEngine(con=self.con); self.rca = RCA(self.eng)
        self.as_of = pd.Timestamp(self.con.execute("SELECT max(date_id) FROM dates").fetchone()[0]); self._art = {}; self._anom = {}
        self.eng.data_end = self.as_of.date()

    def art(self, name):
        if name not in self._art:
            path = os.path.join(ART, name); self._art[name] = None if not os.path.exists(path) else (json.load(open(path)) if name.endswith(".json") else pd.read_csv(path))
        return self._art[name]

    def holiday_days(self, start, end):
        r = self.con.execute("SELECT count(*) FROM dates WHERE is_holiday_period AND date_id BETWEEN ? AND ?", [pd.Timestamp(start).date(), pd.Timestamp(end).date()]).fetchone()
        return int(r[0])


@functools.lru_cache(maxsize=1)
def get_context() -> Context: return Context()


# ---------------- KPI catalogue ----------------
def kpi_list(ctx, category=None):
    h = ctx.art("kpi_health_latest.csv"); hs = {} if h is None else h.set_index("kpi").to_dict("index"); out = []
    for k in ctx.eng.names(category):
        m = ctx.eng.meta(k); out.append(dict(name=k, display_name=m["display_name"], category=m["category"], unit=m["unit"], grains=m["grains"], dimensions=m["dimensions"],
                                             direction=m["direction"], health_status=hs.get(k, {}).get("status"), health_score=hs.get(k, {}).get("health")))
    return out


def latest_period(ctx, kpi, grain=None):
    m = ctx.eng.meta(kpi); grain = grain or ("month" if "month" in m["grains"] else "day"); df = ctx.eng.df(kpi, grain); df = df.dropna(subset=["value"])
    return grain, df


def kpi_detail(ctx, kpi):
    m = ctx.eng.meta(kpi); grain, df = latest_period(ctx, kpi); df["period_start"] = pd.to_datetime(df.period_start); last = df.iloc[-1]; prev = df.iloc[-2] if len(df) > 1 else None
    yoy = df[df.period_start == last.period_start - pd.DateOffset(years=1)] if grain == "month" else df[df.period_start == last.period_start - pd.DateOffset(years=1)]
    h = ctx.art("kpi_health_latest.csv"); hr = None if h is None or kpi not in set(h.kpi) else h[h.kpi == kpi].iloc[0]
    return dict(meta=m, grain=grain, latest_period=str(last.period_start.date()), latest_value=float(last.value), previous_value=None if prev is None else float(prev.value),
                yoy_value=None if yoy.empty else float(yoy.value.iloc[0]), health=None if hr is None else dict(status=hr.status, score=float(hr.health), month=hr.month, drivers=hr.main_drivers, explanation=hr.explanation),
                sql=ctx.eng.query(kpi, grain))


def known_values(ctx, kpi, dim):
    r = ctx.con.execute("SELECT DISTINCT dim_value FROM kpi.kpi_values WHERE kpi_name = ? AND dim_name = ?", [kpi, dim]).fetchall(); return sorted(x[0] for x in r)


def where_for(ctx, kpi, dim, value):
    """Builds a filter ONLY from a validated dimension and a value that exists in the data (no raw SQL from callers)."""
    if dim is None: return None
    if dim not in ctx.eng.meta(kpi)["dimensions"]: raise ValueError(f"{kpi} cannot be sliced by '{dim}'; allowed: {ctx.eng.meta(kpi)['dimensions']}")
    if value not in known_values(ctx, kpi, dim): raise ValueError(f"unknown value '{value}' for dimension '{dim}'")
    return f"{dim} = '{value}'"


def trend(ctx, kpi, grain, start=None, end=None, dim=None, value=None, limit=2000):
    m = ctx.eng.meta(kpi)
    if grain not in m["grains"]: raise ValueError(f"{kpi} supports grains {m['grains']}")
    df = ctx.eng.df(kpi, grain, where=where_for(ctx, kpi, dim, value)); df["period_start"] = pd.to_datetime(df.period_start)
    if start: df = df[df.period_start >= pd.Timestamp(start)]
    if end: df = df[df.period_start <= pd.Timestamp(end)]
    return df.tail(limit), ctx.eng.query(kpi, grain)


# ---------------- anomalies (on demand, same detectors as Phase 5) ----------------
def anomalies(ctx, kpi, dim=None, value=None, start=None, end=None):
    key = (kpi, dim, value)
    if key not in ctx._anom:
        m = ctx.eng.meta(kpi)
        if "day" not in m["grains"]: raise ValueError(f"anomaly detection runs on daily series; {kpi} is {m['grains']} grain")
        op = ctx.art("anomaly_operating.json"); Tw, Tc = op["warning"], op["critical"]
        dates = ctx.con.execute("SELECT date_id, is_holiday_period FROM dates ORDER BY 1").df(); idx = pd.to_datetime(dates.date_id); hol = dates.is_holiday_period.values
        d = ctx.eng.df(kpi, "day", where=where_for(ctx, kpi, dim, value)); s = d.set_index(pd.to_datetime(d.period_start)).value.reindex(idx)
        s = s.fillna(0) if m["additivity"] in ("additive", "distinct") else s.ffill(); sc = 100 if m["unit"] == "pct" else 1; raw = s.values
        x = np.log1p(sc * raw); r, _ = A.dow_adjust(x); Z = {}
        for nm, f in A.DET.items(): z = f(r).copy(); z[:A.START_EVAL] = np.nan; Z[nm] = np.where(hol, 0.0, z)
        u = A.unified(Z); flag = A.policy_flags(u, Tw, Tc); wk = np.nanmean(np.column_stack([pd.Series(raw).shift(7 * k).values for k in range(1, 9)]), axis=1); ev = []
        for c0, c1 in A.clusters(flag):
            peak = float(np.nanmax(u[c0:c1 + 1])); exp_, act = float(np.nanmean(wk[c0:c1 + 1])), float(raw[c0:c1 + 1].mean())
            ev.append(dict(start=str(idx[c0].date()), end=str(idx[c1].date()), expected=exp_ * sc, actual=act * sc, deviation_pct=(act / exp_ - 1) * 100 if exp_ else float("nan"),
                           severity="Critical" if peak >= Tc else "Warning", peak_score=peak))
        ctx._anom[key] = ev
    ev = ctx._anom[key]
    if start: ev = [e for e in ev if e["end"] >= start]
    if end: ev = [e for e in ev if e["start"] <= end]
    return ev


# ---------------- root cause ----------------
def root_cause(ctx, kpi, grain, base, cur, dims=None, top=3, with_evidence=True):
    m = ctx.eng.meta(kpi); dims = [d for d in (dims or DIMS) if d in m["dimensions"] and d in DIMS]
    if grain not in m["grains"]: raise ValueError(f"{kpi} supports grains {m['grains']}")
    out = dict(kpi=kpi, grain=grain, base=base, cur=cur, dimensions=[]); best = None; V = None
    for dim in dims:
        d = ctx.rca.decompose(kpi, grain, base, cur, [dim]); V = d.attrs; rk = ctx.rca.rank(d); lens = (ctx.rca._len(grain, base), ctx.rca._len(grain, cur)); conc = ctx.rca.concentration(d)
        null = ctx.rca.null_concentration(kpi, grain, [dim], *lens, n=60) if with_evidence else np.array([np.nan]); q95 = float(np.nanquantile(null, .95)); pval = float((np.sum(null >= conc) + 1) / (len(null) + 1)) if with_evidence else None
        rows = []
        for r in rk.head(top).itertuples():
            row = dict(slice=str(getattr(r, dim)), contribution=float(r.contribution), contribution_rel_pct=float(r.contribution_rel_pct), share_of_change=None if r.share_of_change != r.share_of_change else float(r.share_of_change),
                       rate_effect=None if V["ratio"] is False else float(r.rate_effect), mix_effect=None if V["ratio"] is False else float(r.mix_effect), base_value=float(r.base_value), cur_value=float(r.cur_value))
            rows.append(row)
        out["dimensions"].append(dict(dimension=dim, concentration=conc, null_q95=q95, p_empirical=pval, concentrated=bool(conc > q95) if with_evidence else None, top=rows))
        if rows and (best is None or abs(rows[0]["contribution_rel_pct"]) > abs(best[2]["contribution_rel_pct"])): best = (dim, rows[0]["slice"], rows[0])
    out["total"] = dict(base_value=float(V["V0"]), cur_value=float(V["V1"]), change=float(V["delta"]), change_pct=float((V["V1"] / V["V0"] - 1) * 100) if V["V0"] else None, ratio_kpi=bool(V["ratio"]))
    if best and with_evidence:
        dim, sl, row = best; obs, p2, _ = ctx.rca.placebo_pvalue(kpi, grain, [dim], (sl,), base, cur, n=60)
        ev = dict(top_slice=f"{dim}={sl}", tier2_placebo_p=p2, tier2_slice_log_change=float(obs))
        if m["dimensions"] and (row["share_of_change"] or 0) >= .25 and len(known_values(ctx, kpi, dim)) > 1:
            try: dd = ctx.rca.did(kpi, grain, [dim], lambda f, s=sl, dm=dim: f[dm] == s, base, cur); ev.update(tier3_did_ratio=dd["ratio_effect"], tier3_placebo_p=dd["p_placebo"], tier3_n_placebo_distinct=dd["n_placebo_distinct"])
            except Exception as ex: ev["tier3_error"] = str(ex)[:80]
        out["evidence"] = ev
    return out


# ---------------- forecast ----------------
def forecast(ctx, metric, horizon=28):
    if metric not in FORECAST_METRICS: raise KeyError(metric)
    nx = ctx.art("forecast_next28.csv"); summ = ctx.art("forecast_summary.csv"); sel = ctx.art("forecast_selected.json"); nx = nx[nx.series == metric].copy(); nx["date"] = pd.to_datetime(nx.date)
    if nx.empty: raise KeyError(metric)
    nx = nx.head(horizon); model = sel["selected"][metric]; srow = summ[(summ.series == metric) & (summ.model == model)].iloc[0]
    return dict(metric=metric, model=model, points=nx[["date", "forecast", "lo80", "hi80"]].to_dict("records"), total=float(nx.forecast.sum()), mean_daily=float(nx.forecast.mean()),
                cv=dict(mae_heldout=float(srow.mae_heldout), mape_heldout=float(srow.mape_heldout), total28_ape_heldout=float(srow.total28_ape_heldout), skill_vs_snaive=float(srow.skill_vs_snaive_heldout),
                        interval80_coverage=float(sel["interval80_coverage"][metric])))


# ---------------- experiments ----------------
def experiments(ctx):
    r = ctx.art("experiment_results.csv"); return r
