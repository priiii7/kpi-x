"""
Assistant tools: each takes a Parsed question and returns a ToolResult (evidence bundle + refs + assumptions). Tools call only the vetted
service layer, which runs engine-generated SQL through the guarded connection. Nothing here lets free text reach the database.
"""
from dataclasses import dataclass, field
import numpy as np, pandas as pd
from api import services as S
from api.assistant.evidence import Bundle
from api.assistant import nlu

BINOMIAL = {"conversion_rate", "paid_conversion_rate", "retention", "churn", "activation_rate", "feature_adoption"}
FORECAST_MAP = {"revenue": "revenue", "dau": "dau", "conversion_rate": "conversion"}


@dataclass
class ToolResult:
    bundle: Bundle
    refs: dict = field(default_factory=dict)
    assumptions: list = field(default_factory=list)
    sources: list = field(default_factory=list)
    clarification: dict | None = None
    info: dict = field(default_factory=dict)


def unit_of(ctx, kpi): return S.UNIT.get(ctx.eng.meta(kpi)["unit"], "plain")
def month_label(ts): return pd.Timestamp(ts).strftime("%B %Y")
def wilson(x, n, z=1.96):
    p = x / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d; h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d; return c - h, c + h


def need_kpi(P, why="which KPI"):
    return ToolResult(Bundle(), clarification=dict(reason=f"I need to know {why} you mean.", options=["revenue", "conversion rate", "churn", "retention", "CAC", "DAU", "MAU", "ARPU", "LTV"]))


# ---------------- KPI value ----------------
def kpi_value(ctx, P):
    if not P.kpi: return need_kpi(P)
    m = ctx.eng.meta(P.kpi); u = unit_of(ctx, P.kpi); b = Bundle(); refs = {}; assumptions = []
    if P.period:                                                         # value over the period named in the question
        grain = "month" if ("month" in m["grains"] and P.period["kind"] in ("month", "quarter")) else ("day" if "day" in m["grains"] else "month")
        df = ctx.eng.df(P.kpi, grain); df["period_start"] = pd.to_datetime(df.period_start); ratio = df.denominator.notna().any(); base = nlu.baseline_for(P.period)
        win = lambda x: ((x["start"].to_period("M").start_time, x["end"].to_period("M").start_time) if grain == "month" else (x["start"], x["end"]))
        def agg(x):
            a, n = ctx.rca.agg(df.assign(_all="x"), ["_all"], win(x), ratio, m); return (float(a.numerator.sum() / a.denominator.sum()) if ratio and a.denominator.sum() else float(a.numerator.sum())), n
        (v1, n1), (v0, n0) = agg(P.period), agg(base)
        if n1 == 0 or v1 != v1: return ToolResult(b, dict(unavailable=b.add("note", {}, dict(kind="unavailable", detail=f"{m['display_name']} has no final value for {P.period['label']}"), "engine")), assumptions=[P.period.get("assumed")] if P.period.get("assumed") else [])
        basis = "average per day" if (grain == "day" and m["additivity"] in ("additive", "distinct")) else "total" if m["additivity"] == "additive" else ""
        nums = dict(value=(v1, u), previous=(v0, u), change_pct=((v1 / v0 - 1) * 100 if v0 else None, "pct")); chg = nums["change_pct"][0] or 0
        refs["value"] = b.add("kpi_value", nums, dict(label=m["display_name"], period=P.period["label"], previous_period=base["label"], grain="period", basis=basis, direction="up" if chg > 0 else "down" if chg < 0 else "flat"), "kpi.kpi_values (engine SQL)")
        assumptions = [P.period["assumed"]] if P.period.get("assumed") else []
        return ToolResult(b, refs, assumptions=assumptions, sources=["kpi.kpi_values"], info=dict(sql=ctx.eng.query(P.kpi, grain)))
    d = S.kpi_detail(ctx, P.kpi)
    per = month_label(d["latest_period"]) if d["grain"] == "month" else d["latest_period"]
    nums = {"value": (d["latest_value"], u)}
    if d["previous_value"] is not None: nums["previous"] = (d["previous_value"], u); nums["change_pct"] = ((d["latest_value"] / d["previous_value"] - 1) * 100 if d["previous_value"] else None, "pct")
    chg = nums.get("change_pct", (0,))[0] or 0
    refs["value"] = b.add("kpi_value", nums, dict(label=m["display_name"], period=per, previous_period="the previous " + d["grain"], grain=d["grain"], basis="", direction="up" if chg > 0 else "down" if chg < 0 else "flat"), "kpi.kpi_values (engine SQL)")
    if d["yoy_value"]:
        yp = (d["latest_value"] / d["yoy_value"] - 1) * 100; refs["yoy"] = b.add("context", dict(yoy_value=(d["yoy_value"], u), yoy_pct=(yp, "pct")), dict(kind="yoy", direction="up" if yp > 0 else "down"), "kpi.kpi_values")
    if d["health"]: refs["health"] = b.add("health", {"score": (d["health"]["score"], "plain")}, dict(status=d["health"]["status"], month=d["health"]["month"], drivers=d["health"]["drivers"]), "artifacts/kpi_health_latest.csv")
    return ToolResult(b, refs, assumptions=[f"no period given: I used the latest {d['grain']} in the data ({per})"], sources=["kpi.kpi_values"], info=dict(sql=d["sql"]))


# ---------------- definition ----------------
def definition(ctx, P):
    if not P.kpi: return need_kpi(P, "which KPI to define")
    m = ctx.eng.meta(P.kpi); b = Bundle(); refs = dict(defn=b.add("definition", {}, dict(label=m["display_name"], meaning=m["business_meaning"], formula=m["formula_text"], interpretation=m["interpretation"],
                                                                                         caveats=m["caveats"] or "", direction=m["direction"].replace("_", " "), grains=", ".join(m["grains"]), dimensions=", ".join(m["dimensions"])), "kpi.kpi_metadata"))
    return ToolResult(b, refs, sources=["kpi.kpi_metadata"])


# ---------------- why did a KPI change ----------------
def incidents(events, gap_days=14):
    """Merge alert clusters closer than `gap_days` into incident windows; score = sum of the clusters' peak scores."""
    out = []
    for e in sorted(events, key=lambda x: x["start"]):
        s, t = pd.Timestamp(e["start"]), pd.Timestamp(e["end"])
        if out and (s - out[-1]["end"]).days <= gap_days: out[-1]["end"] = max(out[-1]["end"], t); out[-1]["score"] += e["peak_score"]; out[-1]["n"] += 1; out[-1]["dev"] += e["deviation_pct"]
        else: out.append(dict(start=s, end=t, score=e["peak_score"], n=1, dev=e["deviation_pct"], severity=e["severity"]))
    return out


def _windows(ctx, P, grain):
    per = P.period; notes = []
    if per is None:
        if "day" in ctx.eng.meta(P.kpi)["grains"]:
            ev = S.anomalies(ctx, P.kpi, *(P.dim_filter if P.dim_filter and P.dim_filter[0] in ctx.eng.meta(P.kpi)["dimensions"] else (None, None)))
            ev = [e for e in ev if e["end"] >= str((ctx.as_of - pd.Timedelta(days=400)).date())]
            if P.direction_hint: ev = [e for e in ev if (e["deviation_pct"] < 0) == (P.direction_hint == "down")]
            inc = incidents(ev)
            if inc:
                i = max(inc, key=lambda x: x["score"]); s, t = i["start"], i["end"]
                per = dict(label=f"{s.date()} to {t.date()}", start=s, end=t, kind="days", assumed=f"no period given: I analysed the strongest {'downward' if P.direction_hint == 'down' else 'upward' if P.direction_hint == 'up' else ''} incident the anomaly detector found for this KPI ({s.date()} to {t.date()}, {i['n']} merged alert{'s' if i['n'] > 1 else ''})".replace("  ", " "))
                return per, dict(label="the 28 days before", start=s - pd.Timedelta(days=28), end=s - pd.Timedelta(days=1), kind="days"), notes
        lm = nlu.last_complete_month(ctx.as_of); per = dict(label=lm.strftime("%B %Y"), start=lm.start_time.normalize(), end=lm.end_time.normalize(), kind="month", assumed=f"no period given and no matching incident found: I used {lm.strftime('%B %Y')}, the last complete month in the data")
    return per, nlu.baseline_for(per), notes


def why_change(ctx, P):
    if not P.kpi: return need_kpi(P)
    m = ctx.eng.meta(P.kpi); u = unit_of(ctx, P.kpi); per, base, _ = _windows(ctx, P, None); assumptions = [per["assumed"]] if per.get("assumed") else []
    grain = "month" if ("month" in m["grains"] and per["kind"] in ("month", "quarter")) else ("day" if "day" in m["grains"] else "month")
    if grain == "month": cur_w = (per["start"].to_period("M").start_time, per["end"].to_period("M").start_time); base_w = (base["start"].to_period("M").start_time, base["end"].to_period("M").start_time)
    else: cur_w = (per["start"], per["end"]); base_w = (base["start"], base["end"])
    tot = ctx.eng.df(P.kpi, grain, where=S.where_for(ctx, P.kpi, *P.dim_filter) if P.dim_filter and P.dim_filter[0] in m["dimensions"] else None); tot["period_start"] = pd.to_datetime(tot.period_start)
    have = lambda w: ((tot.period_start >= w[0]) & (tot.period_start <= w[1])).any()
    b = Bundle()
    if not (have(cur_w) and have(base_w)):
        last = tot.period_start.max(); ref = b.add("note", {}, dict(kind="unavailable", detail=f"{m['display_name']} is a cohort metric: values for {per['label']} are not final yet; the latest available period is {month_label(last) if grain == 'month' else str(last.date())}"), "engine")
        return ToolResult(b, dict(unavailable=ref), assumptions=assumptions, info=dict(intent="why_change"))
    where_note = None
    if P.dim_filter:
        d_, v_ = P.dim_filter
        if d_ in m["dimensions"]: where_note = f"{d_}={v_}"
    # whole-KPI change, or (if the question names a slice such as 'mobile') the change of that slice
    if P.dim_filter and P.dim_filter[0] in m["dimensions"]:
        d_, v_ = P.dim_filter
        obs, p2, _n = ctx.rca.placebo_pvalue(P.kpi, grain, [d_], (v_,), base_w, cur_w, n=60)
        v0 = tot[(tot.period_start >= base_w[0]) & (tot.period_start <= base_w[1])]; v1 = tot[(tot.period_start >= cur_w[0]) & (tot.period_start <= cur_w[1])]
        agg = lambda x: (x.numerator.sum() / x.denominator.sum()) if x.denominator.notna().any() and x.denominator.sum() else (x.numerator.sum() / max(x.period_start.nunique(), 1))
        V0, V1 = float(agg(v0)), float(agg(v1))
        rc = dict(total=dict(base_value=V0, cur_value=V1, change=V1 - V0, change_pct=(V1 / V0 - 1) * 100 if V0 else None, ratio_kpi=bool(tot.denominator.notna().any())), dimensions=[],
                  evidence=dict(top_slice=f"{d_}={v_}", tier2_placebo_p=p2, tier2_slice_log_change=float(obs)))
        try:
            dd = ctx.rca.did(P.kpi, grain, [d_], lambda f, v=v_, dm=d_: f[dm] == v, base_w, cur_w); rc["evidence"].update(tier3_did_ratio=dd["ratio_effect"], tier3_placebo_p=dd["p_placebo"])
        except Exception: pass
    else:
        rc = S.root_cause(ctx, P.kpi, grain, base_w, cur_w, top=2)
    T = rc["total"]; refs = {}; chg = T["change_pct"] or 0; direction = "up" if chg > 0.05 else "down" if chg < -0.05 else "flat"
    nums = dict(v0=(T["base_value"], u), v1=(T["cur_value"], u), change_pct=(chg, "pct"))
    nums["periods_cur"] = (float((cur_w[1] - cur_w[0]).days + 1) if grain == "day" else float(len(pd.date_range(cur_w[0], cur_w[1], freq="MS"))), "count")
    refs["change"] = b.add("metric_change", nums, dict(label=m["display_name"] + (f" ({where_note})" if where_note else ""), period_cur=per["label"], period_base=base["label"], direction=direction,
                                                      grain=grain), "kpi.kpi_values (engine SQL) via RCA")
    if P.direction_hint and direction not in ("flat", P.direction_hint):
        refs["premise"] = b.add("context", {}, dict(kind="premise_mismatch", asked=P.direction_hint, actual=direction), "comparison of the two periods")
    # contributions
    cands = []
    for dd in rc["dimensions"]:
        for r in dd["top"][:1]:
            cands.append((abs(r["contribution_rel_pct"]), dd, r))
    cands.sort(key=lambda x: -x[0]); refs["contrib"] = []
    for _, dd, r in cands[:3]:
        n = dict(contribution_pp=(r["contribution_rel_pct"], "pp"))
        if r["share_of_change"] is not None: n["share_of_change_pct"] = (r["share_of_change"] * 100, "pct")
        if T["ratio_kpi"] and r["rate_effect"] is not None and T["base_value"]: n["rate_pp"] = (r["rate_effect"] / abs(T["base_value"]) * 100, "pp"); n["mix_pp"] = (r["mix_effect"] / abs(T["base_value"]) * 100, "pp")
        refs["contrib"].append(b.add("contribution", n, dict(dimension=dd["dimension"], slice=r["slice"], tier="T1", direction="down" if r["contribution_rel_pct"] < 0 else "up", concentrated=str(dd["concentrated"])), "RCA decomposition"))
    if cands:
        top_dd = cands[0][1]; refs["conc"] = b.add("concentration", dict(concentration_pct=(top_dd["concentration"] * 100, "pct"), null_q95_pct=(top_dd["null_q95"] * 100, "pct"), null_pctile=(95, "count"), p=(top_dd["p_empirical"], "p")),
                                                   dict(dimension=top_dd["dimension"], verdict="concentrated" if top_dd["concentrated"] else "diffuse"), "RCA null calibration (placebo windows)")
    ev = rc.get("evidence")
    if ev:
        refs["t2"] = b.add("context", dict(placebo_p=(ev["tier2_placebo_p"], "p"), slice_change_pct=((np.exp(ev["tier2_slice_log_change"]) - 1) * 100, "pct")), dict(kind="tier2", slice=ev["top_slice"], tier="T2"), "placebo windows")
        if "tier3_did_ratio" in ev: refs["t3"] = b.add("context", dict(did_ratio=(ev["tier3_did_ratio"], "x"), placebo_p=(ev["tier3_placebo_p"], "p")), dict(kind="tier3", slice=ev["top_slice"], tier="T3"), "difference-in-differences with placebo-in-time")
    # context: calendar + YoY + detector
    hc, hb = ctx.holiday_days(cur_w[0], per["end"]), ctx.holiday_days(base_w[0], base["end"]); ndays = (per["end"] - per["start"]).days + 1
    if hc or hb: refs["holiday"] = b.add("context", dict(holiday_days_cur=(hc, "count"), holiday_days_base=(hb, "count"), days_in_period=(ndays, "count")), dict(kind="calendar", detail="year-end slowdown (Dec 20 - Jan 2) is a known, expected dip"), "dates table")
    try:
        py = tot[(tot.period_start >= cur_w[0] - pd.DateOffset(years=1)) & (tot.period_start <= cur_w[1] - pd.DateOffset(years=1))]
        if grain == "month" and len(py) == len(pd.date_range(cur_w[0], cur_w[1], freq="MS")) and not P.dim_filter:
            vy = float((py.numerator.sum() / py.denominator.sum()) if py.denominator.notna().any() else py.numerator.sum() / len(py)); refs["yoy"] = b.add("context", dict(yoy_pct=((T["cur_value"] / vy - 1) * 100, "pct")), dict(kind="yoy", direction="up" if T["cur_value"] > vy else "down", period=(month_label(cur_w[0] - pd.DateOffset(years=1)) if cur_w[0] == cur_w[1] else f"{month_label(cur_w[0] - pd.DateOffset(years=1))} to {month_label(cur_w[1] - pd.DateOffset(years=1))}")), "kpi.kpi_values")
    except Exception: pass
    if "day" in m["grains"] and not P.dim_filter:
        try:
            evs = [e for e in S.anomalies(ctx, P.kpi) if e["end"] >= str(per["start"].date()) and e["start"] <= str(per["end"].date())][:2]
            refs["anoms"] = [b.add("anomaly", dict(deviation_pct=(e["deviation_pct"], "pct"), peak=(e["peak_score"], "plain")), dict(severity=e["severity"], start=e["start"], end=e["end"], direction="down" if e["deviation_pct"] < 0 else "up"), "anomaly detector") for e in evs]
        except Exception: refs["anoms"] = []
    return ToolResult(b, refs, assumptions=assumptions, sources=["kpi.kpi_values", "RCA decomposition", "placebo windows"], info=dict(grain=grain, windows=dict(base=[str(x) for x in base_w], cur=[str(x) for x in cur_w])))


# ---------------- segment comparison ----------------
def segment_compare(ctx, P):
    if not P.kpi: return need_kpi(P)
    m = ctx.eng.meta(P.kpi); dim = P.dimension or "segment"; b = Bundle(); assumptions = []
    if dim not in m["dimensions"]: return ToolResult(b, dict(note=b.add("note", {}, dict(kind="unsupported_dimension", detail=f"{m['display_name']} cannot be sliced by {dim}; available: {', '.join(m['dimensions'])}"), "kpi.kpi_metadata")))
    grain = "month" if "month" in m["grains"] else "day"; df = ctx.eng.df(P.kpi, grain, [dim]); df["period_start"] = pd.to_datetime(df.period_start); tot = ctx.eng.df(P.kpi, grain); tot["period_start"] = pd.to_datetime(tot.period_start)
    if P.period and grain == "month":
        lo, hi = P.period["start"].to_period("M").start_time, P.period["end"].to_period("M").start_time; label = P.period["label"]
    elif grain == "month":
        last = tot.dropna(subset=["value"]).period_start.max(); lo = last - pd.DateOffset(months=2); hi = last; label = f"{month_label(lo)} to {month_label(hi)}"; assumptions.append(f"no period given: I pooled the last three available months ({label})")
    else:
        hi = ctx.as_of; lo = hi - pd.Timedelta(days=89); label = f"{lo.date()} to {hi.date()}"; assumptions.append(f"no period given: I used the last 90 days ({label})")
    w = df[(df.period_start >= lo) & (df.period_start <= hi)]; add = m["additivity"] == "additive"; ratio = df.denominator.notna().any(); rows = []
    for sl, g in w.groupby(dim):
        n, dn = g.numerator.sum(), g.denominator.sum() if ratio else np.nan
        if ratio and (dn < m["min_denominator"]): continue
        val = n / dn if ratio else (n / g.period_start.nunique() if add or m["additivity"] == "distinct" else n)
        row = dict(slice=str(sl), value=float(val), n=float(dn) if ratio else np.nan)
        if P.kpi in BINOMIAL and ratio and 0 <= n <= dn: row["ci"] = wilson(n, dn)
        rows.append(row)
    if not rows: return ToolResult(b, dict(note=b.add("note", {}, dict(kind="no_data", detail="no slice has enough data in that period"), "engine")))
    sup = P.superlative; hib = m["direction"] == "higher_is_better"
    desc = {"high": True, "low": False, "best": hib, "worst": not hib, None: True}[sup]; rows.sort(key=lambda r: -r["value"] if desc else r["value"]); refs = dict(items=[])
    t = (w.numerator.sum() / w.denominator.sum()) if ratio else None
    refs["period"] = b.add("context", dict(ci_level=(95, "pct")), dict(kind="period", detail=label, dimension=dim, kpi=m["display_name"], order="highest first" if desc else "lowest first"), "kpi.kpi_values")
    for i, r in enumerate(rows[:3]):
        n_ = dict(value=(r["value"], unit_of(ctx, P.kpi)), rank=(i + 1, "count"))
        if r["n"] == r["n"]: n_["n_denominator"] = (r["n"], "count")
        if "ci" in r: n_["ci_low"] = (r["ci"][0], "ratio"); n_["ci_high"] = (r["ci"][1], "ratio")
        refs["items"].append(b.add("ranking", n_, dict(dimension=dim, slice=r["slice"], rank=str(i + 1)), "kpi.kpi_values (engine SQL)"))
    if len(rows) >= 2 and "ci" in rows[0] and "ci" in rows[1]:
        sep = (rows[0]["ci"][0] > rows[1]["ci"][1]) if desc else (rows[0]["ci"][1] < rows[1]["ci"][0]); refs["sep"] = b.add("context", {}, dict(kind="ci_separation", separated=str(bool(sep))), "Wilson 95% intervals")
    refs["n_slices"] = b.add("context", dict(n_slices=(len(rows), "count")), dict(kind="n_slices"), "kpi.kpi_values")
    return ToolResult(b, refs, assumptions=assumptions, sources=["kpi.kpi_values"], info=dict(grain=grain))


# ---------------- forecast ----------------
def forecast(ctx, P):
    if not P.kpi: P.kpi = None
    b = Bundle()
    if P.kpi is None: return ToolResult(b, clarification=dict(reason="Which metric should I forecast?", options=["revenue", "DAU", "conversion rate"]))
    if P.kpi not in FORECAST_MAP:
        return ToolResult(b, dict(note=b.add("note", {}, dict(kind="unsupported_forecast", detail=f"I only have validated forecasts for revenue, DAU and conversion rate, not {ctx.eng.meta(P.kpi)['display_name']}"), "forecast module")))
    f = S.forecast(ctx, FORECAST_MAP[P.kpi]); cv = f["cv"]; pts = f["points"]; u = "usd" if P.kpi == "revenue" else "count" if P.kpi == "dau" else "ratio"; refs = {}
    refs["fc"] = b.add("forecast", dict(total=(f["total"], u), mean_daily=(f["mean_daily"], u), horizon_days=(len(pts), "count")), dict(label=ctx.eng.meta(P.kpi)["display_name"], model=f["model"], start=str(pd.Timestamp(pts[0]["date"]).date()), end=str(pd.Timestamp(pts[-1]["date"]).date()),
                                                                                                                                  kind="revenue_total" if P.kpi == "revenue" else "daily_mean"), "artifacts/forecast_next28.csv")
    refs["acc"] = b.add("context", dict(total28_ape_pct=(cv["total28_ape_heldout"], "pct"), mape_pct=(cv["mape_heldout"], "pct"), coverage_pct=(cv["interval80_coverage"] * 100, "pct"), nominal_pct=(80, "pct"), skill=(cv["skill_vs_snaive"] * 100, "pct")),
                        dict(kind="forecast_accuracy", model=f["model"]), "walk-forward validation (held-out folds)")
    return ToolResult(b, refs, assumptions=[], sources=["forecast_next28.csv", "forecast_summary.csv"], info=dict(metric=FORECAST_MAP[P.kpi]))


# ---------------- experiment ----------------
def experiment(ctx, P):
    ex = S.experiments(ctx); b = Bundle()
    if P.clarification: return ToolResult(b, clarification=P.clarification)
    r = ex[ex.experiment_id == P.experiment_id]
    if r.empty: return ToolResult(b, clarification=dict(reason=f"There is no experiment {P.experiment_id}.", options=[f"E{int(x.experiment_id)}: {x['name']}" for _, x in ex.iterrows()]))
    r = r.iloc[0]; delta = X_DELTA(r.metric)
    nums = dict(n_control=(r.n_control, "count"), n_treatment=(r.n_treatment, "count"), rate_control=(r.rate_control, "ratio"), rate_treatment=(r.rate_treatment, "ratio"), lift_pp=(r.abs_lift * 100, "pp"), ci_low_pp=(r.ci_low * 100, "pp"),
                ci_high_pp=(r.ci_high * 100, "pp"), p_value=(r.p_value, "p"), srm_p=(r.srm_p, "p"), srm_threshold=(0.001, "p"), p_floor=(0.001, "p"), mde_pp=(r.mde_80 * 100, "pp"), power_at_delta_pct=(r.power_at_delta * 100, "pct"), delta_pp=(delta * 100, "pp"), ci_level=(95, "pct"))
    if r.metric == "paid_conversion_30d" and r.rev_per_user_diff == r.rev_per_user_diff: nums.update(rev_diff=(r.rev_per_user_diff, "usd"), rev_ci_low=(r.rev_ci_low, "usd"), rev_ci_high=(r.rev_ci_high, "usd"))
    refs = dict(exp=b.add("experiment", nums, dict(name=r["name"], experiment=f"E{int(r.experiment_id)}", metric=r.metric.replace("_", " "), decision=r.decision, tier="experiment" if not r.srm_flag else "invalid", srm=str(bool(r.srm_flag))), "artifacts/experiment_results.csv"))
    return ToolResult(b, refs, assumptions=[f"the practical threshold ({delta * 100:.1f}pp) is an assumption, not derived from unit economics"], sources=["experiment_results.csv"], info=dict(decision=r.decision))


def X_DELTA(metric): return S.X.DELTA[metric]


# ---------------- anomalies ----------------
def anomaly(ctx, P):
    if not P.kpi: return need_kpi(P)
    b = Bundle(); m = ctx.eng.meta(P.kpi)
    if "day" not in m["grains"]: return ToolResult(b, dict(note=b.add("note", {}, dict(kind="unsupported_anomaly", detail=f"anomaly detection runs on daily series; {m['display_name']} is monthly"), "kpi.kpi_metadata")))
    dim, val = P.dim_filter if P.dim_filter and P.dim_filter[0] in m["dimensions"] else (None, None)
    start = str(P.period["start"].date()) if P.period else str((ctx.as_of - pd.Timedelta(days=180)).date()); end = str(P.period["end"].date()) if P.period else None
    evs = S.anomalies(ctx, P.kpi, dim, val, start, end); refs = dict(events=[]); assumptions = [] if P.period else [f"no period given: I looked at the last 180 days of data (from {start})"]
    refs["scope"] = b.add("context", dict(n_events=(len(evs), "count")), dict(kind="anomaly_scope", kpi=m["display_name"] + (f" ({dim}={val})" if dim else ""), since=start), "anomaly detector (Phase 5 operating point)")
    for e in sorted(evs, key=lambda x: -x["peak_score"])[:3]:
        refs["events"].append(b.add("anomaly", dict(expected=(e["expected"], unit_of(ctx, P.kpi)), actual=(e["actual"], unit_of(ctx, P.kpi)), deviation_pct=(e["deviation_pct"], "pct"), peak=(e["peak_score"], "plain")),
                                    dict(severity=e["severity"], start=e["start"], end=e["end"], direction="down" if e["deviation_pct"] < 0 else "up"), "anomaly detector"))
    return ToolResult(b, refs, assumptions=assumptions, sources=["anomaly detector"])


# ---------------- priority ----------------
def priority(ctx, P):
    h = ctx.art("kpi_health_latest.csv"); b = Bundle(); refs = dict(items=[])
    if h is None: return ToolResult(b, dict(note=b.add("note", {}, dict(kind="no_health", detail="health scores are not available"), "artifacts")))
    for _, r in h.sort_values("health").head(3).iterrows():
        refs["items"].append(b.add("health", dict(score=(r.health, "plain"), b_score=(r.B, "plain")), dict(label=ctx.eng.meta(r.kpi)["display_name"], status=r.status, month=month_label(r.month), drivers=str(r.main_drivers)), "artifacts/kpi_health_latest.csv"))
    return ToolResult(b, refs, sources=["kpi_health_latest.csv"])


TOOLS = dict(kpi_value=kpi_value, definition=definition, why_change=why_change, segment_compare=segment_compare, forecast=forecast, experiment_decision=experiment, anomaly=anomaly, priority=priority)
