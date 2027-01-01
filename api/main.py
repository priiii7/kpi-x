"""KPI-X API.  Run:  uvicorn api.main:app --port 8000   (docs at /docs).  All data access is read-only and goes through the SQL guard."""
import os, sys, math, json
import numpy as np, pandas as pd
from fastapi import FastAPI, HTTPException, Query, Depends
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from api import services as S, schemas as M
from api.assistant import pipeline
from api.assistant.llm import AnthropicLLM, NoLLM

app = FastAPI(title="KPI-X: Explainable KPI Intelligence API", version="1.0",
              description="What happened, why, what next, what to do. Numbers come from SQL/statistics/ML; the optional LLM only rewrites verified answers.")
TIERS = {"T1": "contribution: exact arithmetic on how much of the change each slice carries; says nothing about cause",
         "T2": "corroboration: the slice's own change compared with placebo windows from event-free history",
         "T3": "quasi-causal: difference-in-differences vs unaffected slices with a placebo-in-time distribution; assumes parallel trends; not proof"}


def ctx(): return S.get_context()
def clean(x):
    if isinstance(x, float) and (math.isnan(x) or math.isinf(x)): return None
    return x
def nz(d): return {k: clean(v) for k, v in d.items()}


def meta_or_404(c, name):
    try: return c.eng.meta(name)
    except KeyError: raise HTTPException(404, f"unknown KPI '{name}'")


@app.get("/health")
def health(c=Depends(ctx)):
    llm = AnthropicLLM(); return dict(status="ok", data_through=str(c.as_of.date()), kpis=len(c.eng.names()), database="read-only, external access disabled", llm_available=llm.available)


@app.get("/kpis", response_model=list[M.KPISummary])
def kpis(category: str | None = Query(None, pattern="^(headline|component)$"), c=Depends(ctx)): return S.kpi_list(c, category)


@app.get("/kpi/{name}", response_model=M.KPIDetail)
def kpi(name: str, c=Depends(ctx)):
    m = meta_or_404(c, name); d = S.kpi_detail(c, name)
    return M.KPIDetail(name=name, display_name=m["display_name"], business_meaning=m["business_meaning"], formula=m["formula_text"], unit=m["unit"], grain=d["grain"], dimensions=m["dimensions"], interpretation=m["interpretation"],
                       caveats=m["caveats"] or "", direction=m["direction"], latest_period=d["latest_period"], latest_value=d["latest_value"], previous_value=d["previous_value"], yoy_value=d["yoy_value"],
                       health=None if not d["health"] else M.HealthInfo(status=d["health"]["status"], score=d["health"]["score"], month=d["health"]["month"], main_drivers=str(d["health"]["drivers"]), explanation=d["health"]["explanation"]), sql=d["sql"])


@app.get("/kpi/{name}/trend", response_model=M.TrendResponse)
def trend(name: str, grain: str = Query("month", pattern="^(day|month)$"), start: str | None = None, end: str | None = None, dim: str | None = None, value: str | None = None,
          limit: int = Query(1000, ge=1, le=5000), c=Depends(ctx)):
    meta_or_404(c, name)
    try: df, sql = S.trend(c, name, grain, start, end, dim, value, limit)
    except ValueError as e: raise HTTPException(422, str(e))
    pts = [M.TrendPoint(period_start=str(r.period_start.date()), value=clean(r.value), numerator=clean(r.numerator), denominator=clean(r.denominator)) for r in df.itertuples()]
    return M.TrendResponse(kpi=name, grain=grain, slice=f"{dim}={value}" if dim else None, n_points=len(pts), points=pts, sql=sql)


@app.get("/kpi/{name}/anomalies", response_model=M.AnomalyResponse)
def anomalies(name: str, dim: str | None = None, value: str | None = None, start: str | None = None, end: str | None = None, c=Depends(ctx)):
    meta_or_404(c, name)
    try: ev = S.anomalies(c, name, dim, value, start, end)
    except ValueError as e: raise HTTPException(422, str(e))
    op = c.art("anomaly_operating.json")
    return M.AnomalyResponse(kpi=name, slice=f"{dim}={value}" if dim else None, policy=op["rule"], thresholds=dict(warning=op["warning"], critical=op["critical"]), events=[M.AnomalyEvent(**nz(e)) for e in ev])


@app.get("/kpi/{name}/root-cause", response_model=M.RCAResponse)
def root_cause(name: str, base_start: str, base_end: str, cur_start: str, cur_end: str, grain: str | None = Query(None, pattern="^(day|month)$"), dims: str | None = None,
               top: int = Query(3, ge=1, le=10), evidence: bool = True, c=Depends(ctx)):
    m = meta_or_404(c, name); grain = grain or ("month" if "month" in m["grains"] else "day")
    try:
        mk = (lambda a, b: (pd.Timestamp(a).to_period("M").start_time, pd.Timestamp(b).to_period("M").start_time)) if grain == "month" else (lambda a, b: (pd.Timestamp(a), pd.Timestamp(b)))
        base, cur = mk(base_start, base_end), mk(cur_start, cur_end)
        if base[1] >= cur[0]: raise ValueError("the baseline window must end before the current window starts")
        r = S.root_cause(c, name, grain, base, cur, dims=[d for d in (dims or "").split(",") if d] or None, top=top, with_evidence=evidence)
    except ValueError as e: raise HTTPException(422, str(e))
    r["base"] = [str(x.date()) for x in base]; r["cur"] = [str(x.date()) for x in cur]
    r["dimensions"] = [dict(x, top=[nz(t) for t in x["top"]], concentration=clean(x["concentration"]), null_q95=clean(x["null_q95"]), p_empirical=clean(x["p_empirical"])) for x in r["dimensions"]]
    return M.RCAResponse(kpi=name, grain=grain, base=r["base"], cur=r["cur"], total=nz(r["total"]), dimensions=r["dimensions"], evidence=r.get("evidence"), tiers=TIERS)


@app.get("/forecast/{metric}", response_model=M.ForecastResponse)
def forecast(metric: str, horizon: int = Query(28, ge=1, le=28), c=Depends(ctx)):
    try: f = S.forecast(c, metric, horizon)
    except KeyError: raise HTTPException(404, f"no validated forecast for '{metric}'; available: {sorted(S.FORECAST_METRICS)}")
    pts = [M.ForecastPoint(date=str(pd.Timestamp(p["date"]).date()), forecast=p["forecast"], lo80=p["lo80"], hi80=p["hi80"]) for p in f["points"]]
    return M.ForecastResponse(metric=metric, model=f["model"], horizon_days=len(pts), total=float(sum(p.forecast for p in pts)), mean_daily=float(np.mean([p.forecast for p in pts])), points=pts, validation=f["cv"],
                              caveats=["80% intervals under-cover in validation: treat as optimistic", "forecasts cannot anticipate incidents, pricing or channel changes", "the 28-day total error is the realistic accuracy scale"])


@app.get("/experiments", response_model=list[M.ExperimentSummary])
def experiments(c=Depends(ctx)):
    r = S.experiments(c); return [M.ExperimentSummary(experiment_id=int(x.experiment_id), name=x["name"], metric=x.metric, n_control=int(x.n_control), n_treatment=int(x.n_treatment), rate_control=float(x.rate_control), rate_treatment=float(x.rate_treatment),
                                                      abs_lift=float(x.abs_lift), ci_low=float(x.ci_low), ci_high=float(x.ci_high), p_value=float(x.p_value), srm_flag=bool(x.srm_flag), decision=x.decision, reason=x.reason) for _, x in r.iterrows()]


@app.get("/experiments/{experiment_id}", response_model=M.ExperimentSummary)
def experiment(experiment_id: int, c=Depends(ctx)):
    for e in experiments(c):
        if e.experiment_id == experiment_id: return e
    raise HTTPException(404, f"unknown experiment {experiment_id}")


@app.post("/experiments/analyze", response_model=M.AnalyzeResponse)
def analyze(req: M.AnalyzeRequest):
    r = S.X.analyze_counts(req.control_conversions, req.control_users, req.treatment_conversions, req.treatment_users, alpha=req.alpha, power=req.power, delta=req.practical_threshold, planned_split=req.planned_split)
    tsm = r.pop("type_sm_at_observed", None); r.pop("type_sm_at_delta", None); r = {k: (clean(float(v)) if isinstance(v, (float, np.floating)) else (bool(v) if isinstance(v, (bool, np.bool_)) else v)) for k, v in r.items()}
    if tsm: r["type_s_m_at_observed"] = {k: clean(float(v)) for k, v in tsm.items()}
    notes = ["shipping needs the interval's lower bound to clear the practical threshold, never p < alpha alone"]
    if req.practical_threshold is None: return M.AnalyzeResponse(analysis=r, decision=None, reason=None, notes=notes + ["no practical_threshold given: no ship recommendation produced"])
    dec, why = S.X.decide(S.X.analyze_counts(req.control_conversions, req.control_users, req.treatment_conversions, req.treatment_users, alpha=req.alpha, power=req.power, delta=req.practical_threshold, planned_split=req.planned_split), req.practical_threshold)
    return M.AnalyzeResponse(analysis=r, decision=dec, reason=why, notes=notes)


@app.get("/segments", response_model=M.SegmentsResponse)
def segments(c=Depends(ctx)):
    p, ov, meta = c.art("segmentation_profile.csv"), c.art("segmentation_risk_overlay.csv"), c.art("segmentation_meta.json")
    if p is None: raise HTTPException(503, "segmentation artifacts not generated: run src/segmentation.py")
    cols = ["segment", "n", "share_of_customers", "pct_paying", "share_of_revenue_365", "future_active", "payer_churn_90d", "free_conversion_90d"]
    return M.SegmentsResponse(snapshot=meta["snapshot"], k=meta["k"], segments=[nz(r) for r in p[cols].to_dict("records")], high_risk_overlay=nz(ov.iloc[0].to_dict()),
                              caveats=["segments describe who customers are, not what they will do", "'price-sensitive' cannot be validated from this data", "segment names come from a documented rule cascade"])


@app.get("/segments/customer/{customer_id}")
def customer_segment(customer_id: int, c=Depends(ctx)):
    path = os.path.join(S.ART, "customer_segments.parquet")
    if not os.path.exists(path): raise HTTPException(503, "customer_segments.parquet not generated: run src/segmentation.py")
    df = pd.read_parquet(path); r = df[df.customer_id == customer_id]
    if r.empty: raise HTTPException(404, "unknown customer or customer signed up after the snapshot")
    return dict(customer_id=customer_id, segment=r.segment.iloc[0], rfm_segment=r.rfm_segment.iloc[0])


@app.post("/ask", response_model=M.AskResponse)
def ask(req: M.AskRequest, c=Depends(ctx)):
    llm = AnthropicLLM() if req.use_llm else NoLLM()
    return pipeline.ask(c, req.question, use_llm=req.use_llm, llm=llm)


@app.get("/data-quality")
def data_quality():
    """Phase 4 data-quality summary: impact-weighted score (raw layer vs warehouse), gates, per-defect detection precision/recall, reconciliation."""
    art = os.path.join(os.path.dirname(__file__), "..", "data", "artifacts")
    try:
        score = json.load(open(os.path.join(art, "dq_score.json")))
        det = pd.read_csv(os.path.join(art, "dq_detection_eval.csv"))
        imp = pd.read_csv(os.path.join(art, "dq_impact_score.csv"))
    except FileNotFoundError:
        raise HTTPException(404, "data-quality artifacts not built; run: python src/dq_pipeline.py all")
    def scrub(o):
        if isinstance(o, dict): return {k: scrub(v) for k, v in o.items()}
        if isinstance(o, list): return [scrub(v) for v in o]
        return clean(o)
    return scrub(dict(score=score, detection=det.to_dict("records"), impact=imp.to_dict("records")))
