#!/usr/bin/env python3
"""
Phase 8d -- KPI dependency graph:  Traffic -> Signup -> Activation -> Retention -> Engagement -> Conversion -> Revenue -> LTV.

Every edge carries an EVIDENCE TYPE, because "A depends on B", "A correlates with B" and "A causes B" are different claims:
  identity      exact algebra (e.g. signups = visits x conversion). Verified numerically. Says nothing about whether changing one factor
                leaves the others unchanged (they usually move together: see the A3 propagation check).
  experiment    effect supported by randomised experiments (instrumental-variable estimate: treatment -> activation -> paid conversion),
                valid under the exclusion restriction that the treatment affects the outcome only through the mediator.
  observational weekly association (log changes, pre-specified lag, block-bootstrap CI). A pattern, not a mechanism.
  hypothesised  plausible product logic with no evidence in this dataset.
`impact()` propagates a change downstream ONLY along identity edges (and says what it assumes). It is a what-if tool, not a forecast.
  python src/dependency_graph.py
"""
import os, sys, json
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from kpi_engine import KPIEngine, ROOT
ART = os.path.join(ROOT, "data", "artifacts")
PAID = "channel IN ('paid_search','paid_social','email','partnerships')"

NODES = {  # kpi: (stage, label)
    "visits": (0, "Traffic"), "marketing_spend": (0, "Marketing spend"), "conversion_rate": (1, "Visit->signup conv."), "customer_acquisition": (1, "Signups"),
    "activation_rate": (2, "Activation"), "retention": (3, "D30 retention"), "feature_adoption": (4, "Feature adoption"), "mau": (4, "MAU"),
    "paid_conversion_rate": (3, "Signup->paid conv."), "churn": (5, "Logo churn"), "mrr_churn": (5, "MRR churn"), "arpu": (6, "ARPU"), "revenue": (6, "Revenue"),
    "gross_margin": (6, "Gross margin"), "ltv": (7, "LTV"), "cac": (7, "CAC"), "marketing_roi": (7, "Marketing ROI")}
EDGES = [  # parent, child, type, formula/rationale
    ("visits", "customer_acquisition", "identity", "signups = visits x conversion_rate"), ("conversion_rate", "customer_acquisition", "identity", "signups = visits x conversion_rate"),
    ("customer_acquisition", "paid_conversion_rate", "identity", "new payers = signups x paid_conversion_rate (same signup cohort)"),
    ("revenue", "arpu", "identity", "ARPU = revenue / MAU"), ("mau", "arpu", "identity", "ARPU = revenue / MAU"),
    ("marketing_spend", "cac", "identity", "CAC = spend / new paying customers (paid channels)"), ("marketing_spend", "marketing_roi", "identity", "ROI = (90d cohort revenue - spend) / spend"),
    ("churn", "ltv", "identity", "LTV = avg MRR x gross margin / churn"), ("gross_margin", "ltv", "identity", "LTV = avg MRR x gross margin / churn"),
    ("activation_rate", "paid_conversion_rate", "experiment", "randomised activation experiments (E1, E4, E6) as instruments"),
    ("marketing_spend", "visits", "observational", "paid clicks are bought: spend moves paid visits (weekly log changes)"),
    ("activation_rate", "retention", "observational", "same-signup-cohort association; engaged users do both (confounded by engagement)"),
    ("visits", "conversion_rate", "observational", "traffic-mix effect: low-intent traffic dilutes blended conversion"),
    ("retention", "churn", "hypothesised", "early engagement should predict later subscription survival (not testable here: cohorts differ)"),
    ("feature_adoption", "retention", "hypothesised", "adoption and retention share a hidden cause (engagement): see feature_impact.py for the causal estimate"),
    ("paid_conversion_rate", "revenue", "hypothesised", "more payers -> more revenue, with a lag and plan-mix dependence"),
    ("churn", "revenue", "hypothesised", "lost subscriptions reduce recurring revenue (MRR churn is the dollar-weighted version)"),
    ("mrr_churn", "revenue", "hypothesised", "lost MRR reduces recurring revenue")]


# ---------------- identity verification ----------------
def verify_identities(eng):
    g = lambda k, gr, **kw: eng.df(k, gr, **kw).set_index("period_start")
    rel = lambda a, b: float(((a - b).abs() / b.abs().clip(lower=1e-12)).dropna().max())
    out = {}
    v, c, s = g("visits", "day").value, g("conversion_rate", "day").value, g("customer_acquisition", "day").value; out["signups = visits x conversion_rate (daily)"] = rel(v * c, s.reindex(v.index))
    pc, sg = eng.df("paid_conversion_rate", "day").set_index("period_start"), g("customer_acquisition", "day").value
    out["payers = signups x paid_conversion_rate (daily cohort)"] = rel(sg.reindex(pc.index) * pc.value, pc.numerator)
    a, r, m = g("arpu", "month").value, g("revenue", "month").value, g("mau", "month").value; out["ARPU = revenue / MAU (monthly)"] = rel(r / m, a)
    cac, sp, pp = g("cac", "month").value, g("marketing_spend", "month").value, g("new_paying_customers_paid", "month").value; out["CAC = spend / new payers (monthly)"] = rel(sp / pp, cac)
    l, am, gm, ch = g("ltv", "month").value, g("avg_mrr", "month").value, g("gross_margin", "month").value, g("churn", "month").value; out["LTV = avg MRR x GM / churn (monthly)"] = rel(am * gm / ch, l)
    roi, cr = g("marketing_roi", "month").value, g("cohort_revenue_90d_paid", "month").value; out["ROI = (cohort revenue - spend) / spend (monthly)"] = rel((cr - sp.reindex(cr.index)) / sp.reindex(cr.index), roi)
    return out


# ---------------- IV: activation -> paid conversion ----------------
def iv_activation_to_paid(con, B=1000, seed=0, only=None):
    d = con.execute("""SELECT e.experiment_id, e.variant = 'treatment' AS z, e.converted::INT AS act, cf.paid_30d::INT AS paid
                       FROM experiment_events e JOIN experiments x USING (experiment_id) JOIN kpi.customer_facts cf USING (customer_id)
                       WHERE x.primary_metric = 'activation_7d' AND e.experiment_id <> 5""").df()
    if only: d = d[d.experiment_id.isin(only)].reset_index(drop=True)
    def est(df):
        z, a, y = [df[c].astype(float) - df.groupby("experiment_id")[c].transform("mean") for c in ("z", "act", "paid")]      # experiment fixed effects
        fs = (z * a).sum() / (z * z).sum(); rf = (z * y).sum() / (z * z).sum(); return rf / fs, fs, rf
    beta, fs, rf = est(d); rng = np.random.default_rng(seed); bs = []
    for _ in range(B):
        i = rng.integers(0, len(d), len(d)); b = est(d.iloc[i])[0]
        if np.isfinite(b): bs.append(b)
    n = len(d); sez = np.sqrt(((d.z - d.groupby("experiment_id").z.transform("mean")) ** 2).sum()); tstat = fs / np.sqrt(d.act.var() / ((d.z - d.groupby("experiment_id").z.transform("mean")) ** 2).sum())
    return dict(n=n, experiments=sorted(d.experiment_id.unique().tolist()), first_stage_pp=float(fs * 100), first_stage_F=float(tstat ** 2), reduced_form_pp=float(rf * 100),
                iv_effect_pp_paid_per_activation=float(beta * 100), ci_low_pp=float(np.quantile(bs, .025) * 100), ci_high_pp=float(np.quantile(bs, .975) * 100), bootstrap_n=len(bs),
                naive_pp=float((d[d.act == 1].paid.mean() - d[d.act == 0].paid.mean()) * 100))


# ---------------- observational weekly associations ----------------
def weekly(eng, kpi, where=None, grain="day", how="sum"):
    d = eng.df(kpi, grain, where=where); s = d.set_index(pd.to_datetime(d.period_start)).value if kpi not in ("conversion_rate", "activation_rate", "retention", "paid_conversion_rate") else d.set_index(pd.to_datetime(d.period_start)).value
    w = s.resample("W-SUN"); return w.sum() if how == "sum" else w.mean()


def block_corr(x, y, block=4, B=2000, seed=0):
    x, y = np.asarray(x, float), np.asarray(y, float); ok = ~(np.isnan(x) | np.isnan(y)); x, y = x[ok], y[ok]; r = float(np.corrcoef(x, y)[0, 1]); n = len(x); rng = np.random.default_rng(seed); bs = []
    for _ in range(B):
        starts = rng.integers(0, n - block + 1, int(np.ceil(n / block))); i = np.concatenate([np.arange(s, s + block) for s in starts])[:n]; bs.append(np.corrcoef(x[i], y[i])[0, 1])
    return r, float(np.nanquantile(bs, .025)), float(np.nanquantile(bs, .975)), n


def observational(eng):
    ld = lambda s: np.log(s.replace(0, np.nan)).diff()
    spend = weekly(eng, "marketing_spend"); pv = weekly(eng, "visits", where=PAID); v = weekly(eng, "visits"); c = weekly(eng, "conversion_rate", how="mean")
    act, pconv, ret = weekly(eng, "activation_rate", how="mean"), weekly(eng, "paid_conversion_rate", how="mean"), weekly(eng, "retention", how="mean")
    out = []
    for name, x, y in (("marketing_spend -> visits (paid channels)", ld(spend), ld(pv)), ("visits -> conversion_rate", ld(v), ld(c)), ("activation_rate -> paid_conversion_rate", ld(act), ld(pconv)), ("activation_rate -> retention", ld(act), ld(ret))):
        r, lo, hi, n = block_corr(x.iloc[2:-6], y.reindex(x.index).iloc[2:-6]); out.append(dict(edge=name, lag_weeks=0, pearson_r=r, ci_low=lo, ci_high=hi, n_weeks=n))
    return out


# ---------------- ceteris-paribus propagation and its failure ----------------
def decompose_chain(eng, base, cur):
    """Exact log decomposition  ln(payers1/payers0) = ln(visits) + ln(conversion) + ln(paid_conversion): shows what 'other things equal' hides."""
    def agg(w):
        s, e = pd.Timestamp(w[0]), pd.Timestamp(w[1]); v = eng.df("visits", "day"); a = eng.df("customer_acquisition", "day"); p = eng.df("paid_conversion_rate", "day")
        m = lambda d: d[(pd.to_datetime(d.period_start) >= s) & (pd.to_datetime(d.period_start) <= e)]
        days = (e - s).days + 1; V, A, P = m(v).value.sum() / days, m(a).value.sum() / days, m(p)
        return V, A, P.numerator.sum() / days, A / V, P.numerator.sum() / P.denominator.sum()
    b, c = agg(base), agg(cur); lg = lambda i: float(np.log(c[i] / b[i]))
    return dict(visits_pct=(c[0] / b[0] - 1) * 100, signups_pct=(c[1] / b[1] - 1) * 100, payers_pct=(c[2] / b[2] - 1) * 100, conversion_rate_pct=(c[3] / b[3] - 1) * 100, paid_conversion_pct=(c[4] / b[4] - 1) * 100,
                ln_visits=lg(0), ln_conversion=lg(3), ln_paid_conversion=lg(4), ln_payers=lg(2), ceteris_paribus_payers_pct=(c[0] / b[0] - 1) * 100)


def impact(source, pct, eng=None):
    """What-if along IDENTITY edges only, other factors held constant. Returns {kpi: pct_change}."""
    chain = {"visits": {"customer_acquisition": 1.0}, "conversion_rate": {"customer_acquisition": 1.0}, "customer_acquisition": {"paid_conversion_rate": 0.0, "new_payers": 1.0},
             "paid_conversion_rate": {"new_payers": 1.0}, "revenue": {"arpu": 1.0}, "mau": {"arpu": -1.0}, "marketing_spend": {"cac": 1.0}}
    out = {source: pct}; ratio = 1 + pct / 100
    for tgt, e in chain.get(source, {}).items(): out[tgt] = ((ratio ** e) - 1) * 100
    if source in ("visits", "conversion_rate"): out["new_payers"] = pct
    return out


def main():
    eng = KPIEngine(read_only=False); os.makedirs(ART, exist_ok=True)
    idt = verify_identities(eng); print("identity max relative error:", {k: f"{v:.1e}" for k, v in idt.items()})
    iv = iv_activation_to_paid(eng.con); iv1 = iv_activation_to_paid(eng.con, only=[1]); print("IV (E1 only):", {k: (round(v, 3) if isinstance(v, float) else v) for k, v in iv1.items()}); print("IV:", {k: (round(v, 3) if isinstance(v, float) else v) for k, v in iv.items()})
    obs = observational(eng); print(pd.DataFrame(obs).round(3).to_string(index=False))
    a3 = decompose_chain(eng, ("2025-04-01", "2025-05-31"), ("2025-08-01", "2025-09-30")); a2 = decompose_chain(eng, ("2025-04-20", "2025-06-09"), ("2025-06-10", "2025-07-20"))
    print("A3 chain:", {k: round(v, 3) for k, v in a3.items()}); print("A2 chain:", {k: round(v, 3) for k, v in a2.items()})
    edges = []
    for p, c, t, why in EDGES:
        e = dict(parent=p, child=c, relation_type=t, rationale=why)
        if t == "identity":
            pref = {"signups": "signups =", "new payers": "payers =", "ARPU": "ARPU =", "CAC": "CAC =", "ROI": "ROI =", "LTV": "LTV ="}; key = next(k for k in idt if k.startswith(pref[why.split(" = ")[0].split(" ")[0] if why.startswith(("signups", "ARPU", "CAC", "ROI", "LTV")) else "new payers"]))
            e["evidence"] = f"verified on real data: max relative error {idt[key]:.1e}"
        if t == "experiment" and iv["first_stage_F"] < 10:
            t = e["relation_type"] = "observational"
            e["evidence"] = (f"randomised IV attempted but INCONCLUSIVE: first-stage F={iv['first_stage_F']:.1f} (pooled E1/E4/E6) and {iv1['first_stage_F']:.1f} (E1 alone); "
                             f"IV estimate {iv['iv_effect_pp_paid_per_activation']:+.0f}pp with CI [{iv['ci_low_pp']:+.0f}, {iv['ci_high_pp']:+.0f}]. Experiments are too small/weak to identify this edge.")
        elif t == "experiment": e["evidence"] = f"IV: +1 activation -> {iv['iv_effect_pp_paid_per_activation']:+.1f}pp paid conv. (95% CI {iv['ci_low_pp']:+.1f}, {iv['ci_high_pp']:+.1f}); first-stage F={iv['first_stage_F']:.1f}"
        if t == "observational":
            m = next((o for o in obs if o["edge"].startswith(f"{p} -> {c}")), None); e["evidence"] = e.get("evidence", "") + (" | " if e.get("evidence") else "") + f"weekly log-change r={m['pearson_r']:+.2f} (95% block-bootstrap CI {m['ci_low']:+.2f}, {m['ci_high']:+.2f}), n={m['n_weeks']}" if m else ""
        edges.append(e)
    graph = dict(iv_e1_only=iv1, nodes=[dict(kpi=k, stage=v[0], label=v[1]) for k, v in NODES.items()], edges=edges, identity_checks=idt, iv=iv, observational=obs, a3_chain=a3, a2_chain=a2)
    json.dump(graph, open(f"{ART}/kpi_graph.json", "w"), indent=1, default=float)
    con = eng.con; con.execute("CREATE OR REPLACE TABLE kpi.kpi_dependencies (parent VARCHAR, child VARCHAR, relation_type VARCHAR, rationale VARCHAR, evidence VARCHAR)")
    for e in edges: con.execute("INSERT INTO kpi.kpi_dependencies VALUES (?,?,?,?,?)", [e["parent"], e["child"], e["relation_type"], e["rationale"], e.get("evidence", "")])
    plot(edges)
    print(impact("visits", 10), impact("conversion_rate", -20))


def plot(edges):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt, networkx as nx
    G = nx.DiGraph(); [G.add_node(k, stage=v[0]) for k, v in NODES.items()]; [G.add_edge(e["parent"], e["child"], t=e["relation_type"]) for e in edges]
    by = {}; [by.setdefault(v[0], []).append(k) for k, v in NODES.items()]; pos = {}
    for st, ks in by.items():
        for i, k in enumerate(ks): pos[k] = (st * 2.2, -(i - (len(ks) - 1) / 2) * 1.5)
    style = dict(identity=("#1f77b4", "solid", 2.2), experiment=("#2ca02c", "solid", 3.2), observational=("#ff7f0e", "dashed", 1.6), hypothesised=("#999999", "dotted", 1.4))
    fig, ax = plt.subplots(figsize=(16, 7.5))
    for t, (c, ls, w) in style.items():
        for i, (u, v, d) in enumerate([(u, v, d) for u, v, d in G.edges(data=True) if d["t"] == t]):
            gap = abs(NODES[v][0] - NODES[u][0]); rad = (0.06 if gap <= 1 else 0.28 if gap == 2 else 0.4) * (1 if (hash(u + v) % 2) else -1)
            nx.draw_networkx_edges(G, pos, edgelist=[(u, v)], edge_color=c, style=ls, width=w, arrows=True, arrowsize=14, ax=ax, node_size=2600, connectionstyle=f"arc3,rad={rad}")
    nx.draw_networkx_nodes(G, pos, node_color="#f2f2f2", edgecolors="#444", node_size=2600, ax=ax); nx.draw_networkx_labels(G, pos, {k: NODES[k][1].replace(" ", "\n", 1) for k in NODES}, font_size=7, ax=ax)
    from matplotlib.lines import Line2D
    ax.legend([Line2D([0], [0], color=c, ls=ls, lw=w) for c, ls, w in style.values()], ["identity (exact algebra)", "experiment-supported (IV)", "observational association", "hypothesised"], loc="lower center", ncol=4, fontsize=9)
    ax.set_title("KPI dependency graph: edge style = strength of evidence, not strength of effect", fontsize=11); ax.axis("off"); plt.tight_layout(); plt.savefig(os.path.join(ROOT, "docs", "img", "kpi_dependency_graph.png"), dpi=105)


if __name__ == "__main__":
    main()
