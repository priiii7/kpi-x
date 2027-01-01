#!/usr/bin/env python3
"""
Phase 6b -- evaluate the RCA against planted ground truth.

Protocol
  1. CASES: 8 planted incidents with a known root-cause slice. For each, rank all slices of the relevant dimension with
     (a) full contribution (rate + mix)  (b) rate-only ablation  (c) correlation with the total (what the brief warns against)
     (d) slice size  (e) largest % change.  Metric: rank of the true slice (1 = best), top-1/top-3 hit, mean reciprocal rank.
  2. SPECIFICITY: when nothing happened the method must say "diffuse", not invent a cause. The concentration statistic (share of total
     absolute movement carried by the biggest slice) gets a threshold = 95th pct on CALIBRATION no-event windows (seed 0) and its false-claim
     rate is measured on HELD-OUT no-event windows (seed 1). Real cases are tested against the same threshold.
  3. EVIDENCE TIERS for each case: T2 placebo p-value of the top slice's own change; T3 DiD vs unaffected control slices, with the
     analytically known true effect where one exists.
"""
import os, sys, json
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rca import RCA, ROOT

W_A1 = (("2025-01-01", "2025-03-01"), ("2025-04-01", "2025-06-01"))
W_A2 = (("2025-04-20", "2025-06-09"), ("2025-06-10", "2025-07-20"))
W_A3D = (("2025-04-01", "2025-05-31"), ("2025-08-01", "2025-09-30"))
W_A3M = (("2025-04-01", "2025-05-01"), ("2025-08-01", "2025-09-01"))
W_A4 = (("2025-10-22", "2025-11-11"), ("2025-11-12", "2025-11-14"))
CASES = [  # id, kpi, grain, windows, dims, truth slices, DiD (treated predicate, control predicate or None, analytic true ratio)
    dict(id="A1 MRR churn (US x Enterprise)", kpi="mrr_churn", grain="month", w=W_A1, dims=["country", "segment"], truth=[("US", "Enterprise")],
         did=(lambda d: (d.country == "US") & (d.segment == "Enterprise"), lambda d: (d.country != "US") & (d.segment == "Enterprise"), 5.0, "hazard x5")),
    dict(id="A1 logo churn (US x Enterprise)", kpi="churn", grain="month", w=W_A1, dims=["country", "segment"], truth=[("US", "Enterprise")], did=None),
    dict(id="A2 conversion (mobile)", kpi="conversion_rate", grain="day", w=W_A2, dims=["device"], truth=[("mobile",)],
         did=(lambda d: d.device == "mobile", None, 0.55, "conv x0.55")),
    dict(id="A3 conversion (paid_social)", kpi="conversion_rate", grain="day", w=W_A3D, dims=["channel"], truth=[("paid_social",)],
         did=(lambda d: d.channel == "paid_social", None, 1 / 2.2 + 1.2 / 2.2 * .5, "55% of PS visits convert at x0.5")),
    dict(id="A3 conversion (campaign)", kpi="conversion_rate", grain="day", w=W_A3D, dims=["campaign"], truth=[("PS_Summer_Push_2025",)], did=None),
    dict(id="A3 visits (paid_social)", kpi="visits", grain="day", w=W_A3D, dims=["channel"], truth=[("paid_social",)],
         did=(lambda d: d.channel == "paid_social", None, 2.2, "visits x2.2")),
    dict(id="A3 CAC (paid_social)", kpi="cac", grain="month", w=W_A3M, dims=["channel"], truth=[("paid_social",)], did=None),
    dict(id="A4 revenue (DE, FR)", kpi="revenue", grain="day", w=W_A4, dims=["country"], truth=[("DE",), ("FR",)],
         did=(lambda d: d.country.isin(["DE", "FR"]), None, None, "85% of charges fail")),
]


def corr_rank(r, kpi, grain, dims, w, d):
    """Naive baseline: rank slices by |corr(slice series, total series)| over base+cur window."""
    df = r.frame(kpi, grain, dims); tot = r.frame(kpi, grain, [])
    lo, hi = pd.Timestamp(w[0][0]), pd.Timestamp(w[1][1]); df = df[(df.period_start >= lo) & (df.period_start <= hi)]; tot = tot[(tot.period_start >= lo) & (tot.period_start <= hi)]
    ts = tot.set_index("period_start").value; df = df.assign(_k=list(zip(*[df[c] for c in dims])))
    sc = {}
    for k, g in df.groupby("_k"):
        s = g.set_index("period_start").value.reindex(ts.index); sc[k] = abs(s.corr(ts)) if s.notna().sum() >= 3 else 0.0
    keys = [tuple(x) for x in d[dims].values]; sc = pd.Series({k: (0 if np.isnan(sc.get(k, 0)) else sc.get(k, 0)) for k in keys})
    return sc.sort_values(ascending=False).index.tolist()


def rank_of(order, truth):
    pos = {k: i + 1 for i, k in enumerate(order)}; return [pos.get(t, np.nan) for t in truth]


def main():
    r = RCA(); rows = []; ev = []; null_rows = []
    for c in CASES:
        b, cu = c["w"]; d = r.decompose(c["kpi"], c["grain"], b, cu, c["dims"]); ratio = d.attrs["ratio"]; dims = c["dims"]
        orders = {}
        for how in ("full", "rate_only", "size", "pct_change"):
            if how == "rate_only" and not ratio: continue
            orders[how] = [tuple(x) for x in r.rank(d, how)[dims].values]
        orders["correlation"] = corr_rank(r, c["kpi"], c["grain"], dims, c["w"], d)
        for how, o in orders.items():
            rk = rank_of(o, c["truth"]); worst = int(np.nanmax(rk)) if not np.isnan(rk).all() else np.nan
            rows.append(dict(case=c["id"], method=how, n_slices=len(o), truth_ranks=rk, rank_worst_truth=worst, hit_top_k=bool(worst <= len(c["truth"])) if worst == worst else False,
                             rr=1 / min([x for x in rk if x == x] or [np.inf])))
        # concentration vs null (calibration seed 0)
        lens = (r._len(c["grain"], b), r._len(c["grain"], cu)); conc = r.concentration(d)
        null = r.null_concentration(c["kpi"], c["grain"], dims, *lens, n=100); thr95 = float(np.nanquantile(null, .95))
        r2 = RCA(r.eng); r2._cache = r._cache
        held = np.array([r.concentration(r.decompose(c["kpi"], c["grain"], bb, cc, dims)) for bb, cc in r.placebo_windows(c["grain"], *lens, n=100, seed=1)], float)
        null_rows.append(dict(case=c["id"], concentration=conc, null_q95=thr95, concentrated=bool(conc > thr95), p_empirical=float((np.sum(null >= conc) + 1) / (len(null) + 1)),
                              heldout_false_claim_rate=float(np.nanmean(held > thr95)), n_heldout=int((~np.isnan(held)).sum())))
        # evidence tiers
        top = r.rank(d, "full").iloc[0]; key = tuple(top[dims]); obs, p2, _ = r.placebo_pvalue(c["kpi"], c["grain"], dims, key, b, cu, n=60)
        e = dict(case=c["id"], top_contributor="|".join(map(str, key)), top_is_truth=bool(key in c["truth"]), T1_contribution_rel_pp=float(top.contribution_rel_pct),
                 T1_rate_pp=float(top.rate_effect / abs(d.attrs["V0"]) * 100) if ratio else np.nan, T1_mix_pp=float(top.mix_effect / abs(d.attrs["V0"]) * 100) if ratio else np.nan,
                 T2_slice_log_change=float(obs), T2_placebo_p=p2)
        if c["did"]:
            tr, ct, truth, note = c["did"]; dd = r.did(c["kpi"], c["grain"], dims, tr, b, cu, control=ct)
            e.update(T3_did_ratio=dd["ratio_effect"], T3_placebo_p=dd["p_placebo"], T3_true_ratio=truth, T3_note=note, T3_n_placebo_distinct=dd["n_placebo_distinct"])
        ev.append(e)
    R = pd.DataFrame(rows); N = pd.DataFrame(null_rows); E = pd.DataFrame(ev)
    summ = R.groupby("method").agg(top_k_hit_rate=("hit_top_k", "mean"), mean_reciprocal_rank=("rr", "mean"), median_worst_rank=("rank_worst_truth", "median"), cases=("case", "count")).round(3)
    art = os.path.join(ROOT, "data", "artifacts"); os.makedirs(art, exist_ok=True)
    R.to_csv(f"{art}/rca_ranks.csv", index=False); N.round(4).to_csv(f"{art}/rca_concentration.csv", index=False); E.round(4).to_csv(f"{art}/rca_evidence.csv", index=False); summ.to_csv(f"{art}/rca_method_summary.csv")
    pd.set_option("display.width", 220); pd.set_option("display.max_colwidth", 40)
    print(R.pivot(index="case", columns="method", values="rank_worst_truth").to_string()); print(summ.to_string()); print(N.round(3).to_string(index=False)); print(E.round(3).to_string(index=False))
    # narrative examples
    ex = {"A4 revenue": r.explain("revenue", "day", *W_A4, dims_list=(("country",), ("plan",))),
          "A2 conversion": r.explain("conversion_rate", "day", *W_A2, dims_list=(("device",), ("channel",))),
          "A3 CAC": r.explain("cac", "month", *W_A3M, dims_list=(("channel",),)),
          "A1 MRR churn": r.explain("mrr_churn", "month", *W_A1, dims_list=(("segment",), ("country",)))}
    json.dump(ex, open(f"{art}/rca_examples.json", "w"), indent=1); [print(k, "\n", v) for k, v in ex.items()]


if __name__ == "__main__":
    main()
