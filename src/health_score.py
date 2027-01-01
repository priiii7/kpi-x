#!/usr/bin/env python3
"""
Phase 5b -- KPI Health Score.

For a KPI slice at month t (everything uses months < t as baseline: causal), five ADVERSE-ONLY badness components in z-units:
  level  : direction * (x_t - mean_6)/sd_6                 how far below the trailing-6-month baseline
  trend  : direction * (x_t - x_{t-2}) / sd_6               worsening over the last 2 months
  vol    : max(0, sd(rel. changes, last 3) / sd(rel. changes, prior 6) - 1)   volatility rising vs history
  target : direction * (x_t - median_12)/sd_12             vs a "be at least as good as your typical year" bar
  anom   : direction * EWMA(0.3) one-step forecast error / its running sd   surprise vs an adaptive forecast
  sd floors at 2% of |baseline|; each badness is capped at 3 (3 sigma = fully unhealthy).
Health  H = 100 * (1 - B/3),   B = sum_k w_k * b_k      (w on the simplex)
No business targets exist in the synthetic data: `target` is operationalised as the trailing-12-month median. In production, replace it
with the planned value from FP&A.

WEIGHTS are not chosen by hand:
  1. Sample 4,000 weight vectors uniformly from the simplex (Dirichlet(1)).
  2. Score each by AUC at separating planted degradations from normal slice-months (labels from data/ground_truth).
  3. Validate leave-one-event-out: choose weights on the other events, test on the held-out one; compare with equal weights.
  4. Final weights = mean of the top-5% draws, shrunk 50% toward equal weights (only 4 labelled events -> regularise).
STATUS cut-offs: Warning = 95th, Critical = 99th percentile of B on clean calibration months (2024-07 .. 2025-03, no planted effects).

  python src/health_score.py
"""
import os, sys, json
import numpy as np, pandas as pd
from scipy.stats import rankdata
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from kpi_engine import KPIEngine, ROOT

COMP = ["level", "trend", "vol", "target", "anom"]
EVAL_KPIS = ["conversion_rate", "cac", "churn"]       # KPIs whose planted effects are exhaustively labelled
CAL_MONTHS = ("2024-07-01", "2025-03-01"); EVAL_FROM = "2025-04-01"
LABELS = {  # (kpi, dim, value) -> (event group, months)
    ("conversion_rate", "device", "mobile"): ("A2_conv_mobile", ["2025-06-01", "2025-07-01"]),
    ("conversion_rate", "channel", "paid_social"): ("A3_conv_paid_social", ["2025-08-01", "2025-09-01"]),
    ("cac", "channel", "paid_social"): ("A3_cac_paid_social", ["2025-08-01", "2025-09-01"]),
    ("churn", "country x segment", "US|Enterprise"): ("A1_churn_us_enterprise", ["2025-04-01", "2025-05-01", "2025-06-01"])}
# observations that are partly affected by a planted event: neither clean negatives nor labelled positives -> excluded
AMBIGUOUS = lambda k, d, v, m: (k == "conversion_rate" and d == "device" and v != "mobile" and m in ("2025-08-01", "2025-09-01")) \
    or (k == "churn" and d == "country x segment" and (v.startswith("US|") or v.endswith("|Enterprise")) and (v != "US|Enterprise") and m in ("2025-04-01", "2025-05-01", "2025-06-01"))


def components(x, dirn):
    """x: np.array of monthly values (NaN allowed). Returns arrays of the five badness components (NaN where undefined) + raw stats."""
    n = len(x); out = {c: np.full(n, np.nan) for c in COMP}; stats = {k: np.full(n, np.nan) for k in ("mu", "z_level", "slope_z", "volr", "z_target", "z_anom", "med12")}
    s = pd.Series(x); rel = s.pct_change().replace([np.inf, -np.inf], np.nan)
    f = s.shift(1).ewm(alpha=.3, adjust=False, min_periods=4).mean(); e = s - f; sde = np.sqrt((e.shift(1) ** 2).ewm(alpha=.3, adjust=False, min_periods=4).mean())
    for t in range(6, n):
        b = x[t - 6:t]; b = b[~np.isnan(b)]
        if np.isnan(x[t]) or len(b) < 4: continue
        mu, sd = b.mean(), max(b.std(ddof=1), .02 * abs(b.mean()), 1e-12)
        z = (x[t] - mu) / sd; out["level"][t] = max(0, -dirn * z)
        if not np.isnan(x[t - 2]): sl = (x[t] - x[t - 2]) / sd; out["trend"][t] = max(0, -dirn * sl); stats["slope_z"][t] = sl
        r_rec, r_base = rel.values[t - 2:t + 1], rel.values[t - 6:t]
        if (~np.isnan(r_rec)).sum() >= 3 and (~np.isnan(r_base)).sum() >= 4 and np.nanstd(r_base, ddof=1) > 0:
            vr = np.nanstd(r_rec, ddof=1) / np.nanstd(r_base, ddof=1); out["vol"][t] = max(0, vr - 1); stats["volr"][t] = vr
        h = x[max(0, t - 12):t]; h = h[~np.isnan(h)]
        if len(h) >= 6:
            med, sdh = np.median(h), max(h.std(ddof=1), .02 * abs(np.median(h)), 1e-12); zt = (x[t] - med) / sdh
            out["target"][t] = max(0, -dirn * zt); stats["z_target"][t] = zt; stats["med12"][t] = med
        if not np.isnan(sde.values[t]) and sde.values[t] > 0:
            za = e.values[t] / max(sde.values[t], .02 * abs(mu)); out["anom"][t] = max(0, -dirn * za); stats["z_anom"][t] = za
        stats["mu"][t] = mu; stats["z_level"][t] = z
    for c in out: out[c] = np.minimum(out[c], 3.0)
    return out, stats


def build_panel(eng):
    months = pd.date_range("2024-01-01", "2025-12-01", freq="MS")
    v = eng.con.execute("""SELECT v.kpi_name, v.dim_name, v.dim_value, v.period_start, v.numerator, v.denominator, v.value, m.direction, m.min_denominator
                           FROM kpi.kpi_values v JOIN kpi.kpi_metadata m USING (kpi_name)
                           WHERE v.grain='month' AND m.category='headline' AND v.dim_name <> 'campaign'""").df()
    two = eng.df("churn", "month", ["country", "segment"]); two["kpi_name"] = "churn"; two["dim_name"] = "country x segment"
    two["dim_value"] = two.country + "|" + two.segment; two["direction"] = "lower_is_better"; two["min_denominator"] = 30
    v = pd.concat([v, two[v.columns]], ignore_index=True); v.period_start = pd.to_datetime(v.period_start)
    rows = []
    for (k, d, val), g in v.groupby(["kpi_name", "dim_name", "dim_value"]):
        g = g.set_index("period_start").reindex(months); dirn = 1 if g.direction.dropna().iloc[0] == "higher_is_better" else -1
        mind = g.min_denominator.dropna().iloc[0]; x = g.value.values.astype(float).copy()
        ok = np.where(g.denominator.notna(), g.denominator >= mind, g.numerator.fillna(0) > 0); x[~ok] = np.nan
        if np.isfinite(x).sum() < 8: continue
        comp, st = components(x, dirn)
        df = pd.DataFrame({"kpi": k, "dim": d, "value_label": val, "month": months, "x": x, **{f"b_{c}": comp[c] for c in COMP}, **st})
        rows.append(df)
    return pd.concat(rows, ignore_index=True)


def auc_matrix(S, pos):
    """AUC for every column of S (n x N); pos: bool vector."""
    r = rankdata(S, axis=0); P, Nn = pos.sum(), (~pos).sum()
    return (r[pos].sum(axis=0) - P * (P + 1) / 2) / (P * Nn)


def main():
    eng = KPIEngine(read_only=False); panel = build_panel(eng); B = panel[[f"b_{c}" for c in COMP]]
    panel["group"] = ""
    for (k, d, v), (grp, ms) in LABELS.items():
        panel.loc[(panel.kpi == k) & (panel.dim == d) & (panel.value_label == v) & panel.month.isin(pd.to_datetime(ms)), "group"] = grp
    ev = panel[panel.kpi.isin(EVAL_KPIS) & (panel.month >= EVAL_FROM) & B.notna().all(axis=1)].copy()
    ev = ev[[not AMBIGUOUS(r.kpi, r.dim, r.value_label, str(r.month.date())) for r in ev.itertuples()]]
    ev["pos"] = ev.group != ""; Bm = ev[[f"b_{c}" for c in COMP]].values
    print(f"evaluation panel: {len(ev)} slice-months, {ev.pos.sum()} labelled degradations in {ev[ev.pos].group.nunique()} events")
    rng = np.random.default_rng(7); W = rng.dirichlet(np.ones(5), 4000)
    auc_all = auc_matrix(Bm @ W.T, ev.pos.values); eq = np.full(5, .2)
    # ---- leave-one-event-out ----
    loeo = []
    for g in sorted(ev[ev.pos].group.unique()):
        train = ev[ev.group != g]; trB = train[[f"b_{c}" for c in COMP]].values
        a = auc_matrix(trB @ W.T, train.pos.values); top = W[a >= np.quantile(a, .95)].mean(axis=0); w_g = .5 * top + .5 * eq
        te = ev[(ev.group == g) | ~ev.pos]; teB = te[[f"b_{c}" for c in COMP]].values; tp = (te.group == g).values
        loeo.append(dict(held_out=g, auc_selected=float(auc_matrix((teB @ w_g)[:, None], tp)[0]), auc_equal=float(auc_matrix((teB @ eq)[:, None], tp)[0]),
                         **{f"auc_only_{c}": float(auc_matrix(teB[:, [i]], tp)[0]) for i, c in enumerate(COMP)}))
    loeo = pd.DataFrame(loeo); print(loeo.round(3).to_string(index=False))
    # ---- final weights ----
    top = auc_all >= np.quantile(auc_all, .95); w_top = W[top].mean(axis=0); w_sd = W[top].std(axis=0)
    w_fin = np.round(.5 * w_top + .5 * eq, 2); w_fin = w_fin / w_fin.sum()
    sens = pd.DataFrame({"component": COMP, "prior_mean": .2, "top5pct_mean_weight": w_top, "top5pct_sd": w_sd, "final_weight": w_fin,
                         "auc_if_only_this": [float(auc_matrix(Bm[:, [i]], ev.pos.values)[0]) for i in range(5)]})
    auc_final = float(auc_matrix((Bm @ w_fin)[:, None], ev.pos.values)[0]); auc_eq = float(auc_matrix((Bm @ eq)[:, None], ev.pos.values)[0])
    shr = {lam: float(auc_matrix((Bm @ (lam * w_top + (1 - lam) * eq))[:, None], ev.pos.values)[0]) for lam in (0, .25, .5, .75, 1)}
    print(sens.round(3).to_string(index=False)); print("AUC final %.3f | equal %.3f | random-weight median %.3f (5-95%%: %.3f-%.3f) | shrinkage sweep %s" %
          (auc_final, auc_eq, np.median(auc_all), *np.quantile(auc_all, [.05, .95]), {k: round(v, 3) for k, v in shr.items()}))
    # ---- status thresholds from clean calibration months ----
    cal = panel[(panel.month >= CAL_MONTHS[0]) & (panel.month <= CAL_MONTHS[1])]; calB = cal[[f"b_{c}" for c in COMP]]
    cal = cal[calB.notna().all(axis=1)]; bcal = cal[[f"b_{c}" for c in COMP]].values @ w_fin
    Tw, Tc = float(np.quantile(bcal, .95)), float(np.quantile(bcal, .99))
    ev["B"] = Bm @ w_fin; ev["status"] = np.where(ev.B >= Tc, "Critical", np.where(ev.B >= Tw, "Warning", "Healthy"))
    hit = ev[ev.pos]; print(f"thresholds: Warning B>={Tw:.2f}  Critical B>={Tc:.2f}  (n_cal={len(bcal)})")
    print("planted degradations:", hit.groupby("group").status.value_counts().unstack(fill_value=0).to_string())
    flagged = ev[ev.status != "Healthy"]
    prec = flagged.pos.mean(); rec = (hit.status != "Healthy").mean()
    print(f"at Warning+ : precision {prec:.2f} ({flagged.pos.sum()}/{len(flagged)}), recall {rec:.2f}; false alarms among {(~ev.pos).sum()} clean slice-months: {(flagged.pos == False).sum()}")
    # ---- latest-month health of every headline KPI (totals) ----
    rows = []
    for k in eng.names("headline"):
        p = panel[(panel.kpi == k) & (panel.dim == "total")]; p = p[p[[f"b_{c}" for c in COMP]].notna().all(axis=1)]
        if p.empty: continue
        r = p.iloc[-1]; m = eng.meta(k); b = np.array([r[f"b_{c}"] for c in COMP]); Bk = float(b @ w_fin); st = "Critical" if Bk >= Tc else "Warning" if Bk >= Tw else "Healthy"
        contrib = sorted(zip(COMP, w_fin * b), key=lambda z: -z[1]); why = [f"{c} {v:.2f}" for c, v in contrib[:2] if v > 0.01]
        txt = (f"{m['display_name']} {r.x:,.4g} vs 6-mo baseline {r.mu:,.4g} ({r.z_level:+.1f}sd), 2-mo trend {r.slope_z:+.1f}sd, vs 12-mo median {r.z_target:+.1f}sd, "
               f"volatility x{r.volr:.1f}, forecast surprise {r.z_anom:+.1f}sd")
        rows.append(dict(kpi=k, month=str(r.month.date()), value=r.x, baseline_6m=r.mu, level_sd=r.z_level, trend_sd=r.slope_z, volatility_ratio=r.volr, target_sd=r.z_target,
                         anomaly_sd=r.z_anom, B=Bk, health=100 * (1 - Bk / 3), status=st, main_drivers="; ".join(why) or "none", explanation=txt))
    latest = pd.DataFrame(rows); print(latest[["kpi", "month", "health", "status", "main_drivers"]].round(1).to_string(index=False))
    art = os.path.join(ROOT, "data", "artifacts"); os.makedirs(art, exist_ok=True)
    latest.round(4).to_csv(os.path.join(art, "kpi_health_latest.csv"), index=False); sens.round(4).to_csv(os.path.join(art, "health_weight_sensitivity.csv"), index=False)
    loeo.round(4).to_csv(os.path.join(art, "health_loeo.csv"), index=False)
    json.dump(dict(weights=dict(zip(COMP, map(float, w_fin))), warning_B=Tw, critical_B=Tc, auc_final=auc_final, auc_equal=auc_eq, auc_random_median=float(np.median(auc_all)),
                   shrinkage_sweep=shr, n_eval=len(ev), n_pos=int(ev.pos.sum())), open(os.path.join(art, "health_weights.json"), "w"), indent=1)
    ev[ev.pos][["kpi", "dim", "value_label", "month", "group", *[f"b_{c}" for c in COMP], "B", "status"]].round(3).to_csv(os.path.join(art, "health_planted_cases.csv"), index=False)
    plot(auc_all, W, auc_all >= np.quantile(auc_all, .95), w_fin, auc_final, auc_eq)


def plot(auc_all, W, top, w_fin, auc_final, auc_eq):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
    ax[0].hist(auc_all, bins=40, color="#999"); ax[0].axvline(auc_eq, color="#1f77b4", label=f"equal weights {auc_eq:.2f}"); ax[0].axvline(auc_final, color="#d62728", label=f"final {auc_final:.2f}")
    ax[0].set_title("AUC across 4,000 random weight vectors", fontsize=10); ax[0].set_xlabel("AUC: planted degradations vs normal slice-months"); ax[0].legend(fontsize=8)
    ax[1].boxplot([W[top][:, i] for i in range(5)], tick_labels=COMP); ax[1].axhline(.2, ls="--", color="#999"); ax[1].scatter(range(1, 6), w_fin, color="#d62728", zorder=3, label="final (shrunk)")
    ax[1].set_title("Weights of top-5% draws (dashed = equal weight)", fontsize=10); ax[1].legend(fontsize=8)
    plt.tight_layout(); plt.savefig(os.path.join(ROOT, "docs", "img", "health_weight_sensitivity.png"), dpi=110)


if __name__ == "__main__":
    main()
