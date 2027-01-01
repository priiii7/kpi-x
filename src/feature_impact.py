#!/usr/bin/env python3
"""
Phase 8b -- "which feature drives retention?"  Predictive importance vs causal effect, checked against the planted truth.

Planted truth (generator): smart_search adoption lowers churn hazard x0.78 (causal); ai_summary adoption has NO effect (hazard x1.0);
both are adopted more by high-engagement customers, and engagement also lowers churn (confounder, hidden).

Design: snapshot 2025-08-31, monthly-billing subscriptions with >= 60 days tenure, exposure = used the feature in the 90 days BEFORE the
snapshot, outcome = cancelled in the 90 days AFTER (so adopters had to survive to be exposed: no immortal-time bias).
Estimators of the risk ratio (exposed / unexposed):
  naive       raw risk ratio
  adjusted    g-computation with a logistic outcome model on OBSERVABLE confounders (usage, tickets, plan, segment, channel, ...)
  ipw         inverse-probability weighting, propensity from the same observables (trimmed 0.02-0.98)
  oracle      same as adjusted/ipw but ALSO conditioning on the hidden engagement variable (not available in real life)
Bootstrap 95% CIs. n_features_90 / feature_events_30 are excluded from confounders (they contain the exposure).
Caveat on truth: x0.78 is a hazard multiplier applied when adoption precedes a billing boundary; 'used in last 90d' is a noisy proxy for adoption,
so a well-identified estimate should land between the truth and 1.0 (attenuation), not above 1.
  python src/feature_impact.py
"""
import os, sys, json, warnings
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import snapshot_features as SF
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
warnings.filterwarnings("ignore")
ROOT = SF.ROOT; ART = os.path.join(ROOT, "data", "artifacts"); S = "2025-08-31"
CONF_NUM = ["seats", "mrr_usd", "tenure_days", "account_age_days", "sess_30", "sess_31_60", "sess_61_90", "active_days_30", "avg_dur_30", "tickets_30", "tickets_90",
            "bug_tickets_90", "billing_tickets_90", "avg_csat_90"]
CONF_CAT = ["plan", "segment", "channel", "device", "country"]


def design(d, extra=None):
    X = pd.get_dummies(d[CONF_NUM + CONF_CAT], columns=CONF_CAT).astype(float); X["avg_csat_90"] = X["avg_csat_90"].fillna(3.5)
    if extra is not None: X["engagement"] = extra
    return X


def estimate(X, a, y):
    """Returns naive, adjusted (g-computation), ipw risk ratios for one dataset."""
    a = a.astype(int); y = y.astype(float); naive = y[a == 1].mean() / y[a == 0].mean()
    sc = StandardScaler().fit(X); Z = sc.transform(X)
    om = LogisticRegression(C=1.0, max_iter=300).fit(np.column_stack([Z, a]), y)
    p1 = om.predict_proba(np.column_stack([Z, np.ones(len(a))]))[:, 1].mean(); p0 = om.predict_proba(np.column_stack([Z, np.zeros(len(a))]))[:, 1].mean()
    e = np.clip(LogisticRegression(C=1.0, max_iter=300).fit(Z, a).predict_proba(Z)[:, 1], .02, .98); w = np.where(a == 1, 1 / e, 1 / (1 - e))
    ipw = ((w * y)[a == 1].sum() / w[a == 1].sum()) / ((w * y)[a == 0].sum() / w[a == 0].sum())
    return naive, p1 / p0, ipw


def main(B=100):
    con = SF.connect(); d = SF.churn_frame(con, S); d = d[(d.billing_cycle == "monthly") & (d.tenure_days >= 60)].reset_index(drop=True)
    lat = pd.read_parquet(os.path.join(ROOT, "data", "ground_truth", "latent_customers.parquet"))[["customer_id", "engagement"]]; d = d.merge(lat, on="customer_id", how="left")
    y = d.churn_90d.values.astype(int); X = design(d); Xo = design(d, d.engagement.values); rng = np.random.default_rng(0); rows = []
    print(f"n={len(d)}, 90-day churn {y.mean():.3f}")
    for feat, truth in (("used_smart_search_90", .78), ("used_ai_summary_90", 1.0)):
        a = d[feat].values.astype(int); print(feat, "exposed share %.3f" % a.mean())
        est = {"naive": estimate(X, a, y)[0], **dict(zip(["adjusted", "ipw"], estimate(X, a, y)[1:]))}; eo = estimate(Xo, a, y)
        est.update({"oracle_adjusted": eo[1], "oracle_ipw": eo[2]}); boots = {k: [] for k in est}
        for _ in range(B):
            i = rng.integers(0, len(d), len(d))
            if a[i].sum() < 20: continue
            n_, ad_, ip_ = estimate(X.iloc[i], a[i], y[i]); _, oa, oi = estimate(Xo.iloc[i], a[i], y[i])
            for k, v in zip(boots, (n_, ad_, ip_, oa, oi)): boots[k].append(v)
        for k, v in est.items():
            lo, hi = np.quantile(boots[k], [.025, .975]); rows.append(dict(feature=feat.replace("used_", "").replace("_90", ""), estimator=k, risk_ratio=v, ci_low=lo, ci_high=hi, planted_truth=truth,
                                                                           n=len(d), n_exposed=int(a.sum())))
    res = pd.DataFrame(rows); res.round(4).to_csv(f"{ART}/feature_impact.csv", index=False); pd.set_option("display.width", 200); print(res.round(3).to_string(index=False))
    # engagement confounding evidence: exposed customers are more engaged
    ev = d.groupby("used_smart_search_90").engagement.mean().round(3).to_dict(); ev2 = d.groupby("used_ai_summary_90").engagement.mean().round(3).to_dict()
    json.dump(dict(mean_engagement_by_smart_search_exposure=ev, mean_engagement_by_ai_summary_exposure=ev2), open(f"{ART}/feature_impact_confounding.json", "w"), indent=1); print(ev, ev2)


if __name__ == "__main__":
    main()
