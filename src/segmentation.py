#!/usr/bin/env python3
"""
Phase 8c -- customer segmentation (K-Means on RFM + behaviour) vs classic quintile RFM.

Snapshot 2025-09-30, all customers signed up by then (free and paying). Features use data <= snapshot only.
Two stages. (1) DORMANT customers (no product activity in the last 90 days) form a rule-based segment, split by paying/free: they are
a structural group and would otherwise dominate every distance-based metric. (2) K-Means on the ACTIVE customers only.
Selecting k:  silhouette (15k subsample), Davies-Bouldin, and stability (mean ARI of clusterings fit on random 50% subsamples).
              Rule: highest silhouette among k = 4..8 whose stability ARI >= 0.90.
Validation (none of these were clustering inputs):
  * future behaviour in (snapshot, +90d]: still active?  free -> paid conversion?  payer churn?   -> eta^2 per segmentation
  * hidden engagement variable of the generator (ground truth)                                    -> eta^2
Segment names come from an explicit, documented rule cascade on cluster profiles; they are labels for humans, not model outputs.
  python src/segmentation.py
"""
import os, sys, json, warnings
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import snapshot_features as SF
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score, davies_bouldin_score, adjusted_rand_score
warnings.filterwarnings("ignore")
ROOT = SF.ROOT; ART = os.path.join(ROOT, "data", "artifacts"); S = "2025-09-30"
FEATS = ["days_since_activity", "active_days_90", "sessions_90", "avg_dur_90", "n_features_90", "upgrade_views_90", "tickets_90", "tenure_days", "revenue_365", "mrr_usd"]
LOG = ["sessions_90", "avg_dur_90", "upgrade_views_90", "tickets_90", "tenure_days", "revenue_365", "mrr_usd", "active_days_90", "n_features_90"]


def matrix(d):
    X = d[FEATS].copy().astype(float); X["days_since_activity"] = X.days_since_activity.clip(upper=400)
    for c in LOG: X[c] = np.log1p(X[c])
    return StandardScaler().fit_transform(X)


def future_outcomes(con, d):
    """Behaviour in (S, S+90]: active, converted (free), churned (payer). Used ONLY for validation."""
    act = con.execute(f"SELECT DISTINCT customer_id FROM kpi.daily_activity WHERE activity_date > DATE '{S}' AND activity_date <= DATE '{S}' + 90").df()
    paid = con.execute(f"SELECT DISTINCT customer_id FROM subscriptions WHERE start_date > DATE '{S}' AND start_date <= DATE '{S}' + 90").df()
    ch = con.execute(f"SELECT DISTINCT customer_id FROM subscriptions WHERE end_date > DATE '{S}' AND end_date <= DATE '{S}' + 90 AND start_date <= DATE '{S}'").df()
    d = d.copy(); d["future_active"] = d.customer_id.isin(act.customer_id); d["future_converted"] = (~d.is_paying) & d.customer_id.isin(paid.customer_id)
    d["future_churned"] = d.is_paying & d.customer_id.isin(ch.customer_id); return d


def eta_squared(values, groups):
    v = pd.Series(values).astype(float); g = pd.Series(groups); tot = ((v - v.mean()) ** 2).sum()
    if tot == 0: return np.nan
    return float(sum(len(x) * (x.mean() - v.mean()) ** 2 for _, x in v.groupby(g.values)) / tot)


def select_k(X, ks=range(3, 10), seed=0):
    rng = np.random.default_rng(seed); sub = rng.choice(len(X), 15000, replace=False); rows = []; fits = {}
    for k in ks:
        km = KMeans(k, n_init=5, random_state=seed).fit(X); lab = km.labels_; fits[k] = km
        aris = []
        for r in range(3):
            i = rng.choice(len(X), len(X) // 2, replace=False); k2 = KMeans(k, n_init=3, random_state=r + 1).fit(X[i]); aris.append(adjusted_rand_score(lab, k2.predict(X)))
        rows.append(dict(k=k, inertia=km.inertia_, silhouette=silhouette_score(X[sub], lab[sub]), davies_bouldin=davies_bouldin_score(X[sub], lab[sub]), stability_ari=float(np.mean(aris))))
        print(rows[-1], flush=True)
    return pd.DataFrame(rows), fits


def name_clusters(prof):
    """Documented rule cascade on cluster profiles (population-relative thresholds)."""
    names = {}; rev_hi = prof.revenue_365.quantile(.75)
    for c, r in prof.iterrows():
        if c == -1: names[c] = "Dormant free users"; continue
        if c == -2: names[c] = "Dormant payers (at risk)"; continue
        lapsing = r.median_days_since_activity > 21                      # no product activity for 3+ weeks at the median
        if r.median_tenure < 60 and lapsing: n = "Lapsing new users"
        elif r.median_tenure < 60: n = "New users"
        elif r.pct_paying > .5 and r.mean_revenue_365 >= rev_hi and r.median_active_days_90 >= 5: n = "High-value loyal"
        elif lapsing: n = "Lapsing free users" if r.pct_paying < .3 else "Lapsing payers"
        elif r.pct_paying < .2 and r.mean_upgrade_views_90 >= prof.mean_upgrade_views_90.median() and r.mean_upgrade_views_90 > .05: n = "Upgrade-curious free users (hesitant)"
        elif r.pct_paying > .3: n = "Engaged payers"
        else: n = "Engaged free users"
        names[c] = n
    seen = {}
    for c in names:                                              # disambiguate duplicates
        seen[names[c]] = seen.get(names[c], 0) + 1
        if list(names.values()).count(names[c]) > 1: names[c] = f"{names[c]} #{seen[names[c]]}"
    return names


def rfm_quintiles(d):
    """Classic RFM with sensible bins for sparse data: R by fixed recency bins; F and M scored 1 when zero, else quartiles among customers with a positive value."""
    R = pd.cut(d.days_since_activity, [-1, 7, 30, 90, 180, 10 ** 6], labels=[5, 4, 3, 2, 1]).astype(int)
    qpos = lambda s: pd.Series(np.where(s > 0, pd.qcut(s.where(s > 0).rank(method="first"), 4, labels=[2, 3, 4, 5]).astype("float"), 1), index=s.index).astype(int)
    F, M = qpos(d.active_days_90), qpos(d.revenue_365)
    seg = np.select([(R >= 4) & (F >= 4) & (M >= 4), (F >= 4) & (M >= 3), (R >= 4) & (F <= 3) & (M == 1), (R <= 3) & (F >= 2), (R <= 2) & (F <= 2)],
                    ["Champions", "Loyal", "Recent / new", "At risk", "Hibernating"], default="Needs attention"); return pd.Series(seg, index=d.index), R, F, M


def main():
    con = SF.connect(); d = SF.customer_snapshot(con, S); d = future_outcomes(con, d)
    lat = pd.read_parquet(os.path.join(ROOT, "data", "ground_truth", "latent_customers.parquet"))[["customer_id", "engagement"]]; d = d.merge(lat, on="customer_id", how="left")
    act = d.active_days_90 > 0; print(f"{len(d)} customers; paying {d.is_paying.mean():.3f}; active in last 90d: {act.mean():.3f} ({int(act.sum())})")
    Xa = matrix(d[act]); ksel, fits = select_k(Xa, ks=range(3, 10)); ok = ksel[(ksel.k >= 4) & (ksel.k <= 8) & (ksel.stability_ari >= .90)]
    k = int((ok if len(ok) else ksel[(ksel.k >= 4) & (ksel.k <= 8)]).sort_values("silhouette", ascending=False).iloc[0].k); ksel["chosen"] = ksel.k == k
    ksel.round(4).to_csv(f"{ART}/segmentation_k_selection.csv", index=False)
    d["cluster"] = -1; d.loc[act, "cluster"] = fits[k].labels_; d.loc[~act & d.is_paying, "cluster"] = -2        # -1 dormant free, -2 dormant payers
    X = matrix(d)
    prof = d.groupby("cluster").agg(n=("customer_id", "size"), pct_paying=("is_paying", "mean"), median_days_since_activity=("days_since_activity", "median"), median_active_days_90=("active_days_90", "median"),
                                    mean_active_days_90=("active_days_90", "mean"), median_tenure=("tenure_days", "median"), mean_revenue_365=("revenue_365", "mean"), revenue_365=("revenue_365", "mean"),
                                    mean_mrr=("mrr_usd", "mean"), mean_upgrade_views_90=("upgrade_views_90", "mean"), mean_features=("n_features_90", "mean"), mean_tickets_90=("tickets_90", "mean"))
    names = name_clusters(prof); d["segment"] = d.cluster.map(names); prof["segment"] = prof.index.map(names)
    # external validity per cluster
    ex = d.groupby("cluster").agg(future_active=("future_active", "mean"), mean_hidden_engagement=("engagement", "mean"), revenue_total=("revenue_365", "sum"))
    pay = d[d.is_paying].groupby("cluster").future_churned.mean().rename("payer_churn_90d"); free = d[~d.is_paying].groupby("cluster").future_converted.mean().rename("free_conversion_90d")
    prof = prof.join(ex).join(pay).join(free); prof["share_of_customers"] = prof.n / len(d); prof["share_of_revenue_365"] = prof.revenue_total / prof.revenue_total.sum()
    # model-predicted churn risk for paying subscriptions in each cluster (model trained on earlier snapshots only)
    import churn_model as CM
    tr, va, te = CM.load_frames(); m = CM.fit_models(CM.at_risk(tr), CM.at_risk(va)); ar = CM.at_risk(te); P, _ = CM.predict(m, ar); ar["risk"] = P["lightgbm"]
    ar = ar.merge(d[["customer_id", "cluster"]], on="customer_id"); g = ar.groupby("cluster").risk.agg(["mean", "size"]); prof = prof.join(g["mean"].where(g["size"] >= 30).rename("mean_predicted_churn_risk_payers")).join(g["size"].rename("n_payers_scored"))
    top = ar.sort_values("risk", ascending=False).head(int(len(ar) * .10)); ov = pd.DataFrame([dict(group="top-decile predicted churn risk (payers)", n=len(top), observed_churn_90d=top.churn_90d.mean(), base_churn_90d=ar.churn_90d.mean(),
          lift=top.churn_90d.mean() / ar.churn_90d.mean(), mrr_in_group=top.mrr_usd.sum(), expected_mrr_lost=(top.mrr_usd * top.churn_90d).sum(), share_of_all_churned_mrr=(top.mrr_usd * top.churn_90d).sum() / (ar.mrr_usd * ar.churn_90d).sum())])
    ov.round(4).to_csv(f"{ART}/segmentation_risk_overlay.csv", index=False); print(ov.round(3).to_string(index=False))
    prof = prof.sort_values("share_of_revenue_365", ascending=False); prof.round(4).to_csv(f"{ART}/segmentation_profile.csv")
    pd.set_option("display.width", 250); print(prof[["segment", "n", "share_of_customers", "pct_paying", "median_days_since_activity", "median_active_days_90", "mean_revenue_365", "share_of_revenue_365", "future_active", "payer_churn_90d",
                                                    "free_conversion_90d", "mean_hidden_engagement", "mean_predicted_churn_risk_payers"]].round(3).to_string())
    # comparison with RFM quintiles
    d["rfm_segment"], d["R"], d["F"], d["M"] = rfm_quintiles(d)
    rows = []
    for nm, g in (("dormant rule + kmeans on active (k=%d)" % k, d.cluster), ("RFM quintile rules (%d segments)" % d.rfm_segment.nunique(), d.rfm_segment)):
        rows.append(dict(method=nm, n_segments=g.nunique(), silhouette=np.nan, eta2_future_active=eta_squared(d.future_active, g), eta2_hidden_engagement=eta_squared(d.engagement.fillna(d.engagement.mean()), g),
                         eta2_payer_churn=eta_squared(d[d.is_paying].future_churned, g[d.is_paying]), eta2_free_conversion=eta_squared(d[~d.is_paying].future_converted, g[~d.is_paying])))
    rows[0]["silhouette"] = float(ksel[ksel.chosen].silhouette.iloc[0]); val = pd.DataFrame(rows); val.round(4).to_csv(f"{ART}/segmentation_validity.csv", index=False); print(val.round(4).to_string(index=False))
    print("ARI(kmeans, rfm) =", round(adjusted_rand_score(d.cluster, d.rfm_segment), 3)); print(pd.crosstab(d.segment, d.rfm_segment).to_string())
    d[["customer_id", "cluster", "segment", "rfm_segment"]].to_parquet(f"{ART}/customer_segments.parquet", index=False)
    json.dump(dict(snapshot=S, k=k, rule="two-stage: dormant rule + kmeans on active; highest silhouette among k=4..8 with stability ARI >= 0.90", ari_kmeans_vs_rfm=float(adjusted_rand_score(d.cluster, d.rfm_segment))), open(f"{ART}/segmentation_meta.json", "w"))
    plot(X, d, prof)


def plot(X, d, prof):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    from sklearn.decomposition import PCA
    rng = np.random.default_rng(0); i = rng.choice(len(X), 9000, replace=False); Z = PCA(2, random_state=0).fit_transform(X[i])
    fig, ax = plt.subplots(1, 2, figsize=(14, 5)); segs = sorted(d.segment.unique()); cm = plt.get_cmap("tab10")
    for j, s in enumerate(segs): m = (d.segment.values[i] == s); ax[0].scatter(Z[m, 0], Z[m, 1], s=3, alpha=.5, color=cm(j), label=s)
    ax[0].legend(markerscale=4, fontsize=7); ax[0].set_title("K-Means segments (PCA projection of the 10 standardised features)", fontsize=10)
    p = prof.sort_values("share_of_revenue_365"); x = np.arange(len(p)); ax[1].barh(x - .2, p.share_of_customers * 100, .4, label="% of customers", color="#aec7e8"); ax[1].barh(x + .2, p.share_of_revenue_365 * 100, .4, label="% of trailing-12m revenue", color="#d62728")
    ax[1].set_yticks(x); ax[1].set_yticklabels(p.segment, fontsize=8); ax[1].legend(fontsize=8); ax[1].set_title("Size vs revenue concentration", fontsize=10)
    plt.tight_layout(); plt.savefig(os.path.join(ROOT, "docs", "img", "segmentation.png"), dpi=105)


if __name__ == "__main__":
    main()
