#!/usr/bin/env python3
"""
Phase 8a -- explainable 90-day churn prediction for paying subscriptions.

Design
  unit      : paying subscription active at a snapshot date S;  label: cancelled in (S, S+90]
  split     : TEMPORAL.  train snapshots 2024-06-30 .. 2025-03-31, validation 2025-06-30 (early stopping only), test 2025-09-30
  features  : data <= S only (see snapshot_features.py); annual plans can only churn at renewal and the renewal date is known in advance
  models    : LightGBM, logistic regression, and a 'dumb prior' (base rate by billing cycle x plan)
  metrics   : ROC-AUC, PR-AUC, Brier, lift/recall at top 10%, share of churned MRR captured; reported on ALL rows and on the AT-RISK population
              (renewal inside the horizon), because annual plans outside it cannot churn and inflate every metric
  explain   : gain importance, permutation importance (test), SHAP (global + local), partial dependence.
              IMPORTANCE IS NOT CAUSATION: see feature_impact.py for the causal check against the planted truth.
  python src/churn_model.py
"""
import os, sys, json, warnings
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import snapshot_features as SF
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss, log_loss
warnings.filterwarnings("ignore")
ROOT = SF.ROOT; ART = os.path.join(ROOT, "data", "artifacts")
TRAIN = ["2024-06-30", "2024-09-30", "2024-12-31", "2025-03-31"]; VAL = "2025-06-30"; TEST = "2025-09-30"
CAT = ["plan", "billing_cycle", "country", "segment", "channel", "device"]
NUM = ["seats", "mrr_usd", "tenure_days", "account_age_days", "days_to_next_billing", "sess_30", "sess_31_60", "sess_61_90", "active_days_30",
       "days_since_last_session", "avg_dur_30", "usage_trend", "n_features_90", "feature_events_30", "used_smart_search_90", "used_ai_summary_90", "tickets_30", "tickets_90",
       "billing_tickets_90", "bug_tickets_90", "avg_csat_90", "unresolved_tickets", "failed_charges_90", "refunds_90", "addons_90"]
FEATURES = CAT + NUM


def prep(d, cats=None):
    X = d[FEATURES].copy()
    for c in ["used_smart_search_90", "used_ai_summary_90"]: X[c] = X[c].astype(int)
    for c in CAT: X[c] = pd.Categorical(X[c], categories=(cats[c] if cats else sorted(d[c].unique())))
    return X


def load_frames():
    con = SF.connect(); fr = {S: SF.churn_frame(con, S) for S in TRAIN + [VAL, TEST]}
    tr = pd.concat([fr[S] for S in TRAIN], ignore_index=True); return tr, fr[VAL], fr[TEST]


def at_risk(d):
    """Subscriptions that CAN churn inside the horizon (monthly plans, or annual plans renewing within it). Annual plans mid-term never churn
    (deterministic zero), so they are excluded from training/evaluation and scored 0 by rule."""
    return d[d.renewal_in_horizon == 1].reset_index(drop=True)


def topk(y, p, w=None, frac=.10):
    k = max(1, int(len(y) * frac)); o = np.argsort(-p)[:k]; yy = np.asarray(y); base = yy.mean()
    out = dict(precision_top10=yy[o].mean(), recall_top10=yy[o].sum() / max(yy.sum(), 1), lift_top10=yy[o].mean() / base if base else np.nan)
    if w is not None: w = np.asarray(w); out["mrr_captured_top10"] = (w * yy)[o].sum() / max((w * yy).sum(), 1e-9)
    return out


def evaluate(name, y, p, w, subset, prob=True):
    return dict(model=name, population=subset, n=len(y), base_rate=float(np.mean(y)), roc_auc=roc_auc_score(y, p), pr_auc=average_precision_score(y, p),
                brier=brier_score_loss(y, np.clip(p, 1e-6, 1 - 1e-6)) if prob else np.nan, logloss=log_loss(y, np.clip(p, 1e-6, 1 - 1e-6)) if prob else np.nan, **topk(y, p, w))


def fit_models(tr, va):
    import lightgbm as lgb
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    cats = {c: sorted(pd.concat([tr, va])[c].unique()) for c in CAT}; Xtr, Xva = prep(tr, cats), prep(va, cats)
    gbm = lgb.LGBMClassifier(n_estimators=800, learning_rate=.03, num_leaves=15, min_child_samples=50, subsample=.8, subsample_freq=1, colsample_bytree=.8, reg_lambda=5, random_state=0, verbose=-1)
    gbm.fit(Xtr, tr.churn_90d.astype(int), eval_set=[(Xva, va.churn_90d.astype(int))], eval_metric="binary_logloss", callbacks=[lgb.early_stopping(50, verbose=False)])

    def lr_mat(d, fit=None):
        X = pd.get_dummies(d[FEATURES], columns=CAT).astype(float); X["avg_csat_90"] = X["avg_csat_90"].fillna(3.5)
        if fit is not None: X = X.reindex(columns=fit, fill_value=0.0)
        return X
    Ltr = lr_mat(tr); cols = Ltr.columns; sc = StandardScaler().fit(Ltr); lr = LogisticRegression(C=.3, max_iter=2000).fit(sc.transform(Ltr), tr.churn_90d.astype(int))
    prior = tr.groupby(["billing_cycle", "plan"]).churn_90d.mean()
    return dict(gbm=gbm, cats=cats, lr=(lr, sc, cols, lr_mat), prior=prior)


def predict(models, d):
    X = prep(d, models["cats"]); lr, sc, cols, lm = models["lr"]
    p_prior = np.array([models["prior"].get((b, p), models["prior"].mean()) for b, p in zip(d.billing_cycle, d.plan)])
    return dict(lightgbm=models["gbm"].predict_proba(X)[:, 1], logistic=lr.predict_proba(sc.transform(lm(d, cols)))[:, 1], base_rate_prior=p_prior), X


def shap_values(gbm, X):
    import shap
    sv = shap.TreeExplainer(gbm).shap_values(X); sv = sv[1] if isinstance(sv, list) else sv
    return np.asarray(sv)


def pdp(gbm, X, feature, grid):
    out = []
    for g in grid:
        Z = X.copy(); Z[feature] = g; out.append(gbm.predict_proba(Z)[:, 1].mean())
    return np.array(out)


def oracle_ceiling(tr, va, te):
    """Same protocol, but the model is GIVEN the hidden engagement variable that drives churn in the generator: an upper bound on what the
    observable features could achieve. If the real model is close to it, the limit is the data, not the modelling."""
    import lightgbm as lgb
    lat = pd.read_parquet(os.path.join(ROOT, "data", "ground_truth", "latent_customers.parquet"))[["customer_id", "engagement"]]
    f = lambda d: d.merge(lat, on="customer_id", how="left")
    tr, va, te = f(tr), f(va), f(te); cats = {c: sorted(pd.concat([tr, va])[c].unique()) for c in CAT}
    P = lambda d: prep(d, cats).assign(engagement=d.engagement.values)
    g = lgb.LGBMClassifier(n_estimators=800, learning_rate=.03, num_leaves=15, min_child_samples=50, subsample=.8, subsample_freq=1, colsample_bytree=.8, reg_lambda=5, random_state=0, verbose=-1)
    g.fit(P(tr), tr.churn_90d.astype(int), eval_set=[(P(va), va.churn_90d.astype(int))], callbacks=[lgb.early_stopping(50, verbose=False)])
    return g.predict_proba(P(te))[:, 1]


def main():
    os.makedirs(ART, exist_ok=True); tr0, va0, te0 = load_frames(); tr, va, te = at_risk(tr0), at_risk(va0), at_risk(te0)
    print(f"at-risk rows: train {len(tr)} (rate {tr.churn_90d.mean():.3f}), val {len(va)}, test {len(te)} (rate {te.churn_90d.mean():.3f}); of {len(te0)} active test subscriptions")
    m = fit_models(tr, va); P, Xte = predict(m, te); y = te.churn_90d.values.astype(int); w = te.mrr_usd.values; rows = []
    for k, p in P.items(): rows.append(evaluate(k, y, p, w, "at-risk"))
    rows.append(evaluate("heuristic: usage decline", y, -te.usage_trend.values, w, "at-risk", prob=False))
    po = oracle_ceiling(tr, va, te); rows.append(evaluate("ORACLE (given hidden engagement)", y, po, w, "at-risk"))
    # whole active book: non-at-risk scored 0 by rule
    full = te0.copy(); full["p"] = 0.0; full.loc[full.renewal_in_horizon == 1, "p"] = P["lightgbm"]; rows.append(evaluate("lightgbm + rule (all active subs)", full.churn_90d.astype(int).values, full.p.values, full.mrr_usd.values, "all active"))
    res = pd.DataFrame(rows); res.round(4).to_csv(f"{ART}/churn_model_metrics.csv", index=False); pd.set_option("display.width", 230); print(res.round(3).to_string(index=False))
    # bootstrap CI for test AUC (at-risk) of lightgbm vs logistic vs oracle
    rng = np.random.default_rng(0); ci = {}
    for k, p in list(P.items())[:2] + [("oracle", po)]:
        a = [roc_auc_score(y[i], p[i]) for i in (rng.integers(0, len(y), len(y)) for _ in range(300))]; ci[k] = [float(np.quantile(a, .025)), float(np.quantile(a, .975))]
    json.dump(ci, open(f"{ART}/churn_auc_ci.json", "w"), indent=1); print("AUC 95% CI", {k: [round(x, 3) for x in v] for k, v in ci.items()})
    mask = np.ones(len(te), bool); c = pd.DataFrame({"p": P["lightgbm"], "y": y}); c["decile"] = pd.qcut(c.p.rank(method="first"), 10, labels=False) + 1
    cal = c.groupby("decile").agg(mean_pred=("p", "mean"), observed=("y", "mean"), n=("y", "size")).round(4); cal.to_csv(f"{ART}/churn_calibration.csv"); print(cal.to_string())
    sh = []
    for nm, d in (("train (includes Q2 shock)", tr), ("test", te)):
        g = d[(d.country == "US") & (d.segment == "Enterprise")]; sh.append(dict(period=nm, n_us_ent=len(g), observed_rate=g.churn_90d.mean(), others_rate=d[~((d.country == "US") & (d.segment == "Enterprise"))].churn_90d.mean()))
    g = te[(te.country == "US") & (te.segment == "Enterprise")]; sh[-1]["model_mean_pred_us_ent"] = float(P["lightgbm"][g.index.values].mean()); sh = pd.DataFrame(sh); sh.round(4).to_csv(f"{ART}/churn_shift_us_enterprise.csv", index=False); print(sh.round(3).to_string(index=False))
    # ---- explainability ----
    gbm = m["gbm"]; sv = shap_values(gbm, Xte); imp_shap = pd.Series(np.abs(sv).mean(0), index=FEATURES); imp_gain = pd.Series(gbm.booster_.feature_importance("gain"), index=FEATURES); imp_gain = imp_gain / imp_gain.sum()
    base = roc_auc_score(te.churn_90d.astype(int), P["lightgbm"]); rng = np.random.default_rng(0); perm = {}
    for f in FEATURES:
        d = []
        for _ in range(5):
            Z = Xte.copy(); Z[f] = Z[f].values[rng.permutation(len(Z))]; d.append(base - roc_auc_score(te.churn_90d.astype(int), gbm.predict_proba(Z)[:, 1]))
        perm[f] = np.mean(d)
    imp = pd.DataFrame({"mean_abs_shap": imp_shap, "gain_share": imp_gain, "permutation_auc_drop": pd.Series(perm)}).sort_values("mean_abs_shap", ascending=False); imp.round(5).to_csv(f"{ART}/churn_importance.csv"); print(imp.head(12).round(4).to_string())
    # SHAP direction: correlation between feature value and its SHAP value (monotone drivers)
    dirn = {f: float(pd.Series(Xte[f].astype(float).values).corr(pd.Series(sv[:, i]), method="spearman")) if Xte[f].dtype.name != "category" else np.nan for i, f in enumerate(FEATURES)}
    pd.Series(dirn).round(3).to_csv(f"{ART}/churn_shap_direction.csv", header=["spearman(value, shap)"])
    # local explanations: 5 highest-risk at-risk customers
    idx = np.argsort(-P["lightgbm"])[:5]; loc = []
    for i in idx:
        top = np.argsort(-np.abs(sv[i]))[:4]; loc.append(dict(subscription_id=int(te.subscription_id.iloc[i]), predicted_90d_churn=float(P["lightgbm"][i]), actual=bool(te.churn_90d.iloc[i]),
                                                              drivers="; ".join(f"{FEATURES[j]}={Xte[FEATURES[j]].iloc[i]} ({sv[i, j]:+.2f})" for j in top)))
    pd.DataFrame(loc).round(3).to_csv(f"{ART}/churn_local_explanations.csv", index=False); print(pd.DataFrame(loc).round(3).to_string(index=False, max_colwidth=120))
    pdps = {}
    for f, grid in (("usage_trend", [.25, .5, .75, 1, 1.5, 2, 3]), ("days_since_last_session", [0, 3, 7, 14, 30, 60]), ("tenure_days", [30, 60, 90, 180, 360, 540]), ("n_features_90", [1, 2, 3, 4, 5, 6])):
        pdps[f] = dict(zip(map(str, grid), pdp(gbm, Xte, f, grid).round(4).tolist()))
    json.dump(pdps, open(f"{ART}/churn_pdp.json", "w"), indent=1); print(json.dumps(pdps))
    json.dump(dict(best_iteration=int(gbm.best_iteration_), train_rows=len(tr), test_rows=len(te)), open(f"{ART}/churn_model_meta.json", "w"))
    plot(imp, sv, Xte, pdps)


def plot(imp, sv, X, pdps):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.2)); t = imp.head(10).iloc[::-1]
    ax[0].barh(t.index, t.mean_abs_shap, color="#1f77b4"); ax[0].set_title("SHAP: mean |contribution| to log-odds (test)", fontsize=10)
    t2 = imp.sort_values("permutation_auc_drop", ascending=False).head(10).iloc[::-1]; ax[1].barh(t2.index, t2.permutation_auc_drop, color="#ff7f0e"); ax[1].set_title("Permutation importance: AUC drop (test)", fontsize=10)
    for f, v in list(pdps.items())[:2]: ax[2].plot(list(v.keys()), list(v.values()), marker="o", label=f)
    ax[2].set_title("Partial dependence (at-risk population)", fontsize=10); ax[2].legend(fontsize=8); ax[2].set_ylabel("mean predicted 90-day churn")
    plt.tight_layout(); plt.savefig(os.path.join(ROOT, "docs", "img", "churn_explainability.png"), dpi=105)


if __name__ == "__main__":
    main()
