"""Phase 8 tests: snapshot leakage, churn model, causal check, segmentation, dependency graph. Run: python tests/test_phase8.py"""
import os, sys, json
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import numpy as np, pandas as pd, duckdb
import snapshot_features as SF
import churn_model as CM
import dependency_graph as DG

ROOT = os.path.join(os.path.dirname(__file__), ".."); A = os.path.join(ROOT, "data", "artifacts")


def mini_db(future_rows):
    c = duckdb.connect(":memory:")
    c.execute("""CREATE TABLE regions(region_id INT, country_code VARCHAR); INSERT INTO regions VALUES (1,'US');
    CREATE TABLE products(product_id INT, product_name VARCHAR); INSERT INTO products VALUES (1,'Pro'),(4,'Addon');
    CREATE TABLE customers(customer_id INT, signup_date DATE, region_id INT, segment VARCHAR, acquisition_channel VARCHAR, primary_device VARCHAR);
    INSERT INTO customers VALUES (1,'2024-11-01',1,'SMB','organic_search','desktop');
    CREATE TABLE subscriptions(subscription_id INT, customer_id INT, product_id INT, start_date DATE, end_date DATE, billing_cycle VARCHAR, seats INT, mrr_usd DOUBLE);
    INSERT INTO subscriptions VALUES (1,1,1,'2024-12-01','2025-02-15','monthly',3,36);
    CREATE TABLE sessions(customer_id INT, session_date DATE, session_type VARCHAR, duration_sec INT);
    CREATE TABLE events(customer_id INT, event_name VARCHAR, feature_name VARCHAR, event_ts TIMESTAMP);
    CREATE TABLE support_tickets(customer_id INT, created_ts TIMESTAMP, category VARCHAR, resolved_ts TIMESTAMP, csat INT);
    CREATE TABLE transactions(customer_id INT, txn_date DATE, status VARCHAR, product_id INT);
    INSERT INTO sessions VALUES (1,'2025-01-30','product',100),(1,'2025-01-10','product',300),(1,'2024-12-20','product',200);
    INSERT INTO events VALUES (1,'feature_used','dashboards','2025-01-30 10:00:00'),(1,'feature_used','smart_search','2025-01-12 10:00:00');
    INSERT INTO support_tickets VALUES (1,'2025-01-20 09:00:00','bug','2025-01-21 09:00:00',4);
    INSERT INTO transactions VALUES (1,'2025-01-01','succeeded',1);""")
    if future_rows:
        c.execute("""INSERT INTO sessions VALUES (1,'2025-02-01','product',999),(1,'2025-02-05','product',999),(1,'2025-02-10','product',999);
        INSERT INTO events VALUES (1,'feature_used','ai_summary','2025-02-03 10:00:00'),(1,'feature_used','reports','2025-02-04 10:00:00');
        INSERT INTO support_tickets VALUES (1,'2025-02-02 09:00:00','billing',NULL,1),(1,'2025-02-03 09:00:00','billing',NULL,1);
        INSERT INTO transactions VALUES (1,'2025-02-01','failed',1),(1,'2025-02-02','refunded',1);""")
    return c


def test_features_ignore_everything_after_the_snapshot():
    S = "2025-01-31"; a = SF.churn_frame(mini_db(False), S); b = SF.churn_frame(mini_db(True), S)
    assert len(a) == len(b) == 1
    feat = [c for c in a.columns if c not in ("churn_90d",)]
    pd.testing.assert_frame_equal(a[feat].reset_index(drop=True), b[feat].reset_index(drop=True), check_dtype=False)
    r = a.iloc[0]; assert r.sess_30 == 2 and r.tickets_90 == 1 and r.failed_charges_90 == 0 and bool(r.used_smart_search_90) and not bool(r.used_ai_summary_90)
    assert bool(r.churn_90d) is True                                                       # ends 2025-02-15, inside (S, S+90]


def test_label_window_is_exclusive_of_snapshot_and_inclusive_of_horizon():
    c = mini_db(False); S = "2025-01-31"
    for end, expect in (("2025-01-31", None), ("2025-02-01", True), ("2025-05-01", True), ("2025-05-02", False)):
        c.execute("UPDATE subscriptions SET end_date = CAST(? AS DATE)", [end]); d = SF.churn_frame(c, S)
        if expect is None: assert len(d) == 0                                              # already ended at S: not active
        else: assert bool(d.churn_90d.iloc[0]) is expect, (end, expect)


def test_temporal_split_labels_do_not_overlap_later_snapshots():
    last = lambda s: pd.Timestamp(s) + pd.Timedelta(days=SF.HORIZON)
    assert last(CM.TRAIN[-1]) <= pd.Timestamp(CM.VAL) and last(CM.VAL) <= pd.Timestamp(CM.TEST) and last(CM.TEST) <= pd.Timestamp("2025-12-31")
    assert pd.Timestamp(CM.TRAIN[-1]) < pd.Timestamp(CM.VAL) < pd.Timestamp(CM.TEST)


def test_annual_plans_outside_renewal_window_never_churn():
    con = SF.connect()
    for S in ("2024-12-31", "2025-06-30"):
        d = SF.churn_frame(con, S); assert d[d.renewal_in_horizon == 0].churn_90d.sum() == 0 and (d[d.renewal_in_horizon == 0].billing_cycle == "annual").all()


def test_churn_model_is_honest_and_near_the_ceiling():
    m = pd.read_csv(os.path.join(A, "churn_model_metrics.csv")).set_index("model"); ar = m[m.population == "at-risk"]
    assert ar.loc["lightgbm", "roc_auc"] > ar.loc["base_rate_prior", "roc_auc"] + .02       # features add real signal over the prior
    assert ar.loc["ORACLE (given hidden engagement)", "roc_auc"] - ar.loc["lightgbm", "roc_auc"] < .03     # close to the achievable ceiling
    assert ar.loc["heuristic: usage decline", "roc_auc"] < .55                              # the folk-wisdom heuristic does not work here
    cal = pd.read_csv(os.path.join(A, "churn_calibration.csv")); assert abs(np.average(cal.mean_pred, weights=cal.n) - np.average(cal.observed, weights=cal.n)) < .01


def test_shap_values_are_additive():
    tr, va, te = CM.load_frames(); m = CM.fit_models(CM.at_risk(tr), CM.at_risk(va)); X = CM.prep(CM.at_risk(te).head(300), m["cats"])
    import shap
    ex = shap.TreeExplainer(m["gbm"]); sv = ex.shap_values(X); sv = sv[1] if isinstance(sv, list) else sv; base = np.ravel(ex.expected_value)[-1]
    margin = m["gbm"].predict(X, raw_score=True); assert np.allclose(sv.sum(1) + base, margin, atol=1e-6)


def test_causal_check_separates_real_effect_from_confounded_one():
    f = pd.read_csv(os.path.join(A, "feature_impact.csv")); g = lambda ft, e: f[(f.feature == ft) & (f.estimator == e)].iloc[0]
    assert g("smart_search", "adjusted").ci_high < 1.0 and g("smart_search", "adjusted").risk_ratio < .9      # real protective effect survives adjustment
    assert abs(1 - g("ai_summary", "adjusted").risk_ratio) < abs(1 - g("ai_summary", "naive").risk_ratio)    # adjustment moves the null feature toward 1
    assert abs(1 - g("ai_summary", "oracle_adjusted").risk_ratio) < .05
    assert g("ai_summary", "adjusted").ci_low < 1 < g("ai_summary", "adjusted").ci_high


def test_segmentation_is_a_valid_partition_with_rule_satisfied():
    seg = pd.read_parquet(os.path.join(A, "customer_segments.parquet")); prof = pd.read_csv(os.path.join(A, "segmentation_profile.csv"))
    assert seg.customer_id.is_unique and prof.n.sum() == len(seg) and abs(prof.share_of_customers.sum() - 1) < 1e-3
    ks = pd.read_csv(os.path.join(A, "segmentation_k_selection.csv")); ch = ks[ks.chosen].iloc[0]; assert ch.stability_ari >= .90 and 4 <= ch.k <= 8
    assert ch.silhouette >= ks[(ks.k.between(4, 8)) & (ks.stability_ari >= .9)].silhouette.max() - 1e-9
    assert prof[prof.segment == "Dormant free users"].median_active_days_90.iloc[0] == 0
    v = pd.read_csv(os.path.join(A, "segmentation_validity.csv")); assert v.filter(like="eta2").stack().between(0, 1).all()


def test_dependency_graph_is_a_dag_and_evidence_is_honest():
    import networkx as nx
    g = json.load(open(os.path.join(A, "kpi_graph.json"))); G = nx.DiGraph([(e["parent"], e["child"]) for e in g["edges"]]); assert nx.is_directed_acyclic_graph(G)
    nodes = {n["kpi"] for n in g["nodes"]}; assert all(e["parent"] in nodes and e["child"] in nodes for e in g["edges"])
    assert all(e["relation_type"] in ("identity", "experiment", "observational", "hypothesised") for e in g["edges"])
    assert max(g["identity_checks"].values()) < 0.01 and sum(v < 1e-9 for v in g["identity_checks"].values()) >= 5
    if g["iv"]["first_stage_F"] < 10: assert not any(e["relation_type"] == "experiment" for e in g["edges"])      # weak instrument => no 'experiment' edge
    assert DG.impact("visits", 10)["new_payers"] == 10 and abs(DG.impact("conversion_rate", -20)["customer_acquisition"] + 20) < 1e-9


def test_ceteris_paribus_propagation_overstates_when_quality_shifts():
    g = json.load(open(os.path.join(A, "kpi_graph.json")))["a3_chain"]
    assert g["visits_pct"] > g["payers_pct"] > 0 and g["conversion_rate_pct"] < 0                      # traffic up 56% but payers up less: conversion fell


if __name__ == "__main__":
    fails = 0
    for n, f in sorted((n, f) for n, f in globals().items() if n.startswith("test_")):
        try: f(); print("PASS", n)
        except Exception as ex: fails += 1; print("FAIL", n, "->", repr(ex)[:300])
    sys.exit(1 if fails else 0)
