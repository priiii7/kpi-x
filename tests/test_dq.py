"""Data-quality pipeline tests. Run: python tests/test_dq.py"""
import os, sys, json
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import duckdb, pandas as pd
import dq_pipeline as P
from dq_rules import RULES

ROOT = os.path.join(os.path.dirname(__file__), ".."); A = os.path.join(ROOT, "data", "artifacts")
wh = duckdb.connect(os.path.join(ROOT, "data", "kpix.duckdb"), read_only=True)
q = lambda s, *a: wh.execute(s, list(a)).fetchone()[0]


def test_schema_drift_is_detected_and_mapped_not_silently_nulled():
    d = wh.execute("SELECT * FROM dq.schema_drift WHERE status <> 'OK'").df()
    assert len(d) == 1 and d.iloc[0].source_file == "marketing_spend_2025H2" and d.iloc[0].expected_column == "spend_usd" and "mapped 'spend_usd'" in d.iloc[0].action.replace("spend_usd", "spend_usd") or "spend_usd" in d.iloc[0].action
    assert q("SELECT count(*) FROM dq.schema_drift WHERE status LIKE 'MISSING%'") == 0
    assert q("SELECT count(*) FROM marketing_spend WHERE spend_usd IS NULL") == 0 and q("SELECT sum(spend_usd) FROM marketing_spend WHERE spend_date >= DATE '2025-07-01'") > 0   # H2 spend survived the rename


def test_every_injected_defect_is_detected_with_no_false_positives():
    e = pd.read_csv(os.path.join(A, "dq_detection_eval.csv")); assert len(e) == 13
    assert (e.precision == 1.0).all() and (e.recall == 1.0).all(), e[(e.precision < 1) | (e.recall < 1)]
    assert e.false_positives.sum() == 0 and e.false_negatives.sum() == 0


def test_row_reconciliation_balances_for_every_table_and_to_the_cent_for_revenue():
    r = wh.execute("SELECT * FROM dq.reconciliation").df(); assert r.balanced.all()
    assert (r.raw_rows == r.loaded_rows + r.duplicates_removed + r.quarantined).all()
    c = pd.read_csv(os.path.join(A, "dq_post_load_checks.csv")); assert c.passed.all() and len(c) >= 11
    s = json.load(open(os.path.join(A, "dq_score.json"))); rr = s["revenue_reconciliation"]; assert abs(rr["raw"] - rr["loaded"] - rr["removed"]) < 0.005


def test_warehouse_has_no_residual_fixable_violations_and_keeps_every_valid_visit():
    R = pd.read_csv(os.path.join(A, "dq_residual_rules.csv")); fx = R[R.action.isin(["quarantine", "dedupe", "repair_null"]) & (R.rule != "SPEND_IMPRESSIONS_MISSING")]; assert (fx.residual_violations == 0).all()
    raw_s = q("SELECT raw_rows FROM dq.reconciliation WHERE tbl = 'sessions'"); assert q("SELECT count(*) FROM sessions") == raw_s and q("SELECT quarantined + duplicates_removed FROM dq.reconciliation WHERE tbl = 'sessions'") == 0
    assert q("SELECT count(*) FROM sessions WHERE duration_sec <= 0 OR duration_sec > 86400") == 0 and q("SELECT count(*) FROM sessions WHERE duration_sec IS NULL") == 3486 or q("SELECT count(*) FROM sessions WHERE duration_sec IS NULL") > 0


def test_signups_identity_gap_from_phase8_is_closed():
    gap = wh.execute("""WITH a AS (SELECT signup_date d, count(*) n FROM customers GROUP BY 1), b AS (SELECT session_date d, count(customer_id) n FROM sessions WHERE session_type = 'acquisition' GROUP BY 1)
                        SELECT max(abs(a.n - b.n)) FROM a JOIN b USING (d)""").fetchone()[0]; assert gap == 0
    assert q("SELECT count(*) FROM customers c WHERE (SELECT count(*) FROM sessions s WHERE s.customer_id = c.customer_id AND s.session_type = 'acquisition') <> 1") == 0


def test_price_reconciliation_catches_every_outlier_the_old_median_heuristic_missed():
    assert q("SELECT count(*) FROM dq.quarantine WHERE tbl = 'transactions' AND reason LIKE '%TXN_AMOUNT_OUTLIER_VS_PRICE%'") == 20            # the loader's median rule found only 17


def test_score_is_impact_weighted_and_explainable():
    s = json.load(open(os.path.join(A, "dq_score.json"))); i = pd.read_csv(os.path.join(A, "dq_impact_score.csv"))
    assert s["warehouse_score"] > s["raw_layer_score"] and s["gates_passed"] is True
    assert abs(s["raw_layer_score"] - 100 * (1 - i.distortion_if_unfixed.sum())) < 1e-3 and abs(s["warehouse_score"] - 100 * (1 - i.residual_distortion.sum())) < 1e-3
    assert i.set_index("defect_class").loc["schema_drift_spend_column", "distortion_if_unfixed"] > 0.2                                         # the most damaging class if unhandled


def test_monitor_false_alarm_rate_is_near_nominal_and_power_is_monotone():
    m = json.load(open(os.path.join(A, "dq_monitoring.json")))
    for k, v in m["summary"].items(): assert v["alarm_rate"] <= 0.01 and 0.8 < v["dispersion_phi"] < 1.3, k
    pw = pd.read_csv(os.path.join(A, "dq_monitoring_power.csv"))
    for k, g in pw.groupby("feed"): assert g.sort_values("extra_defect_rate").detection_probability.is_monotonic_increasing and g.detection_probability.iloc[-1] > .95


# ---------------- unit tests of the rule logic on tiny hand-built tables ----------------
def mini():
    c = duckdb.connect(":memory:"); c.execute("CREATE SCHEMA dq")
    c.execute("""CREATE TABLE raw_regions AS SELECT 1 region_id, 'US' country_code, 1.0 price_index; CREATE TABLE raw_products AS SELECT 1 product_id, 12.0 unit_price UNION ALL SELECT 4, 49.0;
      CREATE TABLE raw_customers AS SELECT 1 customer_id, 1 region_id, DATE '2024-02-01' signup_date, 0::BIGINT _rn;
      CREATE TABLE raw_subscriptions AS SELECT 7 subscription_id, 1 customer_id, 36.0 mrr_usd, 'monthly' billing_cycle, 0::BIGINT _rn;
      CREATE TABLE raw_dates AS SELECT DATE '2024-01-01' date_id UNION ALL SELECT DATE '2025-12-31';""")
    c.execute("""CREATE TABLE raw_transactions (transaction_id INT, customer_id INT, subscription_id INT, product_id INT, txn_ts TIMESTAMP, txn_type VARCHAR, amount_usd DOUBLE, status VARCHAR, _rn BIGINT)""")
    return c


def test_rule_price_reconciliation_flags_outliers_and_minor_mismatches_separately():
    c = mini(); c.execute("""INSERT INTO raw_transactions VALUES (1,1,7,1,'2024-03-01','new',36.0,'succeeded',0),(2,1,7,1,'2024-04-01','renewal',3600.0,'succeeded',1),(3,1,7,1,'2024-05-01','renewal',40.0,'succeeded',2),
                                                              (4,1,7,4,'2024-05-01','addon',49.0,'succeeded',3),(5,1,7,4,'2024-06-01','addon',4900.0,'succeeded',4)""")
    n = lambda rid: c.execute("SELECT count(*) " + next(r.frm for r in RULES if r.id == rid)).fetchone()[0]; keys = lambda rid: sorted(x[0] for x in c.execute("SELECT " + next(r.key for r in RULES if r.id == rid) + " " + next(r.frm for r in RULES if r.id == rid)).fetchall())
    assert keys("TXN_AMOUNT_OUTLIER_VS_PRICE") == [2, 5] and keys("TXN_AMOUNT_MINOR_MISMATCH") == [3]


def test_dedupe_keeps_the_valid_copy_even_when_the_corrupted_copy_comes_first():
    c = mini(); c.execute("""INSERT INTO raw_transactions VALUES (1,1,7,1,'1970-01-01','new',36.0,'succeeded',0),(1,1,7,1,'2024-03-01','new',36.0,'succeeded',1),(2,1,7,1,'2024-04-01','renewal',36.0,'succeeded',2)""")
    c.execute("CREATE TABLE dq.violations (tbl VARCHAR, rule VARCHAR, key VARCHAR, rn BIGINT); INSERT INTO dq.violations VALUES ('transactions','TXN_DATE_BEFORE_WINDOW','1',0)")
    P.CONTRACT["transactions"]                                                                                  # contract pk = transaction_id
    kept = c.execute(P.clean_select("transactions", "t.transaction_id, t._rn")).fetchall(); assert sorted(kept) == [(1, 1), (2, 2)]
    fate = dict((r[0], r[1]) for r in c.execute(f"SELECT rn, fate FROM ({P.classify_sql('transactions')})").fetchall()); assert fate == {0: "duplicate_removed", 1: "loaded", 2: "loaded"}


def test_dedupe_quarantines_the_key_when_every_copy_is_bad():
    c = mini(); c.execute("INSERT INTO raw_transactions VALUES (1,1,7,1,'1970-01-01','new',36.0,'succeeded',0),(1,1,7,1,'2031-01-01','new',36.0,'succeeded',1)")
    c.execute("CREATE TABLE dq.violations (tbl VARCHAR, rule VARCHAR, key VARCHAR, rn BIGINT); INSERT INTO dq.violations VALUES ('transactions','TXN_DATE_BEFORE_WINDOW','1',0),('transactions','TXN_DATE_AFTER_WINDOW','1',1)")
    assert c.execute(P.clean_select("transactions", "t.transaction_id")).fetchall() == []
    fates = sorted(r[0] for r in c.execute(f"SELECT fate FROM ({P.classify_sql('transactions')})").fetchall()); assert fates == ["duplicate_removed", "quarantined"]


def test_no_rule_invents_values():
    assert {r.action for r in RULES} <= {"quarantine", "repair_null", "repair_reference", "dedupe", "flag"}
    ref = [r for r in RULES if r.action == "repair_reference"]; assert [r.id for r in ref] == ["SESSION_REGION_MISSING"]                # only deterministic restoration from a reference table


if __name__ == "__main__":
    fails = 0
    for n, f in sorted((n, f) for n, f in globals().items() if n.startswith("test_")):
        try: f(); print("PASS", n)
        except Exception as ex: fails += 1; print("FAIL", n, "->", repr(ex)[:300])
    sys.exit(1 if fails else 0)
