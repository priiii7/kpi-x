"""
Finalize stage of the data-quality pipeline.

  1. indexes                       created AFTER the bulk load
  2. post-load checks              integrity, one-acquisition-session-per-customer, signups identity, financial reconciliation (raw = loaded + quarantined + duplicates, to the cent)
  3. residual rules                the same rule SQL re-run against the WAREHOUSE tables: what is still wrong after cleaning
  4. detection evaluation          row-level precision/recall of every rule against the generator's defect log (the only place ground truth is used)
  5. impact-weighted score         weights come from a sensitivity analysis: how far each defect class would move a headline KPI if left uncorrected
  6. monitoring                    p-chart on daily violation rates + power curve (what defect rate would the monitor catch?)
"""
import os, re, json
import numpy as np, pandas as pd
from scipy import stats
from dq_rules import RULES, TABLE_VIEW, CONTRACT, EXPECT, TXN_JOINS
import dq_pipeline as P

ART = P.ART; ROOT = P.ROOT
WH = {"raw_customers": "customers", "raw_transactions": "transactions", "raw_sessions": "sessions", "raw_events": "events", "raw_subscriptions": "subscriptions", "raw_support_tickets": "support_tickets",
      "raw_spend": "marketing_spend", "raw_marketing_campaigns": "marketing_campaigns", "raw_experiments": "experiments", "raw_experiment_events": "experiment_events", "raw_regions": "regions", "raw_products": "products", "raw_dates": "dates"}


def to_wh(sql):
    for k in sorted(WH, key=len, reverse=True): sql = re.sub(r"\b" + k + r"\b", WH[k], sql)
    return sql.replace("t._rn", "0")


def q1(con, sql, *a):
    v = con.execute(sql, list(a)).fetchone()[0]
    return float(v) if v is not None and type(v).__name__ == 'Decimal' else v


def run(con):
    os.makedirs(ART, exist_ok=True); out = {}
    P.register(con)                                                  # (re)create the raw views: idempotent, lets the stage be re-run
    _, idx = P.ddl_parts(); con.execute(idx.replace("CREATE INDEX ", "CREATE INDEX IF NOT EXISTS "))
    rr = con.execute("SELECT * FROM dq.rule_results").df(); rec = con.execute("SELECT * FROM dq.reconciliation").df()
    # ---------------- 2. post-load checks ----------------
    chk = []
    def check(name, value, expect=0, note="", tol=1e-6): chk.append(dict(check=name, value=float(value), expected=float(expect), passed=bool(abs(value - expect) < tol), note=note))
    check("row reconciliation: every raw row is loaded, quarantined or a removed duplicate (tables out of balance)", (~rec.balanced).sum())
    for name, fk in [("transactions->customers", "SELECT count(*) FROM transactions t WHERE NOT EXISTS (SELECT 1 FROM customers c WHERE c.customer_id = t.customer_id)"),
                     ("transactions->subscriptions", "SELECT count(*) FROM transactions t WHERE NOT EXISTS (SELECT 1 FROM subscriptions s WHERE s.subscription_id = t.subscription_id)"),
                     ("sessions->customers", "SELECT count(*) FROM sessions t WHERE t.customer_id IS NOT NULL AND NOT EXISTS (SELECT 1 FROM customers c WHERE c.customer_id = t.customer_id)"),
                     ("events->sessions", "SELECT count(*) FROM events t WHERE NOT EXISTS (SELECT 1 FROM sessions s WHERE s.session_id = t.session_id)"),
                     ("events->customers", "SELECT count(*) FROM events t WHERE NOT EXISTS (SELECT 1 FROM customers c WHERE c.customer_id = t.customer_id)"),
                     ("subscriptions->customers", "SELECT count(*) FROM subscriptions t WHERE NOT EXISTS (SELECT 1 FROM customers c WHERE c.customer_id = t.customer_id)")]:
        check(f"referential integrity {name} (orphans)", q1(con, fk))
    check("every customer has exactly one acquisition session (customers violating)", q1(con, "SELECT count(*) FROM customers c WHERE (SELECT count(*) FROM sessions s WHERE s.customer_id = c.customer_id AND s.session_type = 'acquisition') <> 1"))
    gap = con.execute("""WITH a AS (SELECT signup_date d, count(*) n FROM customers GROUP BY 1), b AS (SELECT session_date d, count(customer_id) n FROM sessions WHERE session_type = 'acquisition' GROUP BY 1)
                         SELECT max(abs(a.n - b.n)), max(abs(a.n - b.n) * 1.0 / b.n) FROM a JOIN b USING (d)""").fetchone()
    check("signups identity: customers by signup date = converting acquisition visits by visit date (max daily difference)", float(gap[0] or 0), note="was 0.58% of a day's visits when the loader dropped invalid-duration sessions")
    raw_rev = q1(con, "SELECT sum(amount_usd) FROM raw_transactions"); wh_rev = q1(con, "SELECT sum(amount_usd) FROM transactions")
    qr = q1(con, "SELECT sum(t.amount_usd) FROM raw_transactions t JOIN dq.quarantine q ON q.tbl = 'transactions' AND q.rn = t._rn"); out["revenue_reconciliation"] = dict(raw=raw_rev, loaded=wh_rev, removed=qr)
    check("financial reconciliation: raw amount = loaded + quarantined + removed duplicates (difference in USD)", raw_rev - wh_rev - qr, note=f"raw {raw_rev:,.2f} = loaded {wh_rev:,.2f} + removed {qr:,.2f}", tol=0.005)
    # ---------------- 3. residual rules on the warehouse ----------------
    res = []
    for r in RULES:
        try: n = q1(con, "SELECT count(*) " + to_wh(r.frm)); tot = q1(con, f"SELECT count(*) FROM {WH[TABLE_VIEW[r.table]]}")
        except Exception as ex: n, tot = -1, 0; print("residual rule failed:", r.id, str(ex)[:100])
        res.append(dict(rule=r.id, table=r.table, dimension=r.dimension, severity=r.severity, action=r.action, warehouse_rows=tot, residual_violations=n))
    R = pd.DataFrame(res); R.to_csv(f"{ART}/dq_residual_rules.csv", index=False); con.execute("CREATE OR REPLACE TABLE dq.residual_rules AS SELECT * FROM R")
    fixable = R[R.action.isin(["quarantine", "repair_null", "dedupe"]) & (R.rule != "SPEND_IMPRESSIONS_MISSING")]
    check("residual violations of FIXABLE rules in the warehouse (quarantine / dedupe / repair_null)", fixable.residual_violations.clip(lower=0).sum() + (fixable.residual_violations < 0).sum())
    C = pd.DataFrame(chk); C.to_csv(f"{ART}/dq_post_load_checks.csv", index=False); con.execute("CREATE OR REPLACE TABLE dq.post_load_checks AS SELECT * FROM C")
    # ---------------- 4. detection evaluation vs the defect log ----------------
    dl = os.path.join(ROOT, "data", "ground_truth", "defect_log.parquet"); ev = []
    for r in RULES:
        if r.defect:
            det = set(x[0] for x in con.execute("SELECT DISTINCT key FROM dq.violations WHERE rule = ?", [r.id]).fetchall()); inj = set(x[0] for x in con.execute(f"SELECT DISTINCT key FROM read_parquet('{dl}') WHERE defect = ?", [r.defect]).fetchall())
            tp = len(det & inj); fp = len(det - inj); fn = len(inj - det)
            ev.append(dict(defect=r.defect, rule=r.id, injected_keys=len(inj), detected_keys=len(det), true_positives=tp, false_positives=fp, false_negatives=fn, precision=tp / max(len(det), 1), recall=tp / max(len(inj), 1)))
    E = pd.DataFrame(ev); E.to_csv(f"{ART}/dq_detection_eval.csv", index=False); con.execute("CREATE OR REPLACE TABLE dq.detection_eval AS SELECT * FROM E")
    unexpected = rr[(~rr.rule.isin([r.id for r in RULES if r.defect])) & (rr.violating_rows > 0)][["rule", "violating_rows", "action", "description"]]; unexpected.to_csv(f"{ART}/dq_unexpected_violations.csv", index=False)
    # ---------------- 5. impact-weighted score ----------------
    rev = q1(con, "SELECT sum(amount_usd) FILTER (WHERE status = 'succeeded') FROM transactions"); nsess = q1(con, "SELECT count(*) FROM sessions"); nev = q1(con, "SELECT count(*) FROM events"); ncust = q1(con, "SELECT count(*) FROM customers")
    dur_clean = q1(con, "SELECT avg(duration_sec) FROM sessions WHERE session_type <> 'acquisition'")
    def mean_with(rule):                                           # product-session mean if ONLY this defect class were left in
        return q1(con, f"""SELECT (sum(duration_sec) + (SELECT sum(t.duration_sec) FROM raw_sessions t JOIN dq.violations v ON v.rn = t._rn AND v.rule = '{rule}' WHERE t.session_type <> 'acquisition'))
                           / (count(duration_sec) + (SELECT count(*) FROM raw_sessions t JOIN dq.violations v ON v.rn = t._rn AND v.rule = '{rule}' WHERE t.session_type <> 'acquisition')) FROM sessions WHERE session_type <> 'acquisition'""")
    rev_of = lambda rule: q1(con, f"SELECT coalesce(sum(t.amount_usd) FILTER (WHERE t.status = 'succeeded'), 0) FROM raw_transactions t JOIN dq.violations v ON v.rn = t._rn AND v.rule = '{rule}'")
    imp = []
    def add(cls, kpi, d, handled, residual=0.0, note=""): imp.append(dict(defect_class=cls, kpi_affected=kpi, distortion_if_unfixed=float(d), handled_by=handled, residual_distortion=float(residual), note=note))
    surplus = q1(con, "SELECT coalesce(sum(t.amount_usd) FILTER (WHERE t.status = 'succeeded'), 0) FROM raw_transactions t JOIN dq.quarantine q ON q.tbl = 'transactions' AND q.rn = t._rn AND q.fate = 'duplicate_removed'")
    add("transactions_duplicate", "revenue", surplus / rev, "dedupe (keep the valid copy)")
    add("transactions_negative_amount", "revenue", abs(rev_of("TXN_AMOUNT_NONPOSITIVE")) / rev, "quarantine")
    add("transactions_100x_outlier", "revenue", q1(con, f"SELECT coalesce(sum(t.amount_usd - {EXPECT}) FILTER (WHERE t.status = 'succeeded'), 0) {TXN_JOINS} WHERE t.amount_usd > 3 * {EXPECT}") / rev, "quarantine (price reconciliation)")
    add("transactions_epoch_date", "revenue (period assignment)", rev_of("TXN_DATE_BEFORE_WINDOW") / rev, "quarantine"); add("transactions_future_date", "revenue (period assignment)", rev_of("TXN_DATE_AFTER_WINDOW") / rev, "quarantine")
    add("sessions_impossible_duration", "session duration", abs(mean_with("SESSION_DURATION_IMPOSSIBLE") - dur_clean) / dur_clean, "repair to NULL, visit kept"); add("sessions_negative_duration", "session duration", abs(mean_with("SESSION_DURATION_NONPOSITIVE") - dur_clean) / dur_clean, "repair to NULL, visit kept")
    add("events_duplicate", "events per active customer", q1(con, "SELECT count(*) FROM dq.quarantine WHERE tbl = 'events' AND fate = 'duplicate_removed'") / nev, "dedupe"); add("events_orphan_customer", "events per active customer", q1(con, "SELECT count(*) FROM dq.quarantine WHERE tbl = 'events' AND fate = 'quarantined'") / nev, "quarantine")
    add("customers_duplicate", "signups", q1(con, "SELECT count(*) FROM dq.quarantine WHERE tbl = 'customers'") / ncust, "dedupe")
    reg_raw = q1(con, "SELECT count(*) FROM dq.violations WHERE rule = 'SESSION_REGION_MISSING'") / nsess; reg_res = R[R.rule == "SESSION_REGION_MISSING"].residual_violations.iloc[0] / nsess
    add("sessions_null_region", "country-sliced KPIs (visits, conversion)", reg_raw, "restored from the customer's region", reg_res, "anonymous visits cannot be restored")
    dev = R[R.rule == "SESSION_DEVICE_MISSING"].residual_violations.iloc[0] / nsess; add("sessions_null_device", "device-sliced KPIs (conversion by device)", dev, "none possible: reported as 'unknown'", dev, "tracking loss")
    add("marketing_spend_null_impressions", "none (no KPI uses impressions)", 0.0, "kept as NULL, never imputed"); add("customers_company_size_missing", "none (no KPI uses company_size)", 0.0, "flag only")
    h2 = q1(con, "SELECT sum(spend_usd) FILTER (WHERE _src = 'marketing_spend_2025H2') / sum(spend_usd) FROM raw_spend"); add("schema_drift_spend_column", "marketing spend, CAC, ROI", h2, "contract alias mapping (spend -> spend_usd) + drift log")
    I = pd.DataFrame(imp); I["share_of_total_distortion"] = I.distortion_if_unfixed / I.distortion_if_unfixed.sum(); I.round(6).to_csv(f"{ART}/dq_impact_score.csv", index=False)
    raw_score = 100 * (1 - I.distortion_if_unfixed.sum()); wh_score = 100 * (1 - I.residual_distortion.sum()); gates = bool(C.passed.all())
    score = dict(raw_layer_score=raw_score, warehouse_score=wh_score, gates_passed=gates, n_gates=len(C), method="100 x (1 - sum over defect classes of the relative distortion of the most affected headline KPI if the class were left uncorrected)",
                 dimension_pass_rates_raw={d: float(1 - g.violating_rows.sum() / max(g.rows_checked.sum(), 1)) for d, g in rr.groupby("dimension")},
                 dimension_pass_rates_warehouse={d: float(1 - g.residual_violations.clip(lower=0).sum() / max(g.warehouse_rows.sum(), 1)) for d, g in R.groupby("dimension")}, revenue_reconciliation=out["revenue_reconciliation"])
    json.dump(score, open(f"{ART}/dq_score.json", "w"), indent=1, default=float); con.execute("CREATE OR REPLACE TABLE dq.impact AS SELECT * FROM I")
    sc = pd.DataFrame([dict(layer="raw", score=raw_score, gates_passed=None), dict(layer="warehouse", score=wh_score, gates_passed=gates)]); con.execute("CREATE OR REPLACE TABLE dq.score AS SELECT * FROM sc")
    print(f"DQ score: raw layer {raw_score:.2f}  ->  warehouse {wh_score:.2f}   gates {int(C.passed.sum())}/{len(C)} passed"); print(I[["defect_class", "distortion_if_unfixed", "residual_distortion"]].round(5).to_string(index=False))
    # ---------------- 6. monitoring ----------------
    mon = monitoring(con); json.dump(mon, open(f"{ART}/dq_monitoring.json", "w"), indent=1, default=float)
    # views are only needed during the build: the warehouse file stays self-contained
    for v in set(TABLE_VIEW.values()): con.execute(f"DROP VIEW IF EXISTS {v}")
    print(E.round(4).to_string(index=False)); print(C[["check", "value", "passed"]].to_string(index=False, max_colwidth=100)); print("unexpected:", len(unexpected)); print(json.dumps(mon["summary"], indent=1, default=float))


def monitoring(con):
    feeds = {
        "sessions: invalid duration": ("SELECT CAST(session_ts AS DATE) d, count(*) n FROM raw_sessions GROUP BY 1",
                                       "SELECT CAST(t.session_ts AS DATE) d, count(*) n FROM raw_sessions t JOIN dq.violations v ON v.rn = t._rn AND v.rule IN ('SESSION_DURATION_NONPOSITIVE','SESSION_DURATION_IMPOSSIBLE') GROUP BY 1"),
        "events: orphan customer": ("SELECT CAST(event_ts AS DATE) d, count(*) n FROM raw_events GROUP BY 1", "SELECT CAST(t.event_ts AS DATE) d, count(*) n FROM raw_events t JOIN dq.violations v ON v.rn = t._rn AND v.rule = 'EVENT_ORPHAN_CUSTOMER' GROUP BY 1"),
        "transactions: negative or outlier amount": ("SELECT CAST(txn_ts AS DATE) d, count(*) n FROM raw_transactions WHERE CAST(txn_ts AS DATE) BETWEEN DATE '2024-01-01' AND DATE '2025-12-31' GROUP BY 1",
                                                      "SELECT CAST(t.txn_ts AS DATE) d, count(*) n FROM raw_transactions t JOIN dq.violations v ON v.rn = t._rn AND v.rule IN ('TXN_AMOUNT_NONPOSITIVE','TXN_AMOUNT_OUTLIER_VS_PRICE') WHERE CAST(t.txn_ts AS DATE) BETWEEN DATE '2024-01-01' AND DATE '2025-12-31' GROUP BY 1")}
    summary = {}; power = []; daily = {}
    for name, (tot, bad) in feeds.items():
        d = con.execute(tot).df().merge(con.execute(bad).df(), on="d", how="left", suffixes=("", "_bad")).fillna(0); d["p"] = d.n_bad / d.n; pbar = d.n_bad.sum() / d.n.sum()
        ucl = stats.binom.ppf(1 - stats.norm.sf(3), d.n.astype(int), pbar)                       # EXACT binomial limit: the normal approximation fails when the expected count is < 1
        d["ucl"] = ucl / d.n; d["z"] = (d.p - pbar) / np.sqrt(pbar * (1 - pbar) / d.n); d["alarm"] = d.n_bad > ucl; phi = float(d.z.std())
        summary[name] = dict(days=len(d), p_bar=float(pbar), alarm_days=int(d.alarm.sum()), alarm_rate=float(d.alarm.mean()), nominal_alarm_rate=float(stats.norm.sf(3)), dispersion_phi=phi, median_daily_n=float(d.n.median()))
        nmed = int(d.n.median()); ucl_cnt = stats.binom.ppf(1 - stats.norm.sf(3), nmed, pbar)
        for f in (0.0005, 0.001, 0.0025, 0.005, 0.01, 0.02, 0.05): power.append(dict(feed=name, extra_defect_rate=f, detection_probability=float(stats.binom.sf(ucl_cnt, nmed, min(pbar + f, 1))), median_daily_n=nmed))
        daily[name] = d
    P_ = pd.DataFrame(power); P_.to_csv(f"{ART}/dq_monitoring_power.csv", index=False)
    for name, g in P_.groupby("feed"):
        ok = g[g.detection_probability >= .8]; summary[name]["min_extra_rate_for_80pct_power"] = float(ok.extra_defect_rate.min()) if len(ok) else None
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(13, 4)); d = daily["sessions: invalid duration"]; ax[0].plot(pd.to_datetime(d.d), d.p * 100, lw=.7, color="#444"); ax[0].plot(pd.to_datetime(d.d), d.ucl * 100, color="#d62728", lw=.8, label="3-sigma limit"); ax[0].axhline(summary["sessions: invalid duration"]["p_bar"] * 100, color="#1f77b4", lw=.8)
    ax[0].set_title("p-chart: share of sessions with an invalid duration, by day", fontsize=9); ax[0].set_ylabel("%"); ax[0].legend(fontsize=8)
    for name, g in P_.groupby("feed"): ax[1].plot(g.extra_defect_rate * 100, g.detection_probability, marker="o", label=f"{name} (n/day ~ {int(g.median_daily_n.iloc[0]):,})")
    ax[1].axhline(.8, ls="--", color="#999"); ax[1].set_xscale("log"); ax[1].set_xlabel("extra defect rate injected on one day (%)"); ax[1].set_ylabel("probability the monitor alarms"); ax[1].set_title("Monitoring power", fontsize=9); ax[1].legend(fontsize=7)
    plt.tight_layout(); plt.savefig(os.path.join(ROOT, "docs", "img", "dq_monitoring.png"), dpi=105)
    return dict(summary=summary, power=power)
