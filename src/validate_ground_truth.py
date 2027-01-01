#!/usr/bin/env python3
"""Checks that every planted shift / experiment effect / confounding trap is actually visible in the warehouse."""
import os, math, duckdb, pandas as pd

ROOT = os.path.join(os.path.dirname(__file__), "..")
con = duckdb.connect(os.path.join(ROOT, "data", "kpix.duckdb"), read_only=True)
con.execute(f"CREATE TEMP VIEW latent AS SELECT * FROM read_parquet('{ROOT}/data/ground_truth/latent_customers.parquet')")
q = lambda s: con.execute(s).df()
pd.set_option("display.width", 160)
z_p = lambda z: math.erfc(abs(z) / math.sqrt(2))

print("== A1: US Enterprise churn spike (cancellations per active subscription-month) ==")
print(q("""
WITH s AS (SELECT s.start_date, s.end_date, (c.region_id = 1 AND c.segment = 'Enterprise') AS us_ent
           FROM subscriptions s JOIN customers c USING (customer_id)),
m AS (SELECT CAST(unnest(generate_series(DATE '2024-07-01', DATE '2025-10-01', INTERVAL 3 MONTH)) AS DATE) AS qs)
SELECT strftime(qs, '%Y-%m') AS quarter_start, us_ent,
       count(*) FILTER (WHERE start_date < qs AND (end_date IS NULL OR end_date >= qs)) AS active_start,
       count(*) FILTER (WHERE end_date >= qs AND end_date < qs + INTERVAL 3 MONTH) AS cancelled,
       round(1.0 * count(*) FILTER (WHERE end_date >= qs AND end_date < qs + INTERVAL 3 MONTH)
             / nullif(count(*) FILTER (WHERE start_date < qs AND (end_date IS NULL OR end_date >= qs)), 0), 3) AS qtr_cancel_rate
FROM m, s GROUP BY 1, 2 ORDER BY 2 DESC, 1""").to_string(index=False))

print("\n== A2: mobile signup-conversion drop (visit -> signup) ==")
print(q("""
SELECT CASE WHEN session_date BETWEEN '2025-05-01' AND '2025-06-09' THEN '1_pre'
            WHEN session_date BETWEEN '2025-06-10' AND '2025-07-20' THEN '2_incident'
            WHEN session_date BETWEEN '2025-07-21' AND '2025-08-31' THEN '3_post' END AS period, device,
       count(*) AS visits, round(100.0 * count(customer_id) / count(*), 2) AS signup_conv_pct
FROM sessions WHERE session_type = 'acquisition' AND device IN ('mobile', 'desktop')
  AND session_date BETWEEN '2025-05-01' AND '2025-08-31' GROUP BY 1, 2 ORDER BY 2, 1""").to_string(index=False))

print("\n== A3: paid_social blast (visits/day, signup conv, CAC = spend / signups) ==")
print(q("""
WITH v AS (SELECT strftime(session_date, '%Y-%m') AS ym, count(*) AS visits, count(customer_id) AS signups
           FROM sessions WHERE session_type = 'acquisition' AND channel = 'paid_social' GROUP BY 1),
sp AS (SELECT strftime(spend_date, '%Y-%m') AS ym, sum(spend_usd) AS spend FROM marketing_spend ms
       JOIN marketing_campaigns USING (campaign_id) WHERE channel = 'paid_social' GROUP BY 1)
SELECT v.ym, visits, signups, round(100.0 * signups / visits, 2) AS conv_pct, round(spend) AS spend, round(spend / signups, 1) AS cac_per_signup
FROM v JOIN sp USING (ym) WHERE v.ym BETWEEN '2025-05' AND '2025-11' ORDER BY 1""").to_string(index=False))

print("\n== A4: payment outage DE+FR (failed-charge share) ==")
print(q("""
SELECT t.txn_date BETWEEN '2025-11-12' AND '2025-11-14' AS outage_window, c.region_id IN (4, 5) AS de_fr,
       count(*) AS charges, round(100.0 * count(*) FILTER (WHERE t.status = 'failed') / count(*), 1) AS failed_pct
FROM transactions t JOIN customers c USING (customer_id) WHERE t.txn_date BETWEEN '2025-10-15' AND '2025-12-15'
GROUP BY 1, 2 ORDER BY 1, 2""").to_string(index=False))

print("\n== S1: year-end seasonal dip (avg DAU, weekdays only) -- an EXPECTED non-anomaly ==")
print(q("""
WITH d AS (SELECT session_date, count(DISTINCT customer_id) AS dau FROM sessions WHERE session_type <> 'acquisition' GROUP BY 1)
SELECT CASE WHEN session_date BETWEEN '2024-11-25' AND '2024-12-13' THEN '1_before'
            WHEN session_date BETWEEN '2024-12-20' AND '2025-01-02' THEN '2_holiday'
            WHEN session_date BETWEEN '2025-01-06' AND '2025-01-24' THEN '3_after' END AS period, round(avg(dau)) AS avg_dau
FROM d JOIN dates ON date_id = session_date WHERE NOT is_weekend AND session_date BETWEEN '2024-11-25' AND '2025-01-24'
GROUP BY 1 HAVING period IS NOT NULL ORDER BY 1""").to_string(index=False))

print("\n== Causal trap: smart_search (true effect) vs ai_summary (NO effect) -- naive vs engagement-stratified ==")
print("   exposure = used feature in first 30d of paid tenure; outcome = cancelled within window after day 30 (survivors only)")
for f, lo, hi, win in [("smart_search", "2024-10-15", "2025-06-30", 180), ("ai_summary", "2025-05-15", "2025-09-30", 90)]:
    df = q(f"""
    WITH base AS (SELECT s.subscription_id, s.customer_id, s.start_date, s.end_date, l.engagement
                  FROM subscriptions s JOIN latent l USING (customer_id)
                  WHERE s.start_date BETWEEN '{lo}' AND '{hi}' AND s.billing_cycle = 'monthly'
                    AND (s.end_date IS NULL OR s.end_date > s.start_date + 30)),
    adopt AS (SELECT b.subscription_id, bool_or(e.feature_name = '{f}') AS x
              FROM base b LEFT JOIN events e ON e.customer_id = b.customer_id AND e.event_name = 'feature_used'
                   AND e.event_ts >= b.start_date AND e.event_ts < b.start_date + 30 GROUP BY 1)
    SELECT b.engagement, coalesce(a.x, false) AS x, (b.end_date IS NOT NULL AND b.end_date <= b.start_date + {win}) AS churned
    FROM base b JOIN adopt a USING (subscription_id)""")
    df["bin"] = pd.qcut(df.engagement, 3, labels=["low", "mid", "high"])
    nv = df.groupby("x").churned.mean(); st = df.groupby(["bin", "x"], observed=True).churned.mean().unstack()
    print(f"  {f}: adopters={int(df.x.sum())}/{len(df)}  naive churn: adopters {nv[True]:.3f} vs non {nv[False]:.3f}  (diff {100*(nv[True]-nv[False]):+.1f}pp)")
    print("     within engagement tercile (non -> adopter):", {k: f"{r[False]:.3f} -> {r[True]:.3f}" for k, r in st.iterrows()})

print("\n== Experiments: observed vs planted true effect ==")
ex = q("""SELECT e.experiment_id AS id, x.experiment_name AS name,
       count(*) FILTER (WHERE variant = 'control') AS n_c, count(*) FILTER (WHERE variant = 'treatment') AS n_t,
       avg(converted::INT) FILTER (WHERE variant = 'control') AS p_c, avg(converted::INT) FILTER (WHERE variant = 'treatment') AS p_t,
       avg(revenue_30d_usd) FILTER (WHERE variant = 'control') AS rev_c, avg(revenue_30d_usd) FILTER (WHERE variant = 'treatment') AS rev_t
       FROM experiment_events e JOIN experiments x USING (experiment_id) GROUP BY 1, 2 ORDER BY 1""")
truth = {1: .04, 2: .025, 3: 0, 4: .02, 5: .03, 6: 0}
rows = []
for r in ex.itertuples():
    d = r.p_t - r.p_c; se = math.sqrt(r.p_c * (1 - r.p_c) / r.n_c + r.p_t * (1 - r.p_t) / r.n_t)
    srm_z = (r.n_t - (r.n_t + r.n_c) / 2) / math.sqrt((r.n_t + r.n_c) / 4)
    rows.append(dict(id=r.id, name=r.name[:26], n_c=r.n_c, n_t=r.n_t, p_c=round(r.p_c, 3), p_t=round(r.p_t, 3), obs_lift_pp=round(100 * d, 2),
                     true_pp=100 * truth[r.id], p_value=round(z_p(d / se), 4), srm_p=round(z_p(srm_z), 4), rev_per_user_c=round(r.rev_c, 1), rev_per_user_t=round(r.rev_t, 1)))
print(pd.DataFrame(rows).to_string(index=False))
