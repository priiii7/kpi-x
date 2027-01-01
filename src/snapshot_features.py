#!/usr/bin/env python3
"""
Snapshot feature builders shared by churn prediction and segmentation.

RULE: every feature at snapshot S uses rows with date <= S only. Labels use (S, S+90]. Static attributes (plan, seats, segment, channel...) are
known at signup/purchase. Nothing derived from subscriptions.end_date / status is ever a feature.
"""
import os
import duckdb, numpy as np, pandas as pd

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
DB = os.path.join(ROOT, "data", "kpix.duckdb")
HORIZON = 90


def connect(read_only=True): return duckdb.connect(DB, read_only=read_only)


def churn_frame(con, S, horizon=HORIZON, label=True):
    """One row per PAYING subscription active at S. Features from data <= S; label = cancelled in (S, S+horizon]."""
    sql = f"""
    WITH subs AS (
      SELECT s.subscription_id, s.customer_id, s.start_date, s.end_date, s.billing_cycle, s.seats, s.mrr_usd, p.product_name AS plan,
             r.country_code AS country, c.segment, c.acquisition_channel AS channel, c.primary_device AS device, c.signup_date,
             CASE WHEN s.billing_cycle = 'annual' THEN 360 ELSE 30 END AS cyc
      FROM subscriptions s JOIN customers c USING (customer_id) JOIN regions r ON r.region_id = c.region_id JOIN products p ON p.product_id = s.product_id
      WHERE s.start_date <= DATE '{S}' AND (s.end_date IS NULL OR s.end_date > DATE '{S}')),
    cust AS (SELECT DISTINCT customer_id FROM subs),
    sess AS (
      SELECT customer_id,
        count(*) FILTER (WHERE session_date > DATE '{S}' - 30) AS sess_30,
        count(*) FILTER (WHERE session_date > DATE '{S}' - 60 AND session_date <= DATE '{S}' - 30) AS sess_31_60,
        count(*) FILTER (WHERE session_date <= DATE '{S}' - 60) AS sess_61_90,
        count(DISTINCT session_date) FILTER (WHERE session_date > DATE '{S}' - 30) AS active_days_30,
        date_diff('day', max(session_date), DATE '{S}') AS days_since_last_session,
        avg(duration_sec) FILTER (WHERE session_date > DATE '{S}' - 30) AS avg_dur_30
      FROM sessions WHERE customer_id IN (SELECT customer_id FROM cust) AND session_type <> 'acquisition'
        AND session_date <= DATE '{S}' AND session_date > DATE '{S}' - 90 GROUP BY 1),
    feat AS (
      SELECT customer_id, count(DISTINCT feature_name) AS n_features_90,
             count(*) FILTER (WHERE event_ts > DATE '{S}' - 30) AS feature_events_30,
             coalesce(bool_or(feature_name = 'smart_search'), false) AS used_smart_search_90, coalesce(bool_or(feature_name = 'ai_summary'), false) AS used_ai_summary_90
      FROM events WHERE customer_id IN (SELECT customer_id FROM cust) AND event_name = 'feature_used'
        AND event_ts < DATE '{S}' + 1 AND event_ts >= DATE '{S}' - 89 GROUP BY 1),
    tick AS (
      SELECT customer_id, count(*) FILTER (WHERE created_ts >= DATE '{S}' - 29) AS tickets_30, count(*) AS tickets_90,
             count(*) FILTER (WHERE category = 'billing') AS billing_tickets_90, count(*) FILTER (WHERE category = 'bug') AS bug_tickets_90,
             avg(csat) AS avg_csat_90, count(*) FILTER (WHERE resolved_ts IS NULL OR resolved_ts >= DATE '{S}' + 1) AS unresolved_tickets
      FROM support_tickets WHERE customer_id IN (SELECT customer_id FROM cust) AND created_ts < DATE '{S}' + 1 AND created_ts >= DATE '{S}' - 89 GROUP BY 1),
    tx AS (
      SELECT customer_id, count(*) FILTER (WHERE status = 'failed') AS failed_charges_90, count(*) FILTER (WHERE status = 'refunded') AS refunds_90,
             count(DISTINCT product_id) FILTER (WHERE product_id >= 4) AS addons_90
      FROM transactions WHERE customer_id IN (SELECT customer_id FROM cust) AND txn_date <= DATE '{S}' AND txn_date > DATE '{S}' - 90 GROUP BY 1)
    SELECT subs.subscription_id, subs.customer_id, subs.plan, subs.billing_cycle, subs.seats, subs.mrr_usd, subs.country, subs.segment, subs.channel, subs.device,
           date_diff('day', subs.start_date, DATE '{S}') AS tenure_days,
           date_diff('day', subs.signup_date, DATE '{S}') AS account_age_days,
           subs.cyc - (date_diff('day', subs.start_date, DATE '{S}') % subs.cyc) AS days_to_next_billing,
           coalesce(sess_30, 0) AS sess_30, coalesce(sess_31_60, 0) AS sess_31_60, coalesce(sess_61_90, 0) AS sess_61_90,
           coalesce(active_days_30, 0) AS active_days_30, coalesce(days_since_last_session, 90) AS days_since_last_session, coalesce(avg_dur_30, 0) AS avg_dur_30,
           coalesce(n_features_90, 0) AS n_features_90, coalesce(feature_events_30, 0) AS feature_events_30,
           coalesce(used_smart_search_90, false) AS used_smart_search_90, coalesce(used_ai_summary_90, false) AS used_ai_summary_90,
           coalesce(tickets_30, 0) AS tickets_30, coalesce(tickets_90, 0) AS tickets_90, coalesce(billing_tickets_90, 0) AS billing_tickets_90,
           coalesce(bug_tickets_90, 0) AS bug_tickets_90, avg_csat_90, coalesce(unresolved_tickets, 0) AS unresolved_tickets,
           coalesce(failed_charges_90, 0) AS failed_charges_90, coalesce(refunds_90, 0) AS refunds_90, coalesce(addons_90, 0) AS addons_90,
           {"(subs.end_date IS NOT NULL AND subs.end_date <= DATE '" + S + "' + " + str(horizon) + ") AS churn_90d," if label else ""}
           DATE '{S}' AS snapshot
    FROM subs LEFT JOIN sess USING (customer_id) LEFT JOIN feat USING (customer_id) LEFT JOIN tick USING (customer_id) LEFT JOIN tx USING (customer_id)"""
    d = con.execute(sql).df()
    d["usage_trend"] = (d.sess_30 + 1) / (d.sess_31_60 + d.sess_61_90 / 2 + 1)        # >1 growing, <1 declining
    d["renewal_in_horizon"] = (d.days_to_next_billing <= horizon).astype(int)
    d["snapshot"] = pd.to_datetime(d.snapshot)
    return d


def customer_snapshot(con, S):
    """One row per customer signed up on or before S (free and paying): RFM + behaviour features, all from data <= S."""
    sql = f"""
    WITH base AS (SELECT c.customer_id, c.signup_date, c.segment, c.acquisition_channel AS channel, c.primary_device AS device, r.country_code AS country
                  FROM customers c JOIN regions r USING (region_id) WHERE c.signup_date <= DATE '{S}'),
    act AS (SELECT customer_id, date_diff('day', max(activity_date), DATE '{S}') AS days_since_activity, count(*) FILTER (WHERE activity_date > DATE '{S}' - 90) AS active_days_90
            FROM kpi.daily_activity WHERE activity_date <= DATE '{S}' GROUP BY 1),
    ses AS (SELECT customer_id, count(*) AS sessions_90, avg(duration_sec) AS avg_dur_90 FROM sessions
            WHERE session_type <> 'acquisition' AND session_date <= DATE '{S}' AND session_date > DATE '{S}' - 90 AND customer_id IS NOT NULL GROUP BY 1),
    ft AS (SELECT customer_id, count(DISTINCT feature_name) FILTER (WHERE event_name = 'feature_used') AS n_features_90,
                  count(*) FILTER (WHERE event_name = 'upgrade_viewed') AS upgrade_views_90
           FROM events WHERE event_ts < DATE '{S}' + 1 AND event_ts >= DATE '{S}' - 89 GROUP BY 1),
    tk AS (SELECT customer_id, count(*) AS tickets_90 FROM support_tickets WHERE created_ts < DATE '{S}' + 1 AND created_ts >= DATE '{S}' - 89 GROUP BY 1),
    rev AS (SELECT customer_id, sum(amount_usd) FILTER (WHERE status = 'succeeded') AS revenue_365 FROM transactions WHERE txn_date <= DATE '{S}' AND txn_date > DATE '{S}' - 365 GROUP BY 1),
    sub AS (SELECT s.customer_id, p.product_name AS plan, s.mrr_usd FROM subscriptions s JOIN products p USING (product_id)
            WHERE s.start_date <= DATE '{S}' AND (s.end_date IS NULL OR s.end_date > DATE '{S}'))
    SELECT b.*, date_diff('day', b.signup_date, DATE '{S}') AS tenure_days,
           coalesce(a.days_since_activity, date_diff('day', b.signup_date, DATE '{S}')) AS days_since_activity, coalesce(a.active_days_90, 0) AS active_days_90,
           coalesce(s.sessions_90, 0) AS sessions_90, coalesce(s.avg_dur_90, 0) AS avg_dur_90, coalesce(f.n_features_90, 0) AS n_features_90,
           coalesce(f.upgrade_views_90, 0) AS upgrade_views_90, coalesce(t.tickets_90, 0) AS tickets_90, coalesce(r.revenue_365, 0) AS revenue_365,
           coalesce(u.mrr_usd, 0) AS mrr_usd, coalesce(u.plan, 'Free') AS plan, (u.customer_id IS NOT NULL) AS is_paying
    FROM base b LEFT JOIN act a USING (customer_id) LEFT JOIN ses s USING (customer_id) LEFT JOIN ft f USING (customer_id)
    LEFT JOIN tk t USING (customer_id) LEFT JOIN rev r USING (customer_id) LEFT JOIN sub u USING (customer_id)"""
    return con.execute(sql).df()
