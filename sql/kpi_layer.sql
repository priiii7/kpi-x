-- KPI layer: intermediate models (dbt-style). Every base relation exposes the SAME dimension column names
-- (country, segment, channel, device, plan, campaign, feature) so KPIs can be sliced generically.
-- Customer attributes are immutable signup-time attributes => slices are mutually exclusive and additive.
CREATE SCHEMA IF NOT EXISTS kpi;

-- Product catalogue metadata (feature launch dates are known to a real product team).
CREATE OR REPLACE TABLE kpi.dim_feature AS
SELECT * FROM (VALUES
  ('dashboards',    DATE '2024-01-01', TRUE),  ('collaboration', DATE '2024-01-01', FALSE),
  ('reports',       DATE '2024-01-01', FALSE), ('integrations',  DATE '2024-01-01', FALSE),
  ('automation',    DATE '2024-01-01', FALSE), ('api_access',    DATE '2024-01-01', FALSE),
  ('smart_search',  DATE '2024-09-01', FALSE), ('ai_summary',    DATE '2025-05-01', FALSE)
) t(feature, launch_date, is_core);

-- One row per customer-day with any product activity (excludes anonymous acquisition visits).
CREATE OR REPLACE TABLE kpi.daily_activity AS
SELECT DISTINCT customer_id, session_date AS activity_date
FROM sessions WHERE session_type <> 'acquisition' AND customer_id IS NOT NULL;

-- Customer-level facts. Flags are computed as if the observation window were complete; the engine drops
-- cohorts whose window is still open (see `censor_days` in kpi_metadata) instead of using NULL-riddled flags.
CREATE OR REPLACE TABLE kpi.customer_facts AS
WITH sub AS (SELECT customer_id, min(start_date) AS first_paid_date, arg_min(product_id, start_date) AS plan_id
             FROM subscriptions GROUP BY 1),
act AS (SELECT c.customer_id FROM customers c
        JOIN events e ON e.customer_id = c.customer_id AND e.event_name = 'project_created'
         AND e.event_ts >= c.signup_ts AND e.event_ts < c.signup_ts + INTERVAL 7 DAY GROUP BY 1),
ret AS (SELECT c.customer_id FROM customers c
        JOIN kpi.daily_activity a ON a.customer_id = c.customer_id
         AND a.activity_date BETWEEN c.signup_date + 23 AND c.signup_date + 37 GROUP BY 1),
rev AS (SELECT c.customer_id, sum(t.amount_usd) AS rev_90d FROM customers c
        JOIN transactions t ON t.customer_id = c.customer_id AND t.status = 'succeeded'
         AND t.txn_ts < c.signup_ts + INTERVAL 90 DAY GROUP BY 1)
SELECT c.customer_id, c.signup_date,
       r.country_code AS country, c.segment, c.acquisition_channel AS channel, c.primary_device AS device,
       coalesce(p.product_name, 'Free') AS plan, coalesce(mc.campaign_name, 'none') AS campaign,
       (act.customer_id IS NOT NULL) AS activated_7d,                 -- project_created within 7d of signup
       (ret.customer_id IS NOT NULL) AS retained_d30,                 -- any product activity on days 23-37
       (sub.first_paid_date IS NOT NULL AND sub.first_paid_date <= c.signup_date + 30) AS paid_30d,
       coalesce(rev.rev_90d, 0) AS rev_90d                            -- succeeded revenue within 90d of signup
FROM customers c
JOIN regions r ON r.region_id = c.region_id
LEFT JOIN sub ON sub.customer_id = c.customer_id
LEFT JOIN products p ON p.product_id = sub.plan_id
LEFT JOIN marketing_campaigns mc ON mc.campaign_id = c.acquisition_campaign_id
LEFT JOIN act ON act.customer_id = c.customer_id
LEFT JOIN ret ON ret.customer_id = c.customer_id
LEFT JOIN rev ON rev.customer_id = c.customer_id;

-- Subscription-month spine: one row per subscription ACTIVE AT THE START of a month (the churn denominator).
-- Edge case: a subscription that starts and cancels inside the same month is never in a denominator.
CREATE OR REPLACE TABLE kpi.subscription_months AS
WITH m AS (SELECT CAST(unnest(generate_series(DATE '2024-01-01', DATE '2025-12-01', INTERVAL 1 MONTH)) AS DATE) AS month_start)
SELECT m.month_start, s.subscription_id, cf.country, cf.segment, cf.channel, cf.device,
       p.product_name AS plan, cf.campaign, s.mrr_usd,
       (s.end_date IS NOT NULL AND s.end_date >= m.month_start AND s.end_date < m.month_start + INTERVAL 1 MONTH) AS churned
FROM m
JOIN subscriptions s ON s.start_date < m.month_start AND (s.end_date IS NULL OR s.end_date >= m.month_start)
JOIN kpi.customer_facts cf ON cf.customer_id = s.customer_id
JOIN products p ON p.product_id = s.product_id;

-- Feature adoption grid: active customer-months x features available that month, plus one '__any_advanced__' row.
CREATE OR REPLACE TABLE kpi.feature_adoption AS
WITH am AS (SELECT DISTINCT customer_id, CAST(date_trunc('month', activity_date) AS DATE) AS month_start FROM kpi.daily_activity),
fu AS (SELECT DISTINCT customer_id, CAST(date_trunc('month', event_ts) AS DATE) AS month_start, feature_name AS feature
       FROM events WHERE event_name = 'feature_used' AND feature_name IS NOT NULL),
grid AS (SELECT am.customer_id, am.month_start, f.feature FROM am CROSS JOIN kpi.dim_feature f
         WHERE f.launch_date < am.month_start + INTERVAL 1 MONTH),
adv AS (SELECT DISTINCT fu.customer_id, fu.month_start FROM fu JOIN kpi.dim_feature f USING (feature) WHERE NOT f.is_core),
rows_ AS (
  SELECT g.customer_id, g.month_start, g.feature, (fu.customer_id IS NOT NULL) AS used
  FROM grid g LEFT JOIN fu ON fu.customer_id = g.customer_id AND fu.month_start = g.month_start AND fu.feature = g.feature
  UNION ALL
  SELECT am.customer_id, am.month_start, '__any_advanced__', (adv.customer_id IS NOT NULL)
  FROM am LEFT JOIN adv ON adv.customer_id = am.customer_id AND adv.month_start = am.month_start)
SELECT r.month_start, r.feature, cf.country, cf.segment, cf.channel, cf.device, cf.plan, r.used
FROM rows_ r JOIN kpi.customer_facts cf ON cf.customer_id = r.customer_id;

-- ---------- base views (column `d` = event date) ----------
CREATE OR REPLACE VIEW kpi.v_revenue AS
SELECT t.txn_date AS d, t.status, t.amount_usd, t.cogs_usd, t.customer_id,
       cf.country, cf.segment, cf.channel, cf.device, cf.plan, cf.campaign
FROM transactions t JOIN kpi.customer_facts cf ON cf.customer_id = t.customer_id;

CREATE OR REPLACE VIEW kpi.v_visits AS
SELECT s.session_date AS d, s.customer_id, coalesce(r.country_code, 'unknown') AS country,
       coalesce(s.device, 'unknown') AS device, s.channel, coalesce(mc.campaign_name, 'none') AS campaign
FROM sessions s
LEFT JOIN regions r ON r.region_id = s.region_id
LEFT JOIN marketing_campaigns mc ON mc.campaign_id = s.campaign_id
WHERE s.session_type = 'acquisition';

CREATE OR REPLACE VIEW kpi.v_product_sessions AS
SELECT s.session_date AS d, s.duration_sec, s.customer_id, cf.country, cf.segment, cf.channel,
       coalesce(s.device, 'unknown') AS device, cf.plan, cf.campaign          -- device = SESSION device here
FROM sessions s JOIN kpi.customer_facts cf ON cf.customer_id = s.customer_id
WHERE s.session_type <> 'acquisition';

CREATE OR REPLACE VIEW kpi.v_activity AS
SELECT a.activity_date AS d, a.customer_id, cf.country, cf.segment, cf.channel, cf.device, cf.plan, cf.campaign
FROM kpi.daily_activity a JOIN kpi.customer_facts cf ON cf.customer_id = a.customer_id;

CREATE OR REPLACE VIEW kpi.v_cohort AS SELECT signup_date AS d, * FROM kpi.customer_facts;

CREATE OR REPLACE VIEW kpi.v_spend AS
SELECT ms.spend_date AS d, ms.spend_usd, ms.clicks, mc.channel, mc.campaign_name AS campaign
FROM marketing_spend ms JOIN marketing_campaigns mc ON mc.campaign_id = ms.campaign_id;
