# KPI Catalog

_Generated from `kpi.kpi_metadata` by `python src/kpi_engine.py catalog`. Do not edit by hand._

**Thresholds.** Every KPI starts with `warn_z = 2`, `crit_z = 3` (robust z-score vs a trailing baseline; about 5% and 0.3% two-sided false-alarm rates under normal noise). These are *starting points, not findings*: Phase 5 calibrates them by precision/recall against the planted anomalies and by sensitivity analysis. `min_denominator` suppresses alerts on slices too small to be reliable (binomial standard error ~ 1/sqrt(n)).

**Slicing.** Dimension values are immutable per customer (signup-time attributes), so one-way slices are mutually exclusive and numerators/denominators add up to the total. This is what makes contribution-based root-cause analysis valid.

| KPI | Unit | Grain | Type | Direction | Dimensions |
|---|---|---|---|---|---|
| `revenue` | usd | day/month | additive | higher is better | country, segment, channel, device, plan, campaign |
| `dau` | count | day | distinct | higher is better | country, segment, channel, device, plan, campaign |
| `mau` | count | month | distinct | higher is better | country, segment, channel, device, plan, campaign |
| `arpu` | usd | month | derived | higher is better | country, segment, channel, device, plan, campaign |
| `conversion_rate` | pct | day/month | ratio | higher is better | country, device, channel, campaign |
| `paid_conversion_rate` | pct | day/month | ratio | higher is better | country, segment, channel, device, campaign |
| `retention` | pct | day/month | ratio | higher is better | country, segment, channel, device, plan, campaign |
| `churn` | pct | month | ratio | lower is better | country, segment, channel, device, plan, campaign |
| `cac` | usd | day/month | derived | lower is better | channel, campaign |
| `ltv` | usd | month | derived | higher is better | country, segment, channel, device, plan, campaign |
| `aov` | usd | day/month | ratio | higher is better | country, segment, channel, device, plan, campaign |
| `gross_margin` | pct | day/month | ratio | higher is better | country, segment, channel, device, plan, campaign |
| `session_duration` | seconds | day/month | ratio | higher is better | country, segment, channel, device, plan, campaign |
| `activation_rate` | pct | day/month | ratio | higher is better | country, segment, channel, device, campaign |
| `feature_adoption` | pct | month | ratio | higher is better | country, segment, channel, device, plan, feature |
| `customer_acquisition` | count | day/month | additive | higher is better | country, segment, channel, device, campaign |
| `marketing_roi` | ratio | day/month | derived | higher is better | channel, campaign |
| `visits` | count | day/month | additive | higher is better | country, device, channel, campaign |
| `mrr_churn` | pct | month | ratio | lower is better | country, segment, channel, device, plan, campaign |
| `marketing_spend` | usd | day/month | additive | lower is better | channel, campaign |
| `new_paying_customers_paid` | count | day/month | additive | higher is better | channel, campaign |
| `cohort_revenue_90d_paid` | usd | day/month | additive | higher is better | channel, campaign |
| `avg_mrr` | usd | month | ratio | higher is better | country, segment, channel, device, plan, campaign |

## Headline KPIs

### Revenue (`revenue`)

- **Business meaning:** Cash collected from successful charges (plans + add-ons). The top-line outcome every other KPI ultimately feeds.
- **Formula:** `SUM(amount_usd) over transactions with status = 'succeeded'`
- **Numerator:** `sum(amount_usd) FILTER (WHERE status = 'succeeded')`
- **Denominator:** `1 (value = numerator)`
- **Grain:** day, month
- **Dimensions:** country, segment, channel, device, plan, campaign
- **Thresholds:** warn z>=2, critical z>=3 (higher is better); ignore slices with denominator < 30
- **Interpretation:** Compare with the same weekday/season, not the previous day. A drop confined to one slice points to an operational cause (payments, churn); a broad drop points to demand.
- **Caveats:** Annual plans are billed up-front, so revenue is lumpy for Enterprise; use MRR-based KPIs (LTV, churn) for recurring health. Failed charges are excluded, so a payment outage appears as a revenue drop.

SQL (generated, `month` grain, total):

```sql
SELECT period_start, numerator, denominator, numerator AS value FROM (
  SELECT CAST(date_trunc('month', d) AS DATE) AS period_start, coalesce(sum(amount_usd) FILTER (WHERE status = 'succeeded'), 0) AS numerator, CAST(NULL AS DOUBLE) AS denominator
  FROM kpi.v_revenue
  GROUP BY 1)
```

### Daily Active Users (`dau`)

- **Business meaning:** Distinct customers with at least one product session (onboarding, product or conversion) on the day.
- **Formula:** `COUNT(DISTINCT customer_id) over product activity per day`
- **Numerator:** `count(DISTINCT customer_id)`
- **Denominator:** `1 (value = numerator)`
- **Grain:** day
- **Dimensions:** country, segment, channel, device, plan, campaign
- **Thresholds:** warn z>=2, critical z>=3 (higher is better); ignore slices with denominator < 30
- **Interpretation:** Weekday-heavy B2B product: weekends run ~45% lower and the Dec 20-Jan 2 slowdown is expected. Evaluate against a seasonal baseline.
- **Caveats:** Distinct counts are additive across slices only because slice attributes are immutable per customer. Session-level device would break additivity, so `device` here is the customer's primary device.

SQL (generated, `day` grain, total):

```sql
SELECT period_start, numerator, denominator, numerator AS value FROM (
  SELECT CAST(d AS DATE) AS period_start, coalesce(count(DISTINCT customer_id), 0) AS numerator, CAST(NULL AS DOUBLE) AS denominator
  FROM kpi.v_activity
  GROUP BY 1)
```

### Monthly Active Users (`mau`)

- **Business meaning:** Distinct customers with any product activity in the calendar month.
- **Formula:** `COUNT(DISTINCT customer_id) over product activity per month`
- **Numerator:** `count(DISTINCT customer_id)`
- **Denominator:** `1 (value = numerator)`
- **Grain:** month
- **Dimensions:** country, segment, channel, device, plan, campaign
- **Thresholds:** warn z>=2, critical z>=3 (higher is better); ignore slices with denominator < 30
- **Interpretation:** Stock of engaged customers. MAU growing while DAU/MAU (stickiness) falls means more casual users.
- **Caveats:** Calendar-month, not rolling 30 days.

SQL (generated, `month` grain, total):

```sql
SELECT period_start, numerator, denominator, numerator AS value FROM (
  SELECT CAST(date_trunc('month', d) AS DATE) AS period_start, coalesce(count(DISTINCT customer_id), 0) AS numerator, CAST(NULL AS DOUBLE) AS denominator
  FROM kpi.v_activity
  GROUP BY 1)
```

### ARPU (`arpu`)

- **Business meaning:** Revenue per monthly active customer, including free users.
- **Formula:** `Revenue / MAU`
- **Built from:** `revenue`, `mau`
- **Numerator:** `revenue.value`
- **Denominator:** `mau.value`
- **Grain:** month
- **Dimensions:** country, segment, channel, device, plan, campaign
- **Thresholds:** warn z>=2, critical z>=3 (higher is better); ignore slices with denominator < 30
- **Interpretation:** Moves with mix: growth in free signups lowers ARPU even when paying behaviour is unchanged. Decompose into paid share x revenue per payer before acting.
- **Caveats:** Numerator and denominator populations differ slightly (payers can be inactive in a month).

SQL (generated, `month` grain, total; components shown separately):

```sql
-- component: revenue
SELECT period_start, numerator, denominator, numerator AS value FROM (
  SELECT CAST(date_trunc('month', d) AS DATE) AS period_start, coalesce(sum(amount_usd) FILTER (WHERE status = 'succeeded'), 0) AS numerator, CAST(NULL AS DOUBLE) AS denominator
  FROM kpi.v_revenue
  GROUP BY 1)

-- component: mau
SELECT period_start, numerator, denominator, numerator AS value FROM (
  SELECT CAST(date_trunc('month', d) AS DATE) AS period_start, coalesce(count(DISTINCT customer_id), 0) AS numerator, CAST(NULL AS DOUBLE) AS denominator
  FROM kpi.v_activity
  GROUP BY 1)

-- combine (joined on period_start; missing additive components = 0)
SELECT period_start, revenue.value / nullif(mau.value, 0) AS arpu
FROM revenue, mau
```

### Visitor-to-Signup Conversion (`conversion_rate`)

- **Business meaning:** Share of website/app visits that end in a signup. Top of the funnel.
- **Formula:** `signups / acquisition visits`
- **Numerator:** `count(customer_id)`
- **Denominator:** `count(*)`
- **Grain:** day, month
- **Dimensions:** country, device, channel, campaign
- **Thresholds:** warn z>=2, critical z>=3 (higher is better); ignore slices with denominator < 30
- **Interpretation:** Always read with traffic mix: a surge of low-intent paid-social traffic lowers the blended rate without any product change (Simpson-style mix effect).
- **Caveats:** Visits are sessions, not unique visitors. Device is the visit device (2% unknown).

SQL (generated, `month` grain, total):

```sql
SELECT period_start, numerator, denominator, numerator / nullif(denominator, 0) AS value FROM (
  SELECT CAST(date_trunc('month', d) AS DATE) AS period_start, coalesce(count(customer_id), 0) AS numerator, count(*) AS denominator
  FROM kpi.v_visits
  GROUP BY 1)
```

### Signup-to-Paid Conversion (30d) (`paid_conversion_rate`)

- **Business meaning:** Share of a signup cohort that starts a paid subscription within 30 days of signup.
- **Formula:** `customers with first paid start <= signup+30d / signups`
- **Numerator:** `count(*) FILTER (WHERE paid_30d)`
- **Denominator:** `count(*)`
- **Grain:** day, month (cohort: period = signup date; final after 30 days)
- **Dimensions:** country, segment, channel, device, campaign
- **Thresholds:** warn z>=2, critical z>=3 (higher is better); ignore slices with denominator < 30
- **Interpretation:** Cohort metric: period = signup date. Cohorts newer than 30 days are dropped, not shown partially.
- **Caveats:** ~3% of payers convert after day 30 and are ignored by design (fixed window keeps cohorts comparable).

SQL (generated, `month` grain, total):

```sql
SELECT period_start, numerator, denominator, numerator / nullif(denominator, 0) AS value FROM (
  SELECT CAST(date_trunc('month', d) AS DATE) AS period_start, coalesce(count(*) FILTER (WHERE paid_30d), 0) AS numerator, count(*) AS denominator
  FROM kpi.v_cohort
  GROUP BY 1)
WHERE CAST(period_start + INTERVAL 1 MONTH AS DATE) - 1 + 30 <= DATE '2025-12-31'
```

### D30 Retention (`retention`)

- **Business meaning:** Share of a signup cohort still active about a month later (any product activity on days 23-37).
- **Formula:** `customers active in days 23-37 after signup / signups`
- **Numerator:** `count(*) FILTER (WHERE retained_d30)`
- **Denominator:** `count(*)`
- **Grain:** day, month (cohort: period = signup date; final after 37 days)
- **Dimensions:** country, segment, channel, device, plan, campaign
- **Thresholds:** warn z>=2, critical z>=3 (higher is better); ignore slices with denominator < 30
- **Interpretation:** Leading indicator for churn and LTV. Compare cohorts of the same acquisition channel: channel mix alone moves it.
- **Caveats:** A 15-day window absorbs weekday/weekend noise. Activity includes onboarding sessions.

SQL (generated, `month` grain, total):

```sql
SELECT period_start, numerator, denominator, numerator / nullif(denominator, 0) AS value FROM (
  SELECT CAST(date_trunc('month', d) AS DATE) AS period_start, coalesce(count(*) FILTER (WHERE retained_d30), 0) AS numerator, count(*) AS denominator
  FROM kpi.v_cohort
  GROUP BY 1)
WHERE CAST(period_start + INTERVAL 1 MONTH AS DATE) - 1 + 37 <= DATE '2025-12-31'
```

### Monthly Subscription Churn (`churn`)

- **Business meaning:** Share of paying subscriptions active at the start of the month that cancelled during it.
- **Formula:** `subscriptions cancelled in month / subscriptions active at month start`
- **Numerator:** `count(*) FILTER (WHERE churned)`
- **Denominator:** `count(*)`
- **Grain:** month
- **Dimensions:** country, segment, channel, device, plan, campaign
- **Thresholds:** warn z>=2, critical z>=3 (lower is better); ignore slices with denominator < 30
- **Interpretation:** Annual plans can only cancel at renewal, so churn is seasonal by billing mix. Small slices (e.g. US Enterprise) are noisy: check the denominator.
- **Caveats:** Logo churn, not revenue churn. A subscription starting and cancelling in the same month is in neither term.

SQL (generated, `month` grain, total):

```sql
SELECT period_start, numerator, denominator, numerator / nullif(denominator, 0) AS value FROM (
  SELECT CAST(date_trunc('month', month_start) AS DATE) AS period_start, coalesce(count(*) FILTER (WHERE churned), 0) AS numerator, count(*) AS denominator
  FROM kpi.subscription_months
  GROUP BY 1)
```

### CAC (paid channels) (`cac`)

- **Business meaning:** Marketing spend per new paying customer acquired through campaign-driven channels.
- **Formula:** `campaign spend / new paying customers from paid_search, paid_social, email, partnerships`
- **Built from:** `marketing_spend`, `new_paying_customers_paid`
- **Numerator:** `marketing_spend.value`
- **Denominator:** `new_paying_customers_paid.value`
- **Grain:** day, month (cohort: period = signup date; final after 30 days)
- **Dimensions:** channel, campaign
- **Thresholds:** warn z>=2, critical z>=3 (lower is better); ignore slices with denominator < 30
- **Interpretation:** Spend is matched to the SIGNUP cohort's payers, so a cheap-looking month can just be lag. Judge CAC with payback (marketing_roi), not alone.
- **Caveats:** Organic and direct customers are excluded, so this is not blended CAC. Sales-team cost is not in the data.

SQL (generated, `month` grain, total; components shown separately):

```sql
-- component: marketing_spend
SELECT period_start, numerator, denominator, numerator AS value FROM (
  SELECT CAST(date_trunc('month', d) AS DATE) AS period_start, coalesce(sum(spend_usd), 0) AS numerator, CAST(NULL AS DOUBLE) AS denominator
  FROM kpi.v_spend
  GROUP BY 1)

-- component: new_paying_customers_paid
SELECT period_start, numerator, denominator, numerator AS value FROM (
  SELECT CAST(date_trunc('month', d) AS DATE) AS period_start, coalesce(count(*) FILTER (WHERE paid_30d), 0) AS numerator, CAST(NULL AS DOUBLE) AS denominator
  FROM kpi.v_cohort
  WHERE (channel IN ('paid_search','paid_social','email','partnerships'))
  GROUP BY 1)
WHERE CAST(period_start + INTERVAL 1 MONTH AS DATE) - 1 + 30 <= DATE '2025-12-31'

-- combine (joined on period_start; missing additive components = 0)
SELECT period_start, marketing_spend.value / nullif(new_paying_customers_paid.value, 0) AS cac
FROM marketing_spend, new_paying_customers_paid
```

### LTV (simple) (`ltv`)

- **Business meaning:** Expected lifetime gross profit per paying subscription under a constant-churn assumption.
- **Formula:** `average MRR x gross margin / monthly churn`
- **Built from:** `avg_mrr`, `gross_margin`, `churn`
- **Numerator:** `n/a`
- **Denominator:** `n/a`
- **Grain:** month
- **Dimensions:** country, segment, channel, device, plan, campaign
- **Thresholds:** warn z>=2, critical z>=3 (higher is better); ignore slices with denominator < 30
- **Interpretation:** Extremely sensitive to churn: 1% -> 2% churn halves LTV. Treat as a ranking tool across segments, not a forecast.
- **Caveats:** Assumes constant hazard (false: early-tenure churn is higher). Slices with few churners produce unstable or undefined LTV.

SQL (generated, `month` grain, total; components shown separately):

```sql
-- component: avg_mrr
SELECT period_start, numerator, denominator, numerator / nullif(denominator, 0) AS value FROM (
  SELECT CAST(date_trunc('month', month_start) AS DATE) AS period_start, coalesce(sum(mrr_usd), 0) AS numerator, count(*) AS denominator
  FROM kpi.subscription_months
  GROUP BY 1)

-- component: gross_margin
SELECT period_start, numerator, denominator, numerator / nullif(denominator, 0) AS value FROM (
  SELECT CAST(date_trunc('month', d) AS DATE) AS period_start, coalesce(sum(amount_usd - cogs_usd) FILTER (WHERE status = 'succeeded'), 0) AS numerator, sum(amount_usd) FILTER (WHERE status = 'succeeded') AS denominator
  FROM kpi.v_revenue
  GROUP BY 1)

-- component: churn
SELECT period_start, numerator, denominator, numerator / nullif(denominator, 0) AS value FROM (
  SELECT CAST(date_trunc('month', month_start) AS DATE) AS period_start, coalesce(count(*) FILTER (WHERE churned), 0) AS numerator, count(*) AS denominator
  FROM kpi.subscription_months
  GROUP BY 1)

-- combine (joined on period_start; missing additive components = 0)
SELECT period_start, avg_mrr.value * gross_margin.value / nullif(churn.value, 0) AS ltv
FROM avg_mrr, gross_margin, churn
```

### Average Order Value (`aov`)

- **Business meaning:** Average size of a successful charge.
- **Formula:** `SUM(amount_usd) / COUNT(*) over succeeded transactions`
- **Numerator:** `sum(amount_usd) FILTER (WHERE status = 'succeeded')`
- **Denominator:** `count(*) FILTER (WHERE status = 'succeeded')`
- **Grain:** day, month
- **Dimensions:** country, segment, channel, device, plan, campaign
- **Thresholds:** warn z>=2, critical z>=3 (higher is better); ignore slices with denominator < 30
- **Interpretation:** Mix-driven: annual Enterprise invoices dominate. Report median or by plan before concluding pricing changed.
- **Caveats:** Mean of a heavy-tailed distribution.

SQL (generated, `month` grain, total):

```sql
SELECT period_start, numerator, denominator, numerator / nullif(denominator, 0) AS value FROM (
  SELECT CAST(date_trunc('month', d) AS DATE) AS period_start, coalesce(sum(amount_usd) FILTER (WHERE status = 'succeeded'), 0) AS numerator, count(*) FILTER (WHERE status = 'succeeded') AS denominator
  FROM kpi.v_revenue
  GROUP BY 1)
```

### Gross Margin (`gross_margin`)

- **Business meaning:** Share of collected revenue left after cost of goods sold (hosting, support tooling).
- **Formula:** `SUM(amount - cogs) / SUM(amount) over succeeded transactions`
- **Numerator:** `sum(amount_usd - cogs_usd) FILTER (WHERE status = 'succeeded')`
- **Denominator:** `sum(amount_usd) FILTER (WHERE status = 'succeeded')`
- **Grain:** day, month
- **Dimensions:** country, segment, channel, device, plan, campaign
- **Thresholds:** warn z>=2, critical z>=3 (higher is better); ignore slices with denominator < 30
- **Interpretation:** Slow-moving. A move of more than ~1pp usually reflects plan/add-on mix, not cost changes.
- **Caveats:** COGS is modelled as a per-product percentage.

SQL (generated, `month` grain, total):

```sql
SELECT period_start, numerator, denominator, numerator / nullif(denominator, 0) AS value FROM (
  SELECT CAST(date_trunc('month', d) AS DATE) AS period_start, coalesce(sum(amount_usd - cogs_usd) FILTER (WHERE status = 'succeeded'), 0) AS numerator, sum(amount_usd) FILTER (WHERE status = 'succeeded') AS denominator
  FROM kpi.v_revenue
  GROUP BY 1)
```

### Avg Session Duration (`session_duration`)

- **Business meaning:** Mean length of product sessions (onboarding, product, conversion).
- **Formula:** `SUM(duration_sec) / COUNT(sessions with a valid duration)`
- **Numerator:** `sum(duration_sec)`
- **Denominator:** `count(duration_sec)`
- **Grain:** day, month
- **Dimensions:** country, segment, channel, device, plan, campaign
- **Thresholds:** warn z>=2, critical z>=3 (higher is better); ignore slices with denominator < 30
- **Interpretation:** Ambiguous direction: longer can mean engagement or friction. Pair with task completion (activation, feature adoption).
- **Caveats:** Sessions with an impossible duration (<=0 or >24h) are kept as visits but excluded from this average (duration repaired to NULL by the data-quality pipeline); mean still affected by long idle tabs.

SQL (generated, `month` grain, total):

```sql
SELECT period_start, numerator, denominator, numerator / nullif(denominator, 0) AS value FROM (
  SELECT CAST(date_trunc('month', d) AS DATE) AS period_start, coalesce(sum(duration_sec), 0) AS numerator, count(duration_sec) AS denominator
  FROM kpi.v_product_sessions
  GROUP BY 1)
```

### Activation Rate (7d) (`activation_rate`)

- **Business meaning:** Share of a signup cohort that creates a project within 7 days: the first moment of product value.
- **Formula:** `customers with project_created within 7d / signups`
- **Numerator:** `count(*) FILTER (WHERE activated_7d)`
- **Denominator:** `count(*)`
- **Grain:** day, month (cohort: period = signup date; final after 7 days)
- **Dimensions:** country, segment, channel, device, campaign
- **Thresholds:** warn z>=2, critical z>=3 (higher is better); ignore slices with denominator < 30
- **Interpretation:** Strongest early predictor of paid conversion and retention in this dataset. Mobile signups activate less: check device mix.
- **Caveats:** Cohort metric (period = signup date).

SQL (generated, `month` grain, total):

```sql
SELECT period_start, numerator, denominator, numerator / nullif(denominator, 0) AS value FROM (
  SELECT CAST(date_trunc('month', d) AS DATE) AS period_start, coalesce(count(*) FILTER (WHERE activated_7d), 0) AS numerator, count(*) AS denominator
  FROM kpi.v_cohort
  GROUP BY 1)
WHERE CAST(period_start + INTERVAL 1 MONTH AS DATE) - 1 + 7 <= DATE '2025-12-31'
```

### Advanced Feature Adoption (`feature_adoption`)

- **Business meaning:** Share of monthly active customers using at least one non-core feature; sliced by `feature` gives per-feature adoption.
- **Formula:** `active customers using feature / MAU`
- **Numerator:** `count(*) FILTER (WHERE used)`
- **Denominator:** `count(*)`
- **Grain:** month
- **Dimensions:** country, segment, channel, device, plan, feature
- **Thresholds:** warn z>=2, critical z>=3 (higher is better); ignore slices with denominator < 30
- **Interpretation:** Adoption is NOT impact: engaged users adopt more AND retain more. Use controlled comparison (Phase 8) before claiming a feature drives retention.
- **Caveats:** Features only count from their launch month. Grid rows = active customer x feature.

SQL (generated, `month` grain, total):

```sql
SELECT period_start, numerator, denominator, numerator / nullif(denominator, 0) AS value FROM (
  SELECT CAST(date_trunc('month', month_start) AS DATE) AS period_start, coalesce(count(*) FILTER (WHERE used), 0) AS numerator, count(*) AS denominator
  FROM kpi.feature_adoption
  WHERE (feature = '__any_advanced__')
  GROUP BY 1)
```

### New Signups (`customer_acquisition`)

- **Business meaning:** Customers who signed up (free or paid) in the period.
- **Formula:** `COUNT(customers) by signup date`
- **Numerator:** `count(*)`
- **Denominator:** `1 (value = numerator)`
- **Grain:** day, month
- **Dimensions:** country, segment, channel, device, campaign
- **Thresholds:** warn z>=2, critical z>=3 (higher is better); ignore slices with denominator < 30
- **Interpretation:** Volume only, with no quality information: pair with activation and paid conversion.
- **Caveats:** Includes free signups that never activate.

SQL (generated, `month` grain, total):

```sql
SELECT period_start, numerator, denominator, numerator AS value FROM (
  SELECT CAST(date_trunc('month', d) AS DATE) AS period_start, coalesce(count(*), 0) AS numerator, CAST(NULL AS DOUBLE) AS denominator
  FROM kpi.v_cohort
  GROUP BY 1)
```

### Marketing ROI (90-day) (`marketing_roi`)

- **Business meaning:** Net return on campaign spend measured on revenue the acquired cohort generated in its first 90 days.
- **Formula:** `(90-day revenue of paid-channel signups - spend) / spend`
- **Built from:** `cohort_revenue_90d_paid`, `marketing_spend`
- **Numerator:** `cohort_revenue_90d_paid.value - marketing_spend.value`
- **Denominator:** `marketing_spend.value`
- **Grain:** day, month (cohort: period = signup date; final after 90 days)
- **Dimensions:** channel, campaign
- **Thresholds:** warn z>=2, critical z>=3 (higher is better); ignore slices with denominator < 30
- **Interpretation:** 0 = break-even on a 90-day payback. Negative ROI can still be fine for long-lived Enterprise cohorts: compare with LTV.
- **Caveats:** 90-day window right-censors the latest 3 months (dropped). Revenue is first-touch attributed.

SQL (generated, `month` grain, total; components shown separately):

```sql
-- component: cohort_revenue_90d_paid
SELECT period_start, numerator, denominator, numerator AS value FROM (
  SELECT CAST(date_trunc('month', d) AS DATE) AS period_start, coalesce(sum(rev_90d), 0) AS numerator, CAST(NULL AS DOUBLE) AS denominator
  FROM kpi.v_cohort
  WHERE (channel IN ('paid_search','paid_social','email','partnerships'))
  GROUP BY 1)
WHERE CAST(period_start + INTERVAL 1 MONTH AS DATE) - 1 + 90 <= DATE '2025-12-31'

-- component: marketing_spend
SELECT period_start, numerator, denominator, numerator AS value FROM (
  SELECT CAST(date_trunc('month', d) AS DATE) AS period_start, coalesce(sum(spend_usd), 0) AS numerator, CAST(NULL AS DOUBLE) AS denominator
  FROM kpi.v_spend
  GROUP BY 1)

-- combine (joined on period_start; missing additive components = 0)
SELECT period_start, (cohort_revenue_90d_paid.value - marketing_spend.value) / nullif(marketing_spend.value, 0) AS marketing_roi
FROM cohort_revenue_90d_paid, marketing_spend
```

### Traffic (acquisition visits) (`visits`)

- **Business meaning:** Number of website/app visits that could become signups. The top of the funnel and the first node of the KPI dependency graph.
- **Formula:** `COUNT(acquisition sessions)`
- **Numerator:** `count(*)`
- **Denominator:** `1 (value = numerator)`
- **Grain:** day, month
- **Dimensions:** country, device, channel, campaign
- **Thresholds:** warn z>=2, critical z>=3 (higher is better); ignore slices with denominator < 30
- **Interpretation:** Volume without quality: a traffic spike from a low-intent channel raises visits while lowering conversion. Read together with conversion_rate.
- **Caveats:** Sessions, not unique visitors; bots are not modelled.

SQL (generated, `month` grain, total):

```sql
SELECT period_start, numerator, denominator, numerator AS value FROM (
  SELECT CAST(date_trunc('month', d) AS DATE) AS period_start, coalesce(count(*), 0) AS numerator, CAST(NULL AS DOUBLE) AS denominator
  FROM kpi.v_visits
  GROUP BY 1)
```

### MRR Churn (monthly) (`mrr_churn`)

- **Business meaning:** Share of monthly recurring revenue, active at the start of the month, that cancelled during it. Weights big accounts by what they pay.
- **Formula:** `MRR of subscriptions cancelled in month / MRR active at month start`
- **Numerator:** `sum(mrr_usd) FILTER (WHERE churned)`
- **Denominator:** `sum(mrr_usd)`
- **Grain:** month
- **Dimensions:** country, segment, channel, device, plan, campaign
- **Thresholds:** warn z>=2, critical z>=3 (lower is better); ignore slices with denominator < 1000
- **Interpretation:** Logo churn can look flat while a few large accounts leave: always read MRR churn next to logo churn. Dollar-weighted rates are dominated by Enterprise.
- **Caveats:** Contraction (seat reductions) is not modelled; only full cancellations.

SQL (generated, `month` grain, total):

```sql
SELECT period_start, numerator, denominator, numerator / nullif(denominator, 0) AS value FROM (
  SELECT CAST(date_trunc('month', month_start) AS DATE) AS period_start, coalesce(sum(mrr_usd) FILTER (WHERE churned), 0) AS numerator, sum(mrr_usd) AS denominator
  FROM kpi.subscription_months
  GROUP BY 1)
```

## Component KPIs (building blocks)

### Marketing Spend (`marketing_spend`)

- **Business meaning:** Campaign spend (search, social, email, partnerships).
- **Formula:** `SUM(spend_usd)`
- **Numerator:** `sum(spend_usd)`
- **Denominator:** `1 (value = numerator)`
- **Grain:** day, month
- **Dimensions:** channel, campaign
- **Thresholds:** warn z>=2, critical z>=3 (lower is better); ignore slices with denominator < 30
- **Interpretation:** Input to CAC and ROI.
- **Caveats:** Spend has no country attribution for global campaigns.

SQL (generated, `month` grain, total):

```sql
SELECT period_start, numerator, denominator, numerator AS value FROM (
  SELECT CAST(date_trunc('month', d) AS DATE) AS period_start, coalesce(sum(spend_usd), 0) AS numerator, CAST(NULL AS DOUBLE) AS denominator
  FROM kpi.v_spend
  GROUP BY 1)
```

### New Payers (paid channels) (`new_paying_customers_paid`)

- **Business meaning:** Signups from campaign channels who start a paid plan within 30 days.
- **Formula:** `COUNT(paid_30d) where channel is campaign-driven`
- **Numerator:** `count(*) FILTER (WHERE paid_30d)`
- **Denominator:** `1 (value = numerator)`
- **Grain:** day, month (cohort: period = signup date; final after 30 days)
- **Dimensions:** channel, campaign
- **Thresholds:** warn z>=2, critical z>=3 (higher is better); ignore slices with denominator < 30
- **Interpretation:** Denominator of CAC.

SQL (generated, `month` grain, total):

```sql
SELECT period_start, numerator, denominator, numerator AS value FROM (
  SELECT CAST(date_trunc('month', d) AS DATE) AS period_start, coalesce(count(*) FILTER (WHERE paid_30d), 0) AS numerator, CAST(NULL AS DOUBLE) AS denominator
  FROM kpi.v_cohort
  WHERE (channel IN ('paid_search','paid_social','email','partnerships'))
  GROUP BY 1)
WHERE CAST(period_start + INTERVAL 1 MONTH AS DATE) - 1 + 30 <= DATE '2025-12-31'
```

### 90-day Cohort Revenue (paid channels) (`cohort_revenue_90d_paid`)

- **Business meaning:** Revenue within 90 days of signup from customers acquired through campaign channels.
- **Formula:** `SUM(rev_90d) where channel is campaign-driven`
- **Numerator:** `sum(rev_90d)`
- **Denominator:** `1 (value = numerator)`
- **Grain:** day, month (cohort: period = signup date; final after 90 days)
- **Dimensions:** channel, campaign
- **Thresholds:** warn z>=2, critical z>=3 (higher is better); ignore slices with denominator < 30
- **Interpretation:** Numerator of marketing ROI.

SQL (generated, `month` grain, total):

```sql
SELECT period_start, numerator, denominator, numerator AS value FROM (
  SELECT CAST(date_trunc('month', d) AS DATE) AS period_start, coalesce(sum(rev_90d), 0) AS numerator, CAST(NULL AS DOUBLE) AS denominator
  FROM kpi.v_cohort
  WHERE (channel IN ('paid_search','paid_social','email','partnerships'))
  GROUP BY 1)
WHERE CAST(period_start + INTERVAL 1 MONTH AS DATE) - 1 + 90 <= DATE '2025-12-31'
```

### Average MRR per Subscription (`avg_mrr`)

- **Business meaning:** Mean monthly recurring revenue of subscriptions active at month start.
- **Formula:** `SUM(mrr) / COUNT(active subscriptions)`
- **Numerator:** `sum(mrr_usd)`
- **Denominator:** `count(*)`
- **Grain:** month
- **Dimensions:** country, segment, channel, device, plan, campaign
- **Thresholds:** warn z>=2, critical z>=3 (higher is better); ignore slices with denominator < 30
- **Interpretation:** Component of LTV.
- **Caveats:** Annual plans are normalised to monthly.

SQL (generated, `month` grain, total):

```sql
SELECT period_start, numerator, denominator, numerator / nullif(denominator, 0) AS value FROM (
  SELECT CAST(date_trunc('month', month_start) AS DATE) AS period_start, coalesce(sum(mrr_usd), 0) AS numerator, count(*) AS denominator
  FROM kpi.subscription_months
  GROUP BY 1)
```
