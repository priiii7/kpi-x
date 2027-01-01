# Scenario: Lumen

**Lumen** is a fictional freemium collaboration SaaS (docs, dashboards, automation) selling to consumers,
SMBs, mid-market and enterprise in 10 countries. Jan 2024 - Dec 2025 (731 days).

**Funnel:** visit -> signup -> activation (creates a project within 7 days) -> paid (Pro / Team / Enterprise, per seat)
-> add-ons (Advanced Analytics, Priority Support, Extra Storage, AI Assistant) -> retention / churn.
Monthly or annual billing (annual = 15% discount). Acquisition: organic, paid search, paid social, referral, email, direct, partnerships.

## Dataset (default `--scale 2.0`, seed 42)

| Table | Rows | | Table | Rows |
|---|---:|---|---|---:|
| sessions | 11.4M | | support_tickets | 165k |
| events | 10.6M | | subscriptions | 24k |
| customers | 298k | | marketing_spend | 8.8k |
| transactions | 265k | | experiment_events | 47k |

Realism built in: weekday/weekend and year-end seasonality, 45% growth, rising mobile share, heavy-tailed revenue
(Enterprise annual contracts), early-tenure churn, engagement as a hidden confounder, missing values, raw-layer defects.

## Planted ground truth (the evaluation key for later phases)

| ID | What | When | Slice | Verified in data |
|---|---|---|---|---|
| A1 | Churn spike (competitor launch) | 2025-04-01..06-30 | US x Enterprise | quarterly cancel rate 13.0% vs 2-5% baseline; other slices flat |
| A2 | Signup-conversion drop (app bug) | 2025-06-10..07-20 | Mobile, all regions | mobile 3.56% -> 1.95%; desktop unchanged |
| A3 | Low-quality paid-social blast | 2025-08-01..09-30 | paid_social, `PS_Summer_Push_2025` | visits x2.2, conv 2.46% -> 1.75%, CAC $65 -> $116 |
| A4 | Payment outage | 2025-11-12..14 | DE + FR | 80.5% of charges failed; elsewhere 0% |
| S1 | Year-end slowdown (**expected, not an anomaly**) | 2024-12-20..2025-01-02 | global | weekday DAU 6,884 -> 4,588 -> 6,995 |

**Causal structure:** latent engagement drives activation, conversion, usage, tickets and churn. `smart_search` (launched
2024-09-01) truly lowers churn hazard x0.78; `ai_summary` (2025-05-01) has **no** effect but correlates with engagement.
Naive comparison makes both look protective; stratifying by engagement shrinks `ai_summary` toward zero and leaves `smart_search`.

**Experiments**

| # | Test | Metric | True effect | What it teaches |
|---|---|---|---|---|
| 1 | Onboarding checklist | activation | +4.0pp | clean win (obs +4.4pp, p=.002) |
| 2 | Pricing page redesign | paid conv | +2.5pp, but ARPU -25% | conversion up, revenue/user down: metric conflict |
| 3 | Annual plan nudge | paid conv | 0 | true null; heavy-tailed revenue creates fake "differences" |
| 4 | Smart-search prompt | activation | +2.0pp, n=1.7k | underpowered: obs +4.3pp, p=.067 |
| 5 | One-page checkout | paid conv | +3.0pp | **sample-ratio mismatch** (4741 vs 4254): do not trust until explained |
| 6 | Dark mode default | activation | 0 | true null, large n |

**Raw-layer defects injected** (counts logged in `data/ground_truth/ground_truth.json`): duplicate events / transactions /
customers, orphan events, negative and >24h session durations, null device/region, negative / 100x / epoch / future
transaction values, missing company_size, and a **schema drift** in marketing spend (`spend` -> `spend_usd` from 2025-07-01).

## Business questions this data can answer
Why did revenue fall in Q2 2025 (A1)? Why did conversion drop in June (A2)? Which channel has the best ROI, and did the Aug-Sep push pay off (A3)?
Why was revenue low on Nov 12-14 (A4)? Did experiment 5 really win? Does smart search drive retention or just attract engaged users?
