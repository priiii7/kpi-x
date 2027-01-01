# KPI-X interview guide

Every number below is in `docs/evaluation_report.md`. Use the same numbers every time, and say "synthetic data with planted incidents" before an interviewer asks. Saying it first reads as rigour. Being found out reads as hiding it.

## 1. Resume bullets (pick 3; each fits two lines)
1. **Built KPI-X, an end-to-end KPI analytics platform** on a synthetic 298k-customer SaaS warehouse (Python, DuckDB, SQL): a metadata-driven engine of 23 KPIs (652k values) and a data-quality pipeline that raised an impact-weighted score from 60.5 to 98.2, with exact dollar reconciliation and all 13 injected defect classes caught.
2. **Designed evidence-graded root-cause analysis and anomaly detection** (rate/mix decomposition, placebo windows, difference-in-differences; weekday and holiday adjustment), scored against planted incidents: the full method placed all true slices in the top k in 6 of 8 cases against 3 of 8 for a correlation baseline, and calendar adjustment cut holiday false-alarm days from 72 to 0.
3. **Shipped a FastAPI service (14 endpoints) with a verifier-gated natural-language assistant**: numbers come from SQL and statistics, a verifier checked 330 cited figures and let through 6 of 219 unfaithful rewrites; added an A/B module (SRM, Newcombe CI, ship-only-if-lower-bound-clears-threshold rule), SHAP churn model and 91 tests.

Tailoring for analyst roles: lead with bullet 1 and the A/B decision rule. For ML or engineering roles: lead with bullet 3. For product roles: lead with bullet 2 and the experiment conflict case (conversion up, revenue per user not).

## 2. Explanations at four lengths
### 30 seconds
"I built KPI-X, a platform that answers four questions about a business: what happened, why, what next, and what should we do. It computes KPIs from a SQL warehouse, flags unusual moves, explains them with graded evidence, forecasts, evaluates A/B tests, and has an assistant that answers in plain language without being allowed to invent a number. I used synthetic data for a fictional SaaS company with incidents I planted, so I could measure whether each method found the real cause."

### 2 minutes
Add four points to the 30 seconds.
1. **Why synthetic.** Real company data with known causes does not exist publicly. Planting the causes (a mobile conversion drop, a payment outage, a churn spike in one segment) lets me score each method against truth.
2. **The KPI engine.** Each KPI is a row in a metadata table with its formula, grain, dimensions and caveats, and the SQL is generated from it. That avoids twenty copies of slightly different SQL, and a ratio is never summed across slices.
3. **Explaining a move.** Evidence comes in tiers: exact arithmetic on which slice carries the change, comparison with placebo periods, and difference-in-differences against unaffected slices. The answer says which tier it has, and wording like "caused" is only allowed at the top tier.
4. **Trust.** The language model never produces numbers. Numbers come from SQL, a verifier checks every figure in the final text, and anything that fails falls back to a plain template.

### 5 minutes
Use the 2-minute version, then walk one incident end to end. The mobile drop is the best one.
1. Conversion fell from June 10. The anomaly detector fired on mobile conversion on day 0 (peak score 7.8) and on total conversion (4.95).
2. Root cause ranked mobile first. The percent-change and correlation baselines also ranked it first here (only the largest-slice rule missed, at rank 2), so say that this case is easy.
3. The difference-in-differences ratio for mobile was 0.55, matching the planted multiplier of 0.55.
4. Then go to a hard case: the payment outage in DE and FR. The slices were detected (delay 0 and 1 day), but the total revenue series did not alert (peak score 2.16 against a threshold near 2.9), and root cause listed the US first. "A small incident hidden in a large total is where this fails."
5. Close with data quality: 60.5 to 98.2, found 20 of 20 hundred-fold price errors that the earlier median rule missed 3 of.
6. End with what you would do with real data: the first step is the data contract and rules, because a detector on dirty data alerts on the dirt.

### 10 minutes
Use the 5-minute story and add three deep dives. Pick the ones the interviewer reacts to.
- **A/B testing.** Monte Carlo shows the Newcombe interval covers at 94.5% to 95.5% and false positives sit near 5%. Stopping at the first significant of 5 looks gives 13.4% false positives. The decision rule needs the lower bound to clear a practical threshold, which ships 0% to 1.1% of nulls against about 2.4% to 2.9% for p < 0.05, at the price of lower power (21% against 65% at 2000 per arm and a +2pp effect). Six planted experiments covered win, conflict, null, underpowered, SRM and no-effect.
- **Confounding.** Smart-search users are more engaged, so a naive comparison makes it look better (risk ratio 0.73 against a planted 0.78). Adjusting gives 0.79. For ai_summary, which does nothing, adjusting moves the ratio from 0.89 to 0.95 and its interval includes 1.
- **The assistant.** Pipeline: rule-based intent parsing, a SQL guard (allow-list plus read-only DuckDB with external access disabled), an evidence bundle, a template answer, a verifier, and an optional rewrite that is re-verified. Evaluate with a corruption matrix: 301 corruptions, 89% caught, 0 false positives on 167 harmless rewrites.

## 3. Questions and answers
### Project framing
**Why did you build this, and what problem does it solve?** Teams see a KPI move and spend days arguing about why. I wanted one system that defines KPIs once, flags real moves, and gives graded evidence for causes, and that I could test against known answers.

**Why synthetic data?** Because ground truth lets me measure accuracy, and nothing real was available. The limit is that I tuned thresholds on the same company, so results show recovery of planted effects, not performance in the wild.

**What would you change with real data?** Start with the contract and rules, add monitoring on rule failure rates, retune thresholds on a labelled history, and replace the planted-incident scoring with an incident log from the team.

**What is the weakest part?** The anomaly detector misses a small incident inside a large total, the churn signal is mostly hidden (ceiling AUC 0.653), and revenue forecasts have at least 14% error. I report all of these.

### SQL and data modelling
**Describe the schema.** 13 tables: customers, subscriptions, transactions, sessions, events, tickets, marketing spend, experiments and assignments, plus product, plan and feature dimensions, with primary keys, foreign keys, CHECK constraints and indexes.

**How do you stop ratios from being summed wrongly?** KPIs store a numerator and denominator. A ratio over a longer period or a slice is rebuilt from summed parts, never an average of ratios. Slice totals are only claimed to add up where the slice attribute is fixed per customer at signup.

**What is censoring in a cohort KPI?** A 90-day retention or revenue value is unknown for customers who signed up less than 90 days ago. The engine leaves those periods empty instead of reporting a falsely low number. That is why some KPI cards show November or October.

**How do you handle duplicate and invalid rows?** The pipeline detects them by rule, keeps the valid copy of a duplicate, quarantines impossible values with a reason, and repairs only what can be restored (a session's region from its customer). Every raw row ends up loaded, quarantined or removed as a duplicate, and dollars reconcile to the cent.

**Write a query for monthly churn.** Count subscriptions active at month start that end during the month, divided by those active at month start. Mention that you must define "active at start" carefully and exclude new starts.

### Statistics and experimentation
**Why Newcombe rather than Wald?** Newcombe's interval for a difference of proportions behaves better near 0 and 1 and with small samples. In my simulation both covered about 95% at these sizes, so here the advantage is robustness, not a visible gap.

**What is SRM and why does it matter?** A sample-ratio mismatch means the observed arm split differs from the planned split more than chance allows. It signals a broken assignment or logging, so the result cannot be trusted. My one-page-checkout experiment showed an apparent lift and was flagged "do not trust".

**Why not ship on p < 0.05?** Significance says the effect is probably not zero, not that it is large enough to matter. I require the interval's lower bound to clear a practical threshold, and a second metric (revenue per user) to agree. Experiment 2 had conversion up with a clear interval but revenue per user flat, so it was a conflict.

**What is a Type S or Type M error?** Type S is getting the sign wrong, Type M is exaggerating the size. A significant result from an underpowered test tends to overstate the effect.

**What does peeking do?** Checking repeatedly and stopping at the first significant result inflated false positives from 4.5% to 13.4% across 5 looks in my simulation.

### Anomaly detection
**Which methods?** Rolling z-score, IQR, EWMA, z-score on weekday-adjusted values and isolation forest, combined into one unified score, all causal (they use only past data).

**Did the unified score help?** Not on accuracy. A plain z-score had higher point F1 and event precision. The unified score gives one comparable scale and a single threshold across series, but I did not show an accuracy gain, and I say so.

**How did you handle holidays?** Weekday adjustment alone raised holiday false-alarm days to 72. A calendar rule suppresses known low-activity days and brings that to 0.

**Why a 2-day confirmation policy?** It cut false clusters from 67 to 37 and raised event precision from 0.19 to 0.23, at the cost of event recall (0.70 to 0.60). It is a trade-off between alert noise and missed incidents.

### Root cause analysis
**How do you decide which slice caused a change?** Tier 1 is arithmetic: how much of the change each slice carries, split into rate change and mix change. Tier 2 compares the slice's change with changes in event-free history. Tier 3 is difference-in-differences against slices that were not affected, checked against a placebo-in-time distribution.

**What is the difference between contribution and cause?** A large slice contributes a lot to any change by size alone. Contribution says where the change is, not why. That is why the tiers exist, and why a size-ranking baseline scored only 2 of 8.

**When did it fail?** Logo churn in US-Enterprise ranked the true slice 4th, and the payment outage case listed the US first. The DiD estimate for churn was 2.6x against a planted 5x, so it gets direction and rough size, not magnitude.

### Machine learning and explainability
**Why a logistic model as well as LightGBM?** To check whether the complex model earned its keep. It did not: AUC 0.642 against 0.639. I would deploy the simpler one.

**Why is AUC only 0.64?** The generator's churn signal is mostly driven by a hidden engagement variable. Giving the model that variable (the oracle) only reaches 0.653, so the ceiling is low by design.

**What does SHAP show?** Which features push each prediction up or down. A test checks that SHAP values add up to the model's output, and I looked at each feature's direction of effect for plausibility. SHAP describes the model, not causation.

**How did you avoid leakage?** A temporal split, features computed only from before each snapshot, and a label window that starts after the snapshot. Tests assert both.

**Why a causal check on features?** Smart-search users churn less, but they are also more engaged. I compared naive, adjusted and inverse-probability-weighted estimates against the planted truth of 0.78.

### Forecasting
**How did you avoid leakage?** Walk-forward folds with expanding windows, and inputs that are only used up to what was observable at each origin. Retention lags 37 days, so retention history stops 37 days before the forecast origin.

**Which model won?** SARIMAX for daily active users and conversion, a 28-day moving average for revenue, naive for retention. For retention, nothing beat repeating the last value.

**Are your intervals calibrated?** Not fully. The 80% intervals cover 69% (DAU) to 82% (retention) of held-out points, so DAU and revenue intervals are too narrow.

### Data quality
**How is your score computed?** 100 minus the summed relative distortion that each defect class would cause in its most affected headline KPI. A missing device on many sessions matters less than a 100x price error on a few transactions, because the second moves revenue more. It is my own index, not a standard.

**How do you know the rules work?** Against a defect log: 13 of 13 classes with precision and recall of 1.0. The caveat is that the same code injected the defects.

**What is schema drift?** A column changed name mid-history: marketing spend moved from `spend` to `spend_usd` on 1 July 2025. The pipeline maps the alias and logs it. Missing it would have distorted spend, CAC and ROI by about a third.

### The language assistant
**How do you stop the model inventing numbers?** It never supplies them. A template builds the answer from SQL results, each figure cites an evidence item, and a verifier checks every cited number. An optional rewrite is accepted only if the verifier passes it.

**How well does the verifier work?** It caught 89% of 301 injected corruptions and flagged none of 167 harmless rewrites, but 6 of 219 unfaithful rewrites got through. The first run found bugs, which I fixed, so the final numbers were tuned on the same suite.

**What stops a bad query?** An allow-list validator, then a read-only DuckDB connection with external access disabled and locked configuration.

### System design
**How would this run in production?** Scheduled ingestion into a warehouse, the DQ pipeline as a gate, KPI computation per day, anomaly checks after each load, alerts through a queue, and the API in front. Monitor rule failure rates and detector alert rates.

**How would you scale it?** Compute KPIs incrementally by period instead of rebuilding, push slice aggregation into the warehouse, and cache API results by KPI and period.

**What would you do about alert fatigue?** Confirmation policy, severity tiers, grouping alerts by cause, and feedback labels to retune thresholds.

### Behavioural
**What was the hardest bug?** The verifier rewriting its own citations: masking numbers also masked the `[E1]` markers. I fixed it by checking numbers inside the citation they belong to, and added a corruption test so it cannot return.

**What did you learn?** Evaluate against baselines early. Several of my fancier methods did not beat simple ones (unified anomaly score, LightGBM), and finding that out is the point of testing.

**What would you do differently?** Build the evaluation harness first, and use a smaller, public dataset alongside the synthetic one.

## 4. Challenges to expect, and honest answers
| Challenge | Honest answer |
|---|---|
| "It is all synthetic." | Yes, deliberately, for known ground truth. Results show recovery of planted effects. The code transfers, the numbers do not. |
| "You tuned on the same data." | Yes, apart from forecasting, which has a held-out split. I list this under limitations. |
| "Your anomaly detector has a low F1." | Yes: 0.17 for the final variant. Point F1 punishes catching an incident a day late. Event recall is 0.6 to 0.8. A plain z-score does better on F1. |
| "Is any of this novel?" | I do not claim a new algorithm. The contribution is the combination and the benchmark. I have not yet checked it against the literature. |
| "Why DuckDB?" | Fast analytics on one machine, SQL, and read-only mode for the API. Production would use a managed warehouse. |
| "Does the assistant use an LLM?" | Optionally. The default path has no model. The model only rewrites a verified answer, and that output is re-verified. |

## 5. Demo order (3 minutes)
1. Dashboard overview: revenue and health, one critical KPI (marketing ROI).
2. Anomalies tab: the planted incidents and the false alerts, and say why both are there.
3. Experiments tab: the conflict and SRM cases.
4. Ask the assistant "Why did conversion drop in June?" and show the evidence and SQL.
5. Data quality tab: 60.5 to 98.2.
