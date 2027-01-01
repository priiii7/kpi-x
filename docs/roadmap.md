# KPI-X roadmap

## 1. Where the project stands
| Area | Status | Where |
|---|---|---|
| Synthetic company, 13-table schema, ER diagram | Done | `sql/`, `docs/er_diagram.md`, `docs/company_scenario.md` |
| Data-quality pipeline | Done, 12 tests | `src/dq_*.py`, `docs/phase4_report.md` |
| KPI engine (23 KPIs), health score | Done | `src/kpi_engine.py`, `src/health_score.py` |
| Anomaly detection, root cause, forecasting | Done | `src/anomaly.py`, `src/rca.py`, `src/forecast.py` |
| A/B testing, churn model, segmentation, dependency graph | Done | `src/experiments.py` and others |
| FastAPI (14 endpoints), grounded assistant | Done | `api/` |
| Web dashboard (8 tabs), Power BI pack | Dashboard published; Power BI is a build guide, no `.pbix` | `powerbi/` |
| Evaluation, README, interview guide, literature review | Done | `docs/` |
Not done: a `.pbix` file, the dashboard pages for the dependency graph and the assistant, a wider literature search, any real-data test.

## 2. Finish and publish (about 1 week of evenings)
| Step | Time | Done when |
|---|---|---|
| Rebuild from scratch on your machine with the README commands and run the 91 tests | 1 to 2 h | all suites pass; if K-Means counts differ slightly, note the library versions |
| Push to GitHub with a clear first screen: one-line pitch, architecture diagram, 3 result bullets, quick start | 1 h | repo opens to a readable README. Do not commit `data/raw` or the `.duckdb` file |
| Add the dashboard link and 3 screenshots (overview, anomalies, experiments) to the README | 1 h | a reader sees the product in 10 seconds |
| Build the Power BI file from `powerbi/BUILD_GUIDE.md`, export screenshots | 2 to 3 h | 10 pages built; the DAX measures are untested, so expect to fix a few |
| Record a 3-minute demo using the order in `docs/interview_guide.md` | 1 to 2 h | link in README and resume |
| Put the 3 resume bullets on your resume; keep the one that matches the role first | 30 min | numbers match the evaluation report exactly |
| Rehearse the 2-minute and 5-minute explanations aloud, twice | 1 h | you say "synthetic data with planted incidents" in the first 30 seconds |

## 3. Close the known gaps (optional, about 2 to 3 weeks)
Ordered by how much each improves the project's credibility.
1. **Test on a public real dataset.** Run the KPI engine, anomaly detection and data-quality rules on one public e-commerce or SaaS-style dataset. This answers "it is all synthetic" better than any other change. Expect the first run to need new rules.
2. **Wider literature search** on the three gap claims, plus customer segmentation, KPI health indices and multi-dimensional anomaly detection. Update `docs/literature_review.md`, and only then use the word "novel".
3. **Hold-out the thresholds.** Tune anomaly thresholds and health weights on one generated company and score them on a second seed. This removes the "tuned on the same data" weakness.
4. **Improve the weakest results.** Detect small incidents inside large totals (A4 in total revenue); calibrate the DAU and revenue forecast intervals; try CUPED in the A/B module.
5. **Add the missing dashboard pages** (dependency graph, assistant) and make the dashboard read live from the API instead of fixed files.

## 4. If this became a real product (outline)
| Stage | What changes |
|---|---|
| Month 1: ingestion | Replace the generator with real extracts; write the data contract and rules first; run the DQ pipeline as a gate before KPI computation |
| Month 2: KPI layer | Register the company's own KPI definitions in the metadata table with the finance and product owners signing each one off; compute incrementally by day |
| Month 3: alerts | Run detection after each load; start with Critical-only alerts and the 2-day confirmation policy; collect "useful / noise" labels from the people receiving alerts |
| Month 4 onward | Retune thresholds on those labels; add root cause to alerts; enable the assistant for a small group with the verifier on and the language-model rewrite off at first |
Risks: alert fatigue, KPI definitions that people dispute, data contracts that drift, and a verifier that is only as good as the question patterns it knows.

## 5. How to present it
- **Applying for data or product analyst roles:** lead with the KPI engine, the A/B decision rule and the data-quality result. Show the dashboard.
- **Applying for ML or engineering roles:** lead with the API, the verifier-gated assistant, the tests and the architecture.
- **In every case:** say what is synthetic, say what failed (the unified anomaly score, LightGBM against logistic, the missed small incident), and say what you would test next. That reads as judgement.
