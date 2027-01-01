# KPI-X: Explainable KPI Intelligence and Decision Analytics Platform

KPI-X computes business KPIs from a SQL warehouse, flags when one moves, explains why with graded evidence, forecasts the next 28 days, judges A/B tests, and answers questions in plain language without letting a language model invent a number.Live dashboard: https://kpi-x-dashboard.vercel.app

It runs on **Lumen**, a fictional freemium collaboration-software company, with seeded synthetic data (2024-01-01 to 2025-12-31, about 298k customers, 11.4M sessions, 10.6M events, 265k transactions). Incidents were planted in the data, so every detector and explainer is scored against a known answer. Nothing here describes a real business, and all results measure recovery of planted truth.

## Questions it answers
| Question | Module |
|---|---|
| What is each KPI, exactly? | `src/kpi_engine.py`: 23 KPIs defined in a metadata table, SQL generated from it |
| Is it healthy? | `src/health_score.py`: 0 to 100 score from five adverse-move components |
| Did something unusual happen? | `src/anomaly.py`: 5 detectors, weekday and holiday adjustment, 2-day confirmation |
| Why did it move? | `src/rca.py`: contribution, placebo and difference-in-differences evidence tiers |
| What happens next? | `src/forecast.py`: walk-forward, leakage-free |
| Did the experiment work? | `src/experiments.py`: Newcombe CI, SRM, power, decision rule |
| Who is at risk and who are our customers? | `src/churn_model.py`, `src/segmentation.py` |
| How do KPIs depend on each other? | `src/dependency_graph.py` |
| Can I trust the data? | `src/dq_pipeline.py`: contract, rules, repair, reconciliation, score |
| Can I just ask? | `api/assistant/`: grounded answers with citations and SQL |

## Architecture
```mermaid
flowchart LR
  G[generate_data.py<br/>seeded synthetic raw files] --> DQ[dq_pipeline.py<br/>contract, rules, quarantine, repair]
  DQ --> W[(DuckDB warehouse<br/>13 tables + dq schema)]
  W --> K[KPI engine<br/>metadata table to SQL]
  K --> V[(kpi.kpi_values<br/>652k values)]
  V --> A[Anomaly detection]
  V --> H[Health score]
  V --> R[Root cause analysis]
  V --> F[Forecasting]
  W --> E[Experiments]
  W --> M[Churn model + SHAP<br/>segmentation]
  V --> D[KPI dependency graph]
  A & H & R & F & E & M & D --> ART[(artifacts)]
  ART --> API[FastAPI<br/>14 endpoints]
  V --> API
  API --> AS[Grounded assistant<br/>NLU, SQL guard, evidence, verifier]
  ART --> DB[Web dashboard + Power BI pack]
```
Data flows one way. The warehouse is only written by the DQ pipeline, and the API reads through a read-only DuckDB connection with external access disabled.

## Data model
13 tables: customers, subscriptions, transactions, sessions, events, tickets, marketing_spend, experiments and assignments, and the product, plan and feature dimensions. See `docs/er_diagram.md` and `sql/schema.sql` (primary keys, foreign keys, CHECK constraints, indexes). The `kpi` schema holds the intermediate tables and `kpi.kpi_values`, one row per KPI, grain, period and slice.

## Planted ground truth
| Id | What was planted | Used to test |
|---|---|---|
| A1 | US-Enterprise churn x5 in Q2 2025 | RCA, health |
| A2 | Mobile conversion x0.55, 10 Jun to 20 Jul 2025 | anomaly, RCA |
| A3 | Low-quality paid-social campaign, Aug to Sep 2025 | anomaly, RCA, CAC |
| A4 | DE and FR payment outage, 12 to 14 Nov 2025 | anomaly, RCA |
| S1 | Expected year-end dip | holiday suppression |
| Trap | smart_search lowers churn hazard x0.78; ai_summary has no effect; both correlate with engagement | confounding check |
| Experiments | 6: win, conflict, null, underpowered, SRM, null | A/B decision rule |
| Defects | 13 injected classes plus a schema drift in `marketing_spend` | data-quality pipeline |

## Results at a glance
Full tables and the results that do not flatter the project are in `docs/evaluation_report.md`.
- Data quality: score 60.46 to 98.24, 11 of 11 gates, exact dollar reconciliation, 13 of 13 injected defect classes found.
- Root cause: full method places all true slices in the top k (k = number of true slices) in 6 of 8 cases (mean reciprocal rank 0.84, against 0.48 for correlation and 0.49 for largest-slice).
- Anomaly detection: weekday and calendar adjustment removes 72 holiday false-alarm days. The unified score does not beat a plain z-score on point F1.
- Forecasting: DAU MAPE 2.0%, conversion 5.6%, revenue 14.2% (hard for every model tried).
- A/B testing: stopping at the first significant of 5 looks gives 13.4% false positives against 4.5% for one final look.
- Churn: logistic regression (ROC-AUC 0.642) matches LightGBM (0.639); the ceiling given hidden engagement is 0.653.
- Assistant: 46-question suite with 100% intent accuracy; the verifier catches 89% of injected corruptions.
- Tests: 91 tests across 10 suites.

## Figures
| | |
|---|---|
| ![Anomaly detection](docs/img/anomaly_detection.png) | ![Root cause contributions](docs/img/rca_contributions.png) |
| ![Forecast backtest](docs/img/forecast_backtest.png) | ![A/B forest plot](docs/img/ab_forest.png) |
| ![Churn explainability](docs/img/churn_explainability.png) | ![KPI dependency graph](docs/img/kpi_dependency_graph.png) |

## Quick start
```bash
pip install -r requirements.txt
python src/generate_data.py && python src/dq_pipeline.py all     # raw files, cleaned warehouse, DQ report   (or run everything: bash run_all.sh)
python src/kpi_engine.py build                                   # KPI layer, metadata, 652k values
python src/anomaly.py && python src/forecast.py && python src/experiments.py
python src/health_score.py && python src/rca_eval.py
python src/churn_model.py && python src/feature_impact.py && python src/segmentation.py && python src/dependency_graph.py
for t in kpi_engine anomaly health rca forecast experiments phase8 assistant api dq; do python tests/test_$t.py; done
uvicorn api.main:app --port 8000                                 # docs at http://localhost:8000/docs
```
`export ANTHROPIC_API_KEY=...` is optional and only enables `use_llm=true`, which rewrites an already-verified answer and is re-verified. Rebuild order and notes: `docs/phase2_run.md`. Endpoints: `docs/api.md`.

## Repository layout
```
api/            FastAPI app, schemas, services
  assistant/    nlu, tools, evidence, compose, verify, sqlguard, llm, pipeline
sql/            schema.sql (DDL), kpi_layer.sql (intermediate tables and views)
src/            generator, DQ pipeline, KPI engine, detectors, models, evaluation, report builders
tests/          10 suites, 91 tests
docs/           ER diagram, scenario, KPI catalogue, phase reports, evaluation report, literature review, interview guide, roadmap, API reference, figures
powerbi/        star-schema CSVs (fact_kpi_value.csv is regenerated by src/export_powerbi.py), measures.dax, BUILD_GUIDE.md
dash/           the web dashboard's page source and data files
data/           raw/ and kpix.duckdb are rebuilt, not committed; artifacts/ holds model outputs
```
`src/load_warehouse.py` is the original minimal loader, kept for reference. `dq_pipeline.py` replaced it.

## Design decisions worth knowing
- **KPIs are data, not code.** Each KPI is a row in `kpi.kpi_metadata` with a formula, grain, dimensions, direction, thresholds and caveats. New KPIs register without engine changes.
- **Ratios are never summed.** Derived KPIs join numerators and denominators over a key spine, and slice sums are only claimed where attributes are immutable per customer.
- **Evidence tiers.** An explanation says whether it is arithmetic (T1), corroborated against placebo history (T2) or quasi-causal (T3), and the assistant's wording is checked against the tier.
- **No leakage.** Forecasts and health components use only data observable at the forecast origin, including the maturation lag of retention. Model selection uses early folds and scoring uses later ones.
- **Significance does not ship.** An experiment ships only if its interval's lower bound clears a practical threshold.
- **The LLM never supplies numbers.** Numbers come from SQL and statistics, the verifier checks every cited figure, and a failing rewrite is discarded in favour of the template answer.

## Research contribution
This is a systems and methods project on synthetic data. Its contributions are the way known pieces are combined and tested, and it makes no claim of a new algorithm.
1. **Evidence-graded root cause with a planted-truth benchmark.** Exact rate and mix decomposition, placebo windows and difference-in-differences are reported as separate tiers, and eight planted cases score each against simpler ranking rules.
2. **A KPI health score with defensible weights.** Weights come from fitting to labelled incidents with shrinkage toward equal weights and a sensitivity analysis, and the report shows where the fit is weak.
3. **Verifier-gated language assistant.** The model only rewrites verified drafts, and a corruption matrix measures how often an unfaithful rewrite gets through (6 of 219).
4. **Impact-weighted data-quality score.** A defect is scored by the KPI distortion it would cause, not by its share of rows.
5. **Honest evaluation.** Each module reports baselines, ablations and negative results.
`docs/literature_review.md` positions these against 17 checked sources and states the gap. It is a targeted review, not a systematic one, so a wider search is needed before calling any item novel.

## Limitations
Synthetic data with planted effects, tuned on one company; small ground-truth sets; a bounded set of question patterns in the assistant; no real-time ingestion or production deployment. See section 10 of the evaluation report.
