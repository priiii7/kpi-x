# Phase 2: reproduce
```bash
pip install -r requirements.txt
python src/generate_data.py                 # ~30s, ~2.4GB peak RAM (use --scale 0.2 on small machines)
python src/load_warehouse.py                # applies sql/schema.sql, cleans, logs rejects -> data/kpix.duckdb
python src/validate_ground_truth.py         # proves A1-A4, S1, confounding trap and experiment effects are in the data
```

# Phase 3: KPI engine
```bash
python src/load_warehouse.py                 # (re)load; now also quarantines 100x charge outliers
python src/kpi_engine.py build               # sql/kpi_layer.sql + kpi.kpi_metadata + kpi.kpi_values (~1.5 min)
python src/kpi_engine.py catalog             # regenerate docs/kpi_catalog.md from the metadata table
python tests/test_kpi_engine.py              # 11 tests: raw-SQL parity, slice additivity, derived KPIs, planted shifts, add-a-KPI
```
Ad-hoc slicing (used by root-cause analysis later):
```python
from kpi_engine import KPIEngine
eng = KPIEngine()
eng.df("churn", "month", group_by=["country", "segment"], where="plan = 'Enterprise'")
```

# Phase 5: anomaly detection + KPI health score
```bash
python src/kpi_engine.py build               # (re)build; now includes the `visits` KPI
python src/anomaly.py                        # 5 detectors x 3 inputs, evaluation vs ground truth -> data/artifacts, docs/img (~1 min)
python src/health_score.py                   # health score, weight sensitivity, LOEO validation, status cut-offs
python src/make_phase5_report.py             # regenerates docs/phase5_report.md from the artifacts
python tests/test_anomaly.py; python tests/test_health.py
```

# Phase 6: root-cause analysis
```bash
python src/kpi_engine.py build               # adds the `mrr_churn` KPI (dollar-weighted churn); numerators are now COALESCEd to 0
python src/rca_eval.py                       # 8 planted cases x 5 ranking methods, null calibration, T2/T3 evidence -> data/artifacts
python src/make_phase6_report.py             # docs/phase6_report.md + docs/img/rca_contributions.png
python tests/test_rca.py
```
Programmatic use:
```python
from rca import RCA
r = RCA()
print(r.explain("revenue", "month", ("2025-01-01","2025-03-01"), ("2025-04-01","2025-06-01")))
r.decompose("conversion_rate", "day", base, cur, ["channel"])          # rate/mix columns for ratio KPIs
r.did("conversion_rate", "day", ["device"], lambda d: d.device == "mobile", base, cur)   # quasi-causal tier
```

# Phase 7: forecasting + A/B testing
```bash
pip install scipy statsmodels lightgbm prophet     # (matplotlib, scikit-learn from earlier phases)
python src/forecast.py                       # 12 walk-forward folds x 8 models x 4 series + churn + next-28-day forecast (~3 min)
python src/experiments.py                    # 6 warehouse experiments, decisions, Monte Carlo validation of the statistics
python src/make_phase7_report.py             # docs/phase7_report.md
python tests/test_forecast.py; python tests/test_experiments.py
```
Any user-supplied numbers (what the API / assistant will call):
```python
from experiments import analyze_counts, decide
r = analyze_counts(xc=300, nc=4000, xt=360, nt=4000, delta=0.005)   # lift, Newcombe CI, p, Cohen's h, SRM, MDE, power, Type S/M
decide(r, delta=0.005)                                              # -> ('SHIP' | 'INCONCLUSIVE: UNDERPOWERED' | ..., reason)
```

# Phase 8: churn model, causal check, segmentation, dependency graph
```bash
pip install shap networkx lightgbm scikit-learn
python src/churn_model.py                    # temporal split, LightGBM/logistic/prior/heuristic/ORACLE, SHAP + permutation + PDP (~1 min)
python src/feature_impact.py                 # smart_search vs ai_summary: naive vs adjusted vs oracle risk ratios (~2 min)
python src/segmentation.py                   # dormant rule + K-Means on active customers, RFM comparison, validity (~3 min)
python src/dependency_graph.py               # kpi.kpi_dependencies, identity checks, IV attempt, propagation check
python src/make_phase8_report.py             # docs/phase8_report.md
python tests/test_phase8.py
```

# Phase 9: API + grounded assistant
```bash
uvicorn api.main:app --port 8000             # docs at /docs; see docs/api.md
python src/assistant_eval.py                 # 46-question suite, verifier corruption matrix, LLM failure modes, ablations (~3 min)
python src/make_phase9_report.py             # docs/phase9_report.md
python tests/test_assistant.py; python tests/test_api.py
```

# Full rebuild from scratch (the zips exclude data/raw, kpix.duckdb and large parquet files)
```bash
pip install -r requirements.txt
python src/generate_data.py && python src/dq_pipeline.py all        # seeded; DQ pipeline replaces load_warehouse.py (cleaned warehouse + dq schema)
python src/kpi_engine.py build                                       # KPI layer + metadata + 652k KPI values
python src/anomaly.py && python src/forecast.py && python src/experiments.py
python src/health_score.py && python src/rca_eval.py
python src/churn_model.py && python src/feature_impact.py && python src/segmentation.py && python src/dependency_graph.py
for t in kpi_engine anomaly health rca forecast experiments phase8 assistant api dq; do python tests/test_$t.py; done    # 91 tests
```
Note: K-Means results can differ by a few customers across library versions; thresholds in tests allow for this.
