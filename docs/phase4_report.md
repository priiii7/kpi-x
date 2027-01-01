# Phase 4: Data quality pipeline

**Result.** Raw-layer data-quality score **60.46**, warehouse score **98.24**. All 11 post-load gates pass. Every raw row is accounted for (loaded, quarantined, or removed as a duplicate). Raw dollars reconcile to the cent (raw 57,527,668.83 = loaded 57,015,243.51 + removed duplicates 512,425.32; difference 2e-6 USD). The detection rules found all 13 injected defect classes with precision = recall = 1.0 against the generator's defect log. Tests: 12 DQ tests, 90 across the project, all passing on the rebuilt warehouse.

## What the pipeline does
1. **Contract and schema drift** (`dq_rules.CONTRACT`, `dq_pipeline.register`). Each raw table has an expected column set with aliases. `marketing_spend.spend` becomes `spend_usd` from 2025-07-01. The pipeline maps the alias and logs it, so spend is not silently NULL. Left uncorrected, this would distort spend, CAC and ROI by about 33%, the largest single distortion in the impact table.
2. **Declarative rules** (`dq_rules.RULES`, about 38). Each rule has a dimension (completeness, validity, uniqueness, consistency, outlier), a severity, an action (`quarantine`, `dedupe`, `repair_null`, `flag`) and the SQL that selects its violating rows. Violations go to `dq.violations` and per-rule counts to `dq.rule_results`.
3. **Actions.** Duplicates are removed (the valid copy is kept). Impossible values are quarantined with the reason. Invalid session durations are repaired to NULL and the visit is kept, so visit counts and the signups identity stay intact. Null session regions are restored from the customer's region. Missing values with no KPI impact are kept as NULL, never imputed. Everything is logged in `dq.quarantine`, `dq.repair_log` and `dq.reconciliation`.
4. **Price-aware outlier rule.** A transaction is compared with the expected price from its subscription or the catalogue, not with a median. It catches all 20 planted 100x amounts. The old median heuristic caught 17. The 3 it missed likely produced false revenue alerts in earlier phases.
5. **Post-load gates** (`dq_finalize.py`). These cover row reconciliation, referential integrity (6 FK checks), one acquisition session per customer, the signups identity, financial reconciliation, and zero residual violations of fixable rules.
6. **Impact-weighted score.** The score is 100 × (1 − the sum, over defect classes, of the relative distortion of the most affected headline KPI if the class were left uncorrected). It measures the effect on KPIs, not the share of bad rows. This is my own construction, so read it as a transparent index and not as a standard.
7. **Monitoring.** A p-chart per rule with exact binomial 3-sigma limits, a dispersion check and a power curve (`docs/img/dq_monitoring.png`). It shows how large an extra defect rate must be to alarm with 80% power.

## Detection against ground truth
| Defect class | Injected | Detected | FP | FN |
|---|---:|---:|---:|---:|
| events duplicate | 5,318 | 5,318 | 0 | 0 |
| transactions duplicate | 265 | 265 | 0 | 0 |
| customers duplicate | 149 | 149 | 0 | 0 |
| sessions negative duration | 2,301 | 2,301 | 0 | 0 |
| sessions impossible duration | 1,185 | 1,185 | 0 | 0 |
| transactions negative amount | 50 | 50 | 0 | 0 |
| transactions epoch date | 57 | 57 | 0 | 0 |
| transactions future date | 54 | 54 | 0 | 0 |
| transactions 100x outlier | 20 | 20 | 0 | 0 |
| events orphan customer | 1,105 | 1,105 | 0 | 0 |
| marketing spend null impressions | 49 | 49 | 0 | 0 |
| sessions null region | 34,361 | 34,361 | 0 | 0 |
| sessions null device | 181,042 | 181,042 | 0 | 0 |

The defects are synthetic and were injected by my own generator. Perfect recall shows the rules match the defect log. It does not show they would catch unknown defects in real data.

## Defects that cannot be fixed
181,042 sessions have a missing device. Nothing in the data can restore it, so they are reported as `unknown`. This leaves 1.6% residual distortion for device-sliced KPIs, and it is the main reason the warehouse score is 98.24 and not 100.

## Effect on earlier phases
The KPI layer (652,275 KPI values) and every downstream artifact (anomalies, forecast, experiments, health, RCA, churn, feature impact, segmentation, dependency graph) were rebuilt on the cleaned warehouse. All earlier test suites still pass. I did not diff the new artifacts against the pre-DQ ones, so I can't give exact before and after figures for individual KPIs. The reports for phases 5–9 were generated before this rebuild. Re-run `src/make_phase{5..9}_report.py` to refresh their numbers.

## Reproduce
```bash
python src/generate_data.py && python src/dq_pipeline.py all     # replaces load_warehouse.py
python src/kpi_engine.py build                                   # the kpi schema must be rebuilt after the DQ rebuild
python tests/test_dq.py
curl localhost:8000/data-quality                                 # score, detection and impact tables
```
