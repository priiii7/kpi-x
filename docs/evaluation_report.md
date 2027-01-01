# KPI-X evaluation and ablations

All results are on synthetic data with planted ground truth (company Lumen, seed 42), so every number below measures how well each method recovers what was planted. None of it shows performance on real business data. Figures come from the artifacts in `data/artifacts/` after the Phase 4 rebuild.

## 1. Data quality
| Measure | Result |
|---|---|
| Impact-weighted score, raw layer to warehouse | 60.46 to 98.24 |
| Post-load gates | 11 of 11 pass |
| Detection of 13 injected defect classes | precision = recall = 1.00 |
| Row and dollar reconciliation | exact (raw 57,527,668.83 = loaded 57,015,243.51 + removed duplicates 512,425.32) |
| 100x price outliers caught | 20 of 20 (the earlier median heuristic caught 17) |
Limit: defects were injected by the same generator, so recall shows the rules match the defect log, not that they would find unknown defects. 181,042 sessions with a missing device cannot be restored and stay as `unknown`.

## 2. Anomaly detection
Scored against 10 planted incident-series pairs (events A2, A3, A4 in specific series) and a holiday that must not alert.

| Variant (method) | Point F1 | Event recall | Event precision | Holiday false-alarm days |
|---|---:|---:|---:|---:|
| Raw z-score | 0.382 | 0.60 | 0.356 | 10 |
| Raw unified | 0.111 | 0.70 | 0.205 | 7 |
| Weekday-adjusted z-score | 0.269 | 0.80 | 0.306 | 72 |
| Weekday-adjusted unified | 0.155 | 0.70 | 0.182 | 69 |
| Weekday + calendar, z-score | 0.303 | 0.80 | 0.344 | 0 |
| Weekday + calendar, unified | 0.175 | 0.70 | 0.193 | 0 |
| Weekday + calendar, unified + 2-day policy | 0.173 | 0.60 | 0.229 | 0 |

What this shows:
- Weekday adjustment raises event recall (0.60 to 0.80 for z-score and 0.70 for unified) but multiplies holiday false alarms (10 to 72) until the calendar rule removes them (to 0). The calendar rule is what makes the weekday adjustment usable.
- **The unified score did not beat the best single detector.** A plain z-score has higher point F1 and event precision in every variant. The unified score's case rests on being one comparable scale across detectors, not on accuracy, and this evaluation does not show an accuracy gain from it.
- The 2-day confirmation policy cuts false clusters (67 to 37) and raises event precision (0.193 to 0.229) at the cost of event recall (0.70 to 0.60).
- Detected: the mobile conversion drop (A2) at delay 0, the DE and FR payment outage (A4) in their country slices, and the paid-social visit spike (A3). Missed: the A3 conversion dilution in total conversion, and A4 in total revenue (peak score 2.16, below threshold). A small incident hidden in a large total is the weakness.
Limit: 10 incident-series pairs is a small sample; a difference of one event moves event recall by 0.10.

## 3. Root cause analysis
Rank of the planted slice(s) among the candidate slices (40 country x segment slices for the churn cases, fewer for the others), 8 planted cases. A hit means every true slice is in the top k, where k is the number of true slices.

| Method | Top-k hit rate | Mean reciprocal rank |
|---|---:|---:|
| Full (rate and mix, with evidence tiers) | 0.750 | 0.844 |
| Rate only (6 cases) | 0.667 | 0.792 |
| Percent change | 0.625 | 0.760 |
| Correlation | 0.375 | 0.482 |
| Size (largest slice) | 0.250 | 0.487 |
In the assistant, turning root cause on identified the planted cause in 8 of 8 cases versus 2 of 8 with it off.
Failures: the logo-churn version of the US-Enterprise case ranks the true slice 4th (top contributor was US Mid-Market), and the A4 payment outage ranks the US first with a DiD ratio of 0.19, so the method named the wrong slice there. The T3 difference-in-differences estimate for A1 MRR churn is 2.6x against a planted hazard of 5x, so it gets direction and rough size, not the magnitude. T3 is quasi-causal and assumes parallel trends.
Limit: 8 cases.

## 4. Health score
| Weighting | AUC on 743 labelled KPI-months (7 positives) |
|---|---:|
| Fitted weights, shrunk toward equal | 0.886 |
| Equal weights | 0.857 |
| Median of random weights | 0.853 |
| Unshrunk (shrinkage 1.0) | 0.902 |
The `target` component alone scores 0.917 (weight 0.41 after shrinkage), the strongest single component. With only 7 positive labels, the AUC differences are within noise, so the evidence for fitted over equal weights is weak. Shrinkage was kept for stability, not because it won on AUC.

## 5. Forecasting (walk-forward, selection on folds 1 to 6, scores on folds 7 to 12)
| Series | Selected model | Held-out MAPE % | Skill vs seasonal naive |
|---|---|---:|---:|
| DAU | SARIMAX | 1.96 | +0.39 |
| Conversion | SARIMAX | 5.57 | +0.02 |
| Retention | naive | 7.04 | 0.00 |
| Revenue | 28-day moving average | 14.20 | +0.26 |
Revenue is hard to forecast: no model got below 14% MAPE. For retention the naive model won, so no tested model beat repeating the last value. The 80% intervals cover 69% to 82% of held-out points (DAU 69%, revenue 73%, conversion 75%, retention 82%), so the intervals for DAU and revenue are too narrow.

## 6. A/B testing
- Monte Carlo coverage of the Newcombe 95% interval is 0.945 to 0.955 across 12 scenarios (Wald is similar), and the rejection rate under the null is 0.045 to 0.053. The tests are correctly sized.
- Stopping at the first significant of 5 looks gives a false-positive rate of 13.4%, against 4.5% when only the final look is used. Peeking nearly triples false positives.
- A decision rule that ships only if the interval's lower bound clears the practical threshold ships 0.0% to 1.1% of null effects across the 6 null cells, against 2.4% to 2.9% under "ship if p < 0.05". The cost is power: at 2000 per arm and a true +2pp effect, it ships 21% of the time versus 65%.
- On the 6 planted experiments the decisions were: 1 ship, 1 conflict (conversion up, revenue per user not), 2 underpowered, 1 sample-ratio mismatch (do not trust), 1 no meaningful effect.

## 7. Churn model and feature impact
| Model (at-risk payers, temporal split, n = 11,951) | ROC-AUC | Top-10% lift |
|---|---:|---:|
| Logistic | 0.642 | 2.08 |
| LightGBM | 0.639 | 2.05 |
| Oracle (given the hidden engagement variable) | 0.653 | 2.23 |
| Base-rate prior | 0.600 | 1.59 |
| Heuristic: usage decline | 0.473 | 1.11 |
- Logistic matches LightGBM, so the gradient-boosted model adds nothing here. The oracle ceiling of 0.653 shows how little room is left, because the data's churn signal is mostly hidden.
- The usage-decline heuristic scores below chance (0.473).
- The confounding trap: smart-search users have higher engagement (0.693 vs 0.633). The naive risk ratio is 0.73 and the adjusted (IPW) ratio is 0.79, against a planted 0.78. For ai_summary the naive ratio is 0.89, the adjusted ratio 0.95 and the planted truth 1.0 (no effect), so adjustment moves the estimate toward the truth. The adjusted interval (0.84 to 1.10) includes 1.

## 8. Segmentation
Dormant rule plus K-Means (k = 5): silhouette 0.287, stability ARI 0.99. K-Means k was chosen at 5 on stability and Davies-Bouldin, though silhouette is flat across k = 3 to 8 (0.25 to 0.29), so the clusters are not sharply separated. The segments explain future activity (eta-squared 0.62) about as well as simple RFM quintile rules (0.63), so K-Means adds little over rules on that measure.

## 9. Grounded assistant (46-question suite)
| Measure | Final | First run |
|---|---:|---:|
| Intent accuracy | 1.00 | 1.00 |
| Fact accuracy on checked answers | 1.00 | 0.946 |
| Numbers checked | 330 | 318 |
| Corruption detection by the verifier | 0.894 | 0.873 |
| False positives on benign rewrites | 0.000 | 0.025 |
| Unfaithful LLM rewrites reaching the user: without / with verifier | 219 / 219 | 207 / 207 |
The verifier lets through 6 of 219 unfaithful rewrites in the final run (11 of 207 in the first run). The first run found bugs (a masking bug, citation-scoped matching) that were then fixed, so the final numbers come after tuning on this same suite and are optimistic. The verifier catches 89% of corruptions, not all.

## 10. What is not shown
- No real-data test of any component.
- Small ground-truth sets (8 RCA cases, 10 anomaly pairs, 7 health positives, 6 experiments).
- Thresholds, weights and model selection were tuned on the same synthetic company, with a held-out split only for forecasting.
- No latency or scale test beyond the 298k-customer warehouse.
