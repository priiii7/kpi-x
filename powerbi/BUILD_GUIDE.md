# KPI-X Power BI build guide

A .pbix file cannot be produced in this environment, so this folder gives you the data model, the measures and a page-by-page build you can follow in Power BI Desktop in roughly 1 to 2 hours.

## 1. Load the data
Get Data > Text/CSV, load every file in `data/` (all UTF-8, comma-separated). `fact_kpi_value.csv` is 46 MB and 652k rows; Import mode handles it.
Create a helper table `Grain` (Enter Data) with one column `Grain` holding the rows `day` and `month`.

## 2. Relationships (star schema)
| From (many) | To (one) | Key |
|---|---|---|
| fact_kpi_value[kpi_name] | dim_kpi[kpi_name] | many-to-one, single |
| fact_kpi_value[period_start] | dim_date[date] | many-to-one, single |
| fact_health[kpi] | dim_kpi[kpi_name] | many-to-one |
| fact_forecast[date] | dim_date[date] | many-to-one |
| fact_anomaly, fact_rca, fact_experiment, fact_dq_* | none | read as standalone tables |
`dim_slice` (dim_name, dim_value) drives the slice slicers. Do not relate it to the fact; filter on `fact_kpi_value[dim_name]` and `[dim_value]` with two slicers.
Set `fact_kpi_value[dim_name]` and `[grain]` to hidden, and sort `dim_date[month_name]` by `month_start`.

## 3. Add measures
Paste `measures.dax` into a new Measures table. Format `Latest Value` dynamically by the KPI's `unit` column, or create one card per KPI.

## 4. Why the model is long format
Each row in `fact_kpi_value` is already a finished KPI value for a KPI, grain, period and slice, plus its numerator and denominator. Ratio KPIs (conversion, churn, margin) must never be summed across dates or slices. Use the stored `value`, or rebuild from `numerator` / `denominator` with `Ratio From Parts`. This is the same rule the KPI engine follows.

## 5. The 10 pages
| # | Page | Visuals | Source |
|---|---|---|---|
| 1 | Executive overview | 6 KPI cards (Revenue, MAU, conversion, paid conversion, churn, ARPU) with `MoM %`, `YoY %` and `MoM Good Flag` as conditional colour; revenue line by month; health status counts | fact_kpi_value, fact_health |
| 2 | KPI explorer | KPI slicer (dim_kpi[display_name]), Grain slicer, line chart of `KPI Value` by date | fact_kpi_value |
| 3 | Slice drill-down | dim_name and dim_value slicers; `KPI Value (Slice)` by date; bar of the latest month across a dimension's values | fact_kpi_value |
| 4 | KPI health | table of health, status, explanation sorted ascending; counts of Healthy / Warning / Critical | fact_health |
| 5 | Anomalies | table of alerts with severity, deviation %, planted flag; `Alerts` and `Alert Share Planted` cards | fact_anomaly |
| 6 | Root cause | table of cases with top contributor, T1, T2 placebo p, T3 DiD ratio; keep the evidence-tier note from the dashboard | fact_rca |
| 7 | Forecast | line chart of actuals and forecast with lo80 and hi80 as an error band; accuracy table | fact_kpi_value, fact_forecast, fact_forecast_accuracy |
| 8 | Experiments | forest plot (error bars from `CI Low (pp)` and `CI High (pp)`), decision table, SRM flag | fact_experiment |
| 9 | Segments and churn | share of customers vs share of revenue by segment; SHAP importance bar | dim_segment, fact_churn_importance |
| 10 | Data quality | raw and warehouse score cards (98.24 and 60.46), distortion bar, detection table | fact_dq_impact, fact_dq_detection |

## 6. Design rules to keep
- Colour a change by whether it is good for the business, not by its sign (`MoM Good Flag`, with the KPI's direction).
- Show intervals next to lifts and forecasts. Never show a lift alone.
- Put the data's end date and the words "synthetic data" in a footer on every page.
- Define each KPI once, in `dim_kpi[business_meaning]` and `[caveats]`, and show it in a tooltip page.

## 7. Refresh
All tables come from the files in `data/`. Re-run the pipeline (`docs/phase2_run.md`) and re-export the tables to refresh.
