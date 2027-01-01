"""Export the star-schema CSVs used by powerbi/BUILD_GUIDE.md.  Run after the KPI engine and model scripts: python src/export_powerbi.py"""
import os, duckdb, pandas as pd
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
A, O = os.path.join(ROOT, "data", "artifacts") + os.sep, os.path.join(ROOT, "powerbi", "data") + os.sep
os.makedirs(O, exist_ok=True)
c = duckdb.connect(os.path.join(ROOT, "data", "kpix.duckdb"), read_only=True)
kv = c.execute("select kpi_name,grain,period_start::date as period_start,dim_name,dim_value,numerator,denominator,value from kpi.kpi_values").fetchdf()
kv.to_csv(O + "fact_kpi_value.csv", index=False)
c.execute("select kpi_name,display_name,category,business_meaning,formula_text,unit,additivity,direction,interpretation,caveats from kpi.kpi_metadata").fetchdf().to_csv(O + "dim_kpi.csv", index=False)
d = pd.DataFrame({"date": pd.date_range("2024-01-01", "2025-12-31")})
d["year"] = d.date.dt.year; d["quarter"] = "Q" + d.date.dt.quarter.astype(str)
d["month_start"] = d.date.dt.to_period("M").dt.start_time.dt.date
d["month_name"] = d.date.dt.strftime("%b %Y"); d["weekday"] = d.date.dt.day_name(); d["is_weekend"] = d.date.dt.weekday >= 5
d["date"] = d.date.dt.date; d.to_csv(O + "dim_date.csv", index=False)
kv[kv.dim_name != "total"][["dim_name", "dim_value"]].drop_duplicates().sort_values(["dim_name", "dim_value"]).to_csv(O + "dim_slice.csv", index=False)
for src, dst in [("kpi_health_latest.csv", "fact_health.csv"), ("anomaly_events.csv", "fact_anomaly.csv"), ("rca_evidence.csv", "fact_rca.csv"),
                 ("experiment_results.csv", "fact_experiment.csv"), ("segmentation_profile.csv", "dim_segment.csv"), ("forecast_next28.csv", "fact_forecast.csv"),
                 ("forecast_summary.csv", "fact_forecast_accuracy.csv"), ("dq_impact_score.csv", "fact_dq_impact.csv"),
                 ("dq_detection_eval.csv", "fact_dq_detection.csv"), ("churn_importance.csv", "fact_churn_importance.csv")]:
    pd.read_csv(A + src).to_csv(O + dst, index=False)
print("wrote", len(os.listdir(O)), "files to", O)
