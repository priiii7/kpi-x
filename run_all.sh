#!/usr/bin/env bash
# Rebuild everything from scratch (about 15 to 25 minutes). Usage: bash run_all.sh
set -euo pipefail
python src/generate_data.py
python src/dq_pipeline.py all
python src/kpi_engine.py build
python src/anomaly.py && python src/forecast.py && python src/experiments.py
python src/health_score.py && python src/rca_eval.py
python src/churn_model.py && python src/feature_impact.py && python src/segmentation.py && python src/dependency_graph.py
python src/export_powerbi.py
for t in kpi_engine anomaly health rca forecast experiments phase8 assistant api dq; do python tests/test_$t.py; done
echo "Done. Start the API with: uvicorn api.main:app --port 8000"
