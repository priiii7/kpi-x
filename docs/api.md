# KPI-X API reference

```bash
pip install -r requirements.txt
uvicorn api.main:app --port 8000          # interactive docs: http://localhost:8000/docs   |   schema: docs/openapi.json
export ANTHROPIC_API_KEY=...              # optional: enables use_llm=true (rewrites a verified draft; output is re-verified)
export ANTHROPIC_MODEL=...                # optional, default claude-sonnet-5-5 (check your account's available models)
```

All endpoints are read-only. Data access goes through `api/assistant/sqlguard.py` (validator + read-only DuckDB with external access disabled).

| Endpoint | Purpose | Notable parameters |
|---|---|---|
| `GET /health` | status, data-through date, whether an LLM key is configured | |
| `GET /kpis` | catalogue with grains, dimensions, direction and latest health | `category=headline\|component` |
| `GET /kpi/{name}` | definition, formula, interpretation, caveats, latest/previous/year-ago value, health, **the SQL that produced it** | |
| `GET /kpi/{name}/trend` | time series | `grain=day\|month`, `start`, `end`, `dim`+`value` (value must exist in the data), `limit` |
| `GET /kpi/{name}/anomalies` | alerts from the Phase 5 detectors (calendar-aware, 2-day confirmation) | `dim`+`value`, `start`, `end`; daily KPIs only |
| `GET /kpi/{name}/root-cause` | contribution by slice (rate vs mix for ratios), concentration test, T2 placebo p, T3 difference-in-differences | `base_start/end`, `cur_start/end`, `grain`, `dims`, `top`, `evidence` |
| `GET /forecast/{metric}` | next-28-day forecast with 80% interval and walk-forward accuracy | `metric` in revenue, dau, conversion; `horizon` 1-28 |
| `GET /experiments`, `GET /experiments/{id}` | stored readouts and decisions | |
| `POST /experiments/analyze` | analyse any control/treatment counts: lift, Newcombe CI, p, Cohen's h, SRM, MDE, power, Type S/M, decision | body `AnalyzeRequest` |
| `GET /segments`, `GET /segments/customer/{id}` | segment profiles and a customer's segment | |
| `GET /data-quality` | impact-weighted DQ score (raw vs warehouse), gates, per-defect detection precision/recall, impact table | |
| `POST /ask` | grounded natural-language answer with evidence, assumptions, executed SQL and verification | `{"question": "...", "use_llm": false}` |

## Examples
```bash
curl 'localhost:8000/kpi/conversion_rate/root-cause?base_start=2025-04-20&base_end=2025-06-09&cur_start=2025-06-10&cur_end=2025-07-20&grain=day&dims=device'
curl -X POST localhost:8000/experiments/analyze -H 'content-type: application/json' \
     -d '{"control_conversions":300,"control_users":4000,"treatment_conversions":400,"treatment_users":4000,"practical_threshold":0.01}'
curl -X POST localhost:8000/ask -H 'content-type: application/json' -d '{"question":"Why did revenue fall last month?"}'
```

## Response of `/ask`
`answer` (every number cites `[E#]`), `mode` (`template` | `llm_verified` | `template_fallback` | `clarification` | `refusal` | `error`), `evidence` (numbered items with value, unit, source),
`assumptions` (e.g. how "last month" was interpreted), `sql` (statements executed for this question), `verification` (numbers checked, issues), `llm` (whether a rewrite was attempted and why it was rejected).
