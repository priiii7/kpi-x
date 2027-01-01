#!/usr/bin/env python3
"""
Phase 7a -- KPI forecasting with leakage-safe walk-forward validation.

Series: revenue, DAU, visitor->signup conversion, D30 retention (daily, 28-day horizon); monthly logo churn (1-month horizon).
Models: naive, seasonal-naive, moving average (28d), seasonal moving average (same weekday, 4 wks), ETS (Holt-Winters damped, log),
        SARIMAX (log, weekly seasonality, holiday regressor), Prophet (weekly seasonality, holiday regressor), LightGBM (direct multi-horizon).

LEAKAGE CONTROLS
  * expanding-window origins every 28 days from 2025-01-01; the model only ever sees data <= origin - lag.
  * `lag` = observability lag. D30 retention for signup-date d is only known at d+37, so at origin T the history stops at T-37 and the
    effective horizon is 37+28 days. Using the value of a recent cohort would silently leak post-origin activity.
  * LightGBM trains on (T, h) pairs whose TARGET date T+h is <= last observed date; features use data <= T only (audited in tests).
  * test: altering every value after the origin must not change any forecast (tests/test_forecast.py).
  * model selection uses folds 1-6 only; the final comparison is reported on held-out folds 7-12.
  * calendar (holiday flag) is a known-in-advance regressor given to SARIMAX, Prophet and LightGBM.

  python src/forecast.py
"""
import os, sys, json, warnings, logging
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from kpi_engine import KPIEngine, ROOT
warnings.filterwarnings("ignore"); logging.getLogger("cmdstanpy").setLevel(logging.ERROR); logging.getLogger("prophet").setLevel(logging.ERROR)

H = 28
ORIGINS = [pd.Timestamp("2025-01-01") + pd.Timedelta(days=H * k) for k in range(12)]
INCIDENTS = [("2025-04-01", "2025-06-30"), ("2025-06-10", "2025-07-20"), ("2025-08-01", "2025-09-30"), ("2025-11-12", "2025-11-14"), ("2024-12-20", "2025-01-02"), ("2025-12-20", "2025-12-31")]
SERIES = {  # name: (kpi, grain, observability lag in days, log-scale multiplier)
    "revenue": ("revenue", "day", 0, 1), "dau": ("dau", "day", 0, 1), "conversion": ("conversion_rate", "day", 0, 100), "retention": ("retention", "day", 37, 100)}
DAILY_MODELS = ["naive", "snaive", "ma28", "smean4", "ets", "sarimax", "prophet", "lightgbm"]


# ---------------- data ----------------
def load(eng):
    cal = eng.con.execute("SELECT date_id, is_holiday_period FROM dates ORDER BY 1").df(); cal.date_id = pd.to_datetime(cal.date_id)
    hol = pd.Series(cal.is_holiday_period.astype(float).values, index=cal.date_id)
    full = pd.date_range("2024-01-01", "2025-12-31"); out = {}
    for name, (kpi, grain, lag, sc) in SERIES.items():
        d = eng.df(kpi, "day"); s = d.set_index(pd.to_datetime(d.period_start)).value.reindex(full)
        if kpi in ("revenue", "dau", "visits"): s = s.fillna(0)
        out[name] = s
    return out, hol


# ---------------- simple models ----------------
def _steps(train, targets): return np.array((targets - train.index[-1]).days)


def m_naive(train, targets, **k): return np.full(len(targets), train.iloc[-1])


def m_snaive(train, targets, **k):
    st = _steps(train, targets); back = 7 * np.ceil(st / 7).astype(int)
    return np.array([train.get(t - pd.Timedelta(days=int(b)), train.iloc[-1]) for t, b in zip(targets, back)])


def m_ma28(train, targets, **k): return np.full(len(targets), train.iloc[-28:].mean())


def m_smean4(train, targets, **k):
    st = _steps(train, targets); out = []
    for t, s in zip(targets, st):
        base = 7 * int(np.ceil(s / 7)); v = [train.get(t - pd.Timedelta(days=base + 7 * j)) for j in range(4)]; v = [x for x in v if x is not None and not np.isnan(x)]
        out.append(np.mean(v) if v else train.iloc[-28:].mean())
    return np.array(out)


# ---------------- statistical / ML models (log space) ----------------
def _lg(s, sc): return np.log1p(sc * s)
def _inv(x, sc): return np.maximum(np.expm1(x) / sc, 0)


def m_ets(train, targets, sc=1, **k):
    from statsmodels.tsa.holtwinters import ExponentialSmoothing
    y = _lg(train.iloc[-365:], sc); y.index = pd.DatetimeIndex(y.index, freq="D")
    r = ExponentialSmoothing(y, trend="add", damped_trend=True, seasonal="add", seasonal_periods=7).fit()
    f = r.forecast(int(_steps(train, targets).max())); return _inv(f.values[_steps(train, targets) - 1], sc)


def m_sarimax(train, targets, hol=None, sc=1, **k):
    from statsmodels.tsa.statespace.sarimax import SARIMAX
    y = _lg(train.iloc[-300:], sc); y.index = pd.DatetimeIndex(y.index, freq="D"); n = int(_steps(train, targets).max())
    fut = pd.date_range(y.index[-1] + pd.Timedelta(days=1), periods=n)
    r = SARIMAX(y, exog=hol.reindex(y.index).values[:, None], order=(1, 1, 1), seasonal_order=(0, 1, 1, 7)).fit(disp=False, maxiter=40)
    f = r.get_forecast(n, exog=hol.reindex(fut).values[:, None]).predicted_mean; return _inv(f.values[_steps(train, targets) - 1], sc)


def m_prophet(train, targets, hol=None, sc=1, **k):
    from prophet import Prophet
    y = _lg(train.iloc[-365:], sc); df = pd.DataFrame({"ds": y.index, "y": y.values, "hol": hol.reindex(y.index).values})
    m = Prophet(weekly_seasonality=True, yearly_seasonality=False, daily_seasonality=False); m.add_regressor("hol")
    m.fit(df); fut = pd.DataFrame({"ds": targets, "hol": hol.reindex(targets).values}); return _inv(m.predict(fut).yhat.values, sc)


def lgbm_training(train, hol, lag_steps, sc):
    """(features, target, meta) rows for every origin T in history and horizon h with T+h <= last observed date. No target is >= the fold origin."""
    y = _lg(train, sc); n = len(y); idx = y.index; maxh = lag_steps + H; v = y.values
    m28 = pd.Series(v).rolling(28).mean().values; m7 = pd.Series(v).rolling(7).mean().values
    rows = []; ts, hs = [], []
    for T in range(28, n - 1):
        for h in range(1, min(maxh, n - 1 - T) + 1): ts.append(T); hs.append(h)
    ts, hs = np.array(ts), np.array(hs); tgt = ts + hs
    X = np.column_stack([v[ts], v[ts - 1], v[ts - 6], m7[ts], m28[ts], v[ts] - m28[ts], idx[tgt].dayofweek, hol.reindex(idx[tgt]).values, hs])
    return X, v[tgt] - m28[ts], pd.DataFrame({"T": idx[ts], "target_date": idx[tgt], "h": hs}), m28


def m_lightgbm(train, targets, hol=None, sc=1, lag=0, **k):
    import lightgbm as lgb
    X, y, meta, m28 = lgbm_training(train, hol, lag, sc)
    mdl = lgb.LGBMRegressor(n_estimators=250, learning_rate=.05, num_leaves=15, min_child_samples=40, subsample=.8, subsample_freq=1, colsample_bytree=.8, random_state=0, verbose=-1).fit(X, y)
    v = _lg(train, sc).values; n = len(v); T = n - 1; st = _steps(train, targets)
    Xf = np.column_stack([np.full(len(st), v[T]), np.full(len(st), v[T - 1]), np.full(len(st), v[T - 6]), np.full(len(st), v[T - 6:T + 1].mean()), np.full(len(st), m28[T]),
                          np.full(len(st), v[T] - m28[T]), targets.dayofweek, hol.reindex(targets).values, st])
    return _inv(m28[T] + mdl.predict(Xf), sc)


MODELS = dict(naive=m_naive, snaive=m_snaive, ma28=m_ma28, smean4=m_smean4, ets=m_ets, sarimax=m_sarimax, prophet=m_prophet, lightgbm=m_lightgbm)


# ---------------- walk-forward evaluation ----------------
def run_fold(series, name, origin, hol, models=DAILY_MODELS):
    kpi, grain, lag, sc = SERIES[name]; last_obs = origin - pd.Timedelta(days=lag)
    train = series[:last_obs].dropna(); targets = pd.date_range(origin + pd.Timedelta(days=1), periods=H)
    actual = series.reindex(targets); keep = actual.notna().values; targets = targets[keep]; actual = actual[keep]
    out = {}
    for m in models:
        try: out[m] = MODELS[m](train, targets, hol=hol, sc=sc, lag=lag)
        except Exception as ex: out[m] = np.full(len(targets), np.nan); print("  fail", name, m, origin.date(), repr(ex)[:80])
    return targets, actual.values, out


def metrics(a, f):
    e = f - a; ok = ~np.isnan(e)
    if ok.sum() == 0: return dict(mae=np.nan, rmse=np.nan, mape=np.nan, bias=np.nan)
    return dict(mae=np.abs(e[ok]).mean(), rmse=np.sqrt((e[ok] ** 2).mean()), mape=np.mean(np.abs(e[ok]) / np.maximum(np.abs(a[ok]), 1e-9)) * 100, bias=e[ok].mean())


def overlaps(o):
    s, e = o + pd.Timedelta(days=1), o + pd.Timedelta(days=H); return any(s <= pd.Timestamp(b) and e >= pd.Timestamp(a) for a, b in INCIDENTS)


def evaluate(eng=None, names=("revenue", "dau", "conversion", "retention")):
    eng = eng or KPIEngine(read_only=False); data, hol = load(eng); rows = []; preds = []
    for name in names:
        for k, o in enumerate(ORIGINS):
            t, a, f = run_fold(data[name], name, o, hol)
            if len(t) == 0: continue
            for m, p in f.items():
                rows.append(dict(series=name, fold=k, origin=o, model=m, incident_fold=overlaps(o), n=len(t), total_ape=abs(p.sum() - a.sum()) / a.sum() * 100, **metrics(a, p)))
                preds.append(pd.DataFrame({"series": name, "fold": k, "model": m, "date": t, "actual": a, "forecast": p}))
            print(f"  {name} fold {k} {o.date()}", flush=True)
    return pd.DataFrame(rows), pd.concat(preds, ignore_index=True)


def monthly_churn(eng):
    from statsmodels.tsa.holtwinters import ExponentialSmoothing
    from statsmodels.tsa.arima.model import ARIMA
    d = eng.df("churn", "month"); s = d.set_index(pd.to_datetime(d.period_start)).value; s.index = pd.DatetimeIndex(s.index, freq="MS"); s = s.iloc[1:]   # first month has no active base
    rows = []
    for o in pd.date_range("2025-01-01", "2025-12-01", freq="MS"):
        tr = s[:o - pd.offsets.MonthBegin(1)]; a = s[o]
        fc = dict(naive=tr.iloc[-1], ma3=tr.iloc[-3:].mean(), ma6=tr.iloc[-6:].mean())
        try: fc["ets"] = float(ExponentialSmoothing(tr, trend="add", damped_trend=True).fit().forecast(1).iloc[0])
        except Exception: fc["ets"] = np.nan
        try: fc["arima"] = float(ARIMA(tr, order=(1, 0, 0), trend="c").fit().forecast(1).iloc[0])
        except Exception: fc["arima"] = np.nan
        for m, p in fc.items(): rows.append(dict(series="churn", origin=o, model=m, actual=a, forecast=p, ae=abs(p - a), ape=abs(p - a) / a * 100))
    return pd.DataFrame(rows)


def summarise(cv):
    sel = cv[cv.fold <= 5]; held = cv[cv.fold >= 6]; rows = []
    for name, g in cv.groupby("series"):
        best = sel[sel.series == name].groupby("model").mae.mean().idxmin(); sn = held[(held.series == name) & (held.model == "snaive")].mae.mean()
        for m, gm in g.groupby("model"):
            hm = held[(held.series == name) & (held.model == m)]; cl = hm[~hm.incident_fold]
            rows.append(dict(series=name, model=m, mae_all=gm.mae.mean(), rmse_all=gm.rmse.mean(), mape_all=gm.mape.mean(), mae_heldout=hm.mae.mean(), rmse_heldout=hm.rmse.mean(),
                             mape_heldout=hm.mape.mean(), mae_heldout_clean=cl.mae.mean() if len(cl) else np.nan, total28_ape_heldout=hm.total_ape.mean(),
                             skill_vs_snaive_heldout=1 - hm.mae.mean() / sn, selected_on_folds_1_6=(m == best)))
    return pd.DataFrame(rows)


# ---------------- intervals + next-period forecast ----------------
def conformal_coverage(preds, name, model, q=.8):
    """80% interval = forecast +- q-quantile of |error| from EARLIER folds (causal). Coverage measured on later folds."""
    p = preds[(preds.series == name) & (preds.model == model)].copy(); p["ae"] = (p.forecast - p.actual).abs(); cov = []
    for k in sorted(p.fold.unique()):
        past = p[p.fold < k]
        if p[p.fold < k].fold.nunique() < 3: continue
        w = np.quantile(past.ae, q); cur = p[p.fold == k]; cov.append(((cur.actual >= cur.forecast - w) & (cur.actual <= cur.forecast + w)).mean())
    return float(np.mean(cov)) if cov else np.nan


def next_forecast(eng=None, names=("revenue", "dau", "conversion")):
    """Fit each series' selected model on ALL data and forecast the next 28 days; 80% interval = +-quantile of |CV error| (all folds)."""
    eng = eng or KPIEngine(read_only=False); art = os.path.join(ROOT, "data", "artifacts"); sel = json.load(open(f"{art}/forecast_selected.json"))["selected"]
    preds = pd.read_csv(f"{art}/forecast_cv_predictions.csv.gz", parse_dates=["date"]); data, hol = load(eng)
    fut = pd.date_range("2026-01-01", periods=H)
    allh = pd.concat([hol, pd.Series(((fut.month == 12) & (fut.day >= 20) | (fut.month == 1) & (fut.day <= 2)).astype(float), index=fut)]); rows = []
    for n in names:
        m = sel[n]; kpi, grain, lag, sc = SERIES[n]; f = MODELS[m](data[n].dropna(), fut, hol=allh, sc=sc, lag=lag)
        p = preds[(preds.series == n) & (preds.model == m)]; w = float(np.quantile((p.forecast - p.actual).abs(), .8))
        rows.append(pd.DataFrame({"series": n, "model": m, "date": fut, "forecast": f, "lo80": np.maximum(f - w, 0), "hi80": f + w}))
    out = pd.concat(rows, ignore_index=True); out.to_csv(f"{art}/forecast_next28.csv", index=False); return out


def main():
    eng = KPIEngine(read_only=False); art = os.path.join(ROOT, "data", "artifacts"); os.makedirs(art, exist_ok=True)
    cv, preds = evaluate(eng); cv.to_csv(f"{art}/forecast_cv_folds.csv", index=False); preds.to_csv(f"{art}/forecast_cv_predictions.csv.gz", index=False)
    summ = summarise(cv); ch = monthly_churn(eng)
    chs = ch.groupby("model").agg(mae=("ae", "mean"), mape=("ape", "mean")).reset_index(); chs.insert(0, "series", "churn")
    summ.round(4).to_csv(f"{art}/forecast_summary.csv", index=False); chs.round(4).to_csv(f"{art}/forecast_churn_monthly.csv", index=False); ch.to_csv(f"{art}/forecast_churn_predictions.csv", index=False)
    sel = {n: g[g.selected_on_folds_1_6].model.iloc[0] for n, g in summ.groupby("series")}
    cov = {n: conformal_coverage(preds, n, m) for n, m in sel.items()}
    json.dump(dict(selected=sel, interval80_coverage=cov), open(f"{art}/forecast_selected.json", "w"), indent=1)
    pd.set_option("display.width", 220)
    print(summ[summ.selected_on_folds_1_6 | summ.model.isin(["snaive", "naive"])].round(3).to_string(index=False)); print(chs.round(4).to_string(index=False)); print(sel, cov)
    plot(preds, sel, summ)


def plot(preds, sel, summ):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(2, 2, figsize=(13, 7))
    for a, name in zip(ax.ravel(), ["revenue", "dau", "conversion", "retention"]):
        for m, c, lw in ((sel[name], "#d62728", 1.2), ("snaive", "#1f77b4", .8)):
            p = preds[(preds.series == name) & (preds.model == m)].sort_values("date"); a.plot(p.date, p.forecast, color=c, lw=lw, label=f"{m}" + (" (selected)" if m == sel[name] else ""))
        p = preds[(preds.series == name) & (preds.model == "naive")].sort_values("date"); a.plot(p.date, p.actual, color="k", lw=.8, label="actual")
        a.axvspan(pd.Timestamp("2025-06-10"), pd.Timestamp("2025-07-20"), color="#999", alpha=.15); a.axvspan(pd.Timestamp("2025-08-01"), pd.Timestamp("2025-09-30"), color="#999", alpha=.15)
        a.set_title(f"{name}: 28-day-ahead walk-forward forecasts (grey = incidents)", fontsize=9); a.legend(fontsize=7)
    plt.tight_layout(); plt.savefig(os.path.join(ROOT, "docs", "img", "forecast_backtest.png"), dpi=105)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "next": print(next_forecast().groupby("series").forecast.agg(["sum", "mean"]).round(3))
    else:
        main(); next_forecast()
