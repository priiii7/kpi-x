"""Forecast tests (leakage first). Run: python tests/test_forecast.py"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import numpy as np, pandas as pd
import forecast as F

ROOT = os.path.join(os.path.dirname(__file__), "..")
eng = F.KPIEngine(read_only=False); data, hol = F.load(eng)


def test_no_leakage_from_data_after_last_observation():
    """Scrambling every value after (origin - lag) must not change ANY model's forecast. For retention (lag 37) this also proves that
    cohorts whose 37-day window was still open at the origin are not used."""
    rng = np.random.default_rng(1)
    for name, k in (("revenue", 5), ("retention", 5), ("conversion", 9)):
        o = F.ORIGINS[k]; lag = F.SERIES[name][2]; cut = o - pd.Timedelta(days=lag)
        s2 = data[name].copy(); after = s2.index > cut; s2[after] = s2[after] * rng.uniform(3, 10, after.sum())
        _, _, f1 = F.run_fold(data[name], name, o, hol); _, _, f2 = F.run_fold(s2, name, o, hol)
        # actuals differ by construction; forecasts must not
        for m in F.DAILY_MODELS:
            ok = ~np.isnan(f1[m]); assert np.allclose(f1[m][ok], f2[m][ok], rtol=1e-9, atol=1e-12), (name, m, "forecast changed when future data changed")


def test_lightgbm_training_rows_never_use_the_future():
    name = "revenue"; o = F.ORIGINS[4]; train = data[name][:o].dropna(); X, y, meta, m28 = F.lgbm_training(train, hol, 0, 1)
    assert meta.target_date.max() <= train.index[-1]                       # every training target is already observed
    assert (meta["T"] < meta.target_date).all() and (meta.h >= 1).all()
    t0 = train.index[300]; tr2 = train.copy(); tr2[tr2.index > t0] *= 7.0   # alter everything after T0
    X2, _, meta2, _ = F.lgbm_training(tr2, hol, 0, 1)
    early = (meta["T"] <= t0).values; assert np.allclose(X[early], X2[early]), "features at origin T used data after T"


def test_walk_forward_folds_expanding_and_disjoint():
    assert len(F.ORIGINS) == 12 and F.ORIGINS[0] == pd.Timestamp("2025-01-01")
    for a, b in zip(F.ORIGINS[:-1], F.ORIGINS[1:]): assert (b - a).days == F.H     # test windows tile without overlap
    name = "revenue"; t, a, f = F.run_fold(data[name], name, F.ORIGINS[3], hol, models=["naive"])
    assert t.min() > F.ORIGINS[3] and len(t) == F.H


def test_retention_history_stops_at_origin_minus_lag():
    o = F.ORIGINS[3]; lag = F.SERIES["retention"][2]; assert lag == 37
    seen = {}
    orig = F.MODELS["naive"]
    F.MODELS["naive"] = lambda train, targets, **k: seen.setdefault("last", train.index[-1]) and np.zeros(len(targets))
    try: F.run_fold(data["retention"], "retention", o, hol, models=["naive"])
    finally: F.MODELS["naive"] = orig
    assert seen["last"] <= o - pd.Timedelta(days=lag)


def test_baselines_toy():
    idx = pd.date_range("2025-01-01", periods=35); s = pd.Series(np.tile([1, 2, 3, 4, 5, 6, 7.], 5), index=idx)        # Wed..Tue pattern
    tg = pd.date_range("2025-02-05", periods=7)
    assert np.allclose(F.m_snaive(s, tg), s.iloc[-7:].values)                       # same weekday last week
    assert np.allclose(F.m_naive(s, tg), s.iloc[-1]) and np.allclose(F.m_ma28(s, tg), 4.0)
    m = F.metrics(np.array([10., 20.]), np.array([12., 15.])); assert abs(m["mae"] - 3.5) < 1e-12 and abs(m["rmse"] - np.sqrt((4 + 25) / 2)) < 1e-12 and abs(m["mape"] - 22.5) < 1e-9


def test_model_selection_uses_only_early_folds():
    cv = pd.read_csv(os.path.join(ROOT, "data", "artifacts", "forecast_cv_folds.csv")); sm = pd.read_csv(os.path.join(ROOT, "data", "artifacts", "forecast_summary.csv"))
    for name, g in cv.groupby("series"):
        best = g[g.fold <= 5].groupby("model").mae.mean().idxmin(); assert sm[(sm.series == name) & sm.selected_on_folds_1_6].model.iloc[0] == best


if __name__ == "__main__":
    fails = 0
    for n, f in sorted((n, f) for n, f in globals().items() if n.startswith("test_")):
        try: f(); print("PASS", n)
        except Exception as ex: fails += 1; print("FAIL", n, "->", repr(ex)[:300])
    sys.exit(1 if fails else 0)
