"""Anomaly module tests. Run: python tests/test_anomaly.py"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import numpy as np, pandas as pd
import anomaly as A
from kpi_engine import KPIEngine

eng = KPIEngine(read_only=False)
idx, hol, raw, labels = A.load(eng)


def test_detectors_are_causal():
    """Scores for day t must be identical whether or not future data exist (no leakage), incl. walk-forward IsolationForest."""
    x = np.log1p(raw["revenue_DE"]); n = 500
    for name, f in A.DET.items():
        full, cut = f(x), f(x[:n])
        both = ~np.isnan(full[:n]) & ~np.isnan(cut)
        assert both.sum() > 100, name
        assert np.allclose(full[:n][both], cut[both], atol=1e-9), f"{name} uses future data"
        assert (np.isnan(full[:n]) == np.isnan(cut)).all() or name == "iforest", name


def test_dow_baseline_is_causal():
    x = np.log1p(raw["dau_total"]); r_full, _ = A.dow_adjust(x); r_cut, _ = A.dow_adjust(x[:400])
    ok = ~np.isnan(r_cut); assert np.allclose(r_full[:400][ok], r_cut[ok])


def test_calibration_window_has_no_planted_events():
    assert idx[A.START_EVAL] >= pd.Timestamp("2024-06-01") and idx[A.CAL_END - 1] < pd.Timestamp("2025-01-01")
    for n, lab in labels.items(): assert not lab[A.START_EVAL:A.CAL_END].any(), n


def test_planted_events_detected_and_holiday_not_flagged():
    sub = ["revenue_DE", "revenue_FR", "conversion_mobile", "visits_paid_social", "dau_total"]
    Z = {}
    for n in sub:
        x = np.log1p(A.SERIES[n][2] * raw[n]); r, _ = A.dow_adjust(x); Z[n] = {"dow": {}}
        for m, f in A.DET.items():
            z = f(r).copy(); z[:A.START_EVAL] = np.nan; Z[n]["dow"][m] = z
        Z[n]["dow+cal"] = {m: np.where(hol, 0.0, z) for m, z in Z[n]["dow"].items()}
    cal = np.zeros(len(hol), bool); cal[A.START_EVAL:A.CAL_END] = True; cal &= ~hol
    Tw = float(np.nanquantile(np.concatenate([A.unified(Z[n]["dow"])[cal] for n in sub]), .99))
    Tc = float(np.nanquantile(np.concatenate([A.unified(Z[n]["dow"])[cal] for n in sub]), .995))
    for n in ["revenue_DE", "revenue_FR", "conversion_mobile", "visits_paid_social"]:
        flag = A.policy_flags(A.unified(Z[n]["dow+cal"]), Tw, Tc)
        for e in A.SERIES[n][3][:1]:
            a, b = [int(np.flatnonzero(idx == pd.Timestamp(x))[0]) for x in A.EVENTS[e]]
            assert flag[a:b + 1].any(), (n, e)
    flag = A.policy_flags(A.unified(Z["dau_total"]["dow+cal"]), Tw, Tc)
    assert not flag[hol].any(), "known year-end slowdown must not alert"


if __name__ == "__main__":
    fails = 0
    for n, f in sorted((n, f) for n, f in globals().items() if n.startswith("test_")):
        try: f(); print("PASS", n)
        except Exception as ex: fails += 1; print("FAIL", n, "->", repr(ex)[:300])
    sys.exit(1 if fails else 0)
