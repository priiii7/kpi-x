"""Health-score tests. Run: python tests/test_health.py"""
import os, sys, json
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import numpy as np, pandas as pd
import health_score as H
ROOT = os.path.join(os.path.dirname(__file__), "..")
W = json.load(open(os.path.join(ROOT, "data", "artifacts", "health_weights.json")))


def test_components_are_causal():
    rng = np.random.default_rng(0); x = 100 + np.cumsum(rng.normal(0, 3, 24)); n = 18
    full, _ = H.components(x, 1); cut, _ = H.components(x[:n], 1)
    for c in H.COMP:
        a, b = full[c][:n], cut[c]; ok = ~np.isnan(b)
        assert np.allclose(a[ok], b[ok]), c


def test_direction_and_adverse_only():
    x = np.array([10.0] * 12 + [5.0, 5.0]); up, _ = H.components(x, 1); dn, _ = H.components(x, -1)
    assert up["level"][12] > 2 and dn["level"][12] == 0          # a drop is bad for higher-is-better, fine for lower-is-better
    assert all(np.nanmax(v) <= 3 for v in up.values())          # capped


def test_weights_valid_and_not_degenerate():
    w = np.array(list(W["weights"].values())); assert abs(w.sum() - 1) < 1e-9 and (w > 0).all()
    assert W["auc_final"] >= W["auc_equal"] - 0.01               # data-informed weights must not be worse than equal weights
    assert W["warning_B"] < W["critical_B"]


def test_calibration_precedes_evaluation():
    assert pd.Timestamp(H.CAL_MONTHS[1]) < pd.Timestamp(H.EVAL_FROM)


def test_planted_mobile_bug_is_critical():
    c = pd.read_csv(os.path.join(ROOT, "data", "artifacts", "health_planted_cases.csv"))
    r = c[(c.value_label == "mobile") & (c.month == "2025-06-01")].iloc[0]; assert r.status == "Critical"


if __name__ == "__main__":
    fails = 0
    for n, f in sorted((n, f) for n, f in globals().items() if n.startswith("test_")):
        try: f(); print("PASS", n)
        except Exception as ex: fails += 1; print("FAIL", n, "->", repr(ex)[:300])
    sys.exit(1 if fails else 0)
