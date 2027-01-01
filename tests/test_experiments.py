"""A/B testing tests. Run: python tests/test_experiments.py"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import numpy as np, pandas as pd
from scipy import stats
import experiments as X
from statsmodels.stats.proportion import confint_proportions_2indep, proportions_ztest

ROOT = os.path.join(os.path.dirname(__file__), "..")


def test_newcombe_matches_statsmodels_reference():
    for xc, nc, xt, nt in [(48, 80, 56, 70), (30, 1000, 45, 1100), (3, 50, 9, 60), (400, 1000, 460, 1000)]:
        lo, hi = X.newcombe(xc, nc, xt, nt); ref = confint_proportions_2indep(xt, nt, xc, nc, method="newcomb", compare="diff")
        assert abs(lo - ref[0]) < 1e-9 and abs(hi - ref[1]) < 1e-9, (xc, nc, xt, nt)


def test_ztest_matches_statsmodels_and_scipy():
    r = X.analyze_counts(300, 4000, 360, 4000); z, p = proportions_ztest([360, 300], [4000, 4000]); assert abs(r["p_value"] - p) < 1e-9 and abs(r["z"] - z) < 1e-9
    assert abs(r["cohens_h"] - (2 * np.arcsin(np.sqrt(.09)) - 2 * np.arcsin(np.sqrt(.075)))) < 1e-12


def test_power_mde_and_sample_size_are_consistent():
    p, n = .08, 4000; d = X.mde(p, n, n); assert abs(X.power_at(p, d, n, n) - 0.8) < 0.01              # MDE is the effect detectable at 80% power
    nr = X.n_required(p, .01); assert X.power_at(p, .01, nr, nr) >= .795 and X.power_at(p, .01, int(nr * .9), int(nr * .9)) < .8
    assert X.power_at(p, 0.0, n, n) < .0501                                                           # power at zero effect = alpha


def test_srm_detection():
    assert not X.analyze_counts(100, 1000, 110, 1010)["srm_flag"] and X.analyze_counts(100, 4741, 110, 4254)["srm_flag"]


def test_significance_alone_never_ships():
    r = X.analyze_counts(8000, 100000, 8300, 100000, delta=.01)                                         # +0.3pp, highly significant
    assert r["significant"] and X.decide(r, .01)[0] == "DO NOT SHIP (too small)"
    r2 = X.analyze_counts(300, 4000, 400, 4000, delta=.01); assert X.decide(r2, .01)[0] == "SHIP"       # +2.5pp, CI lower > 1pp
    r3 = X.analyze_counts(30, 400, 30, 400, delta=.01); assert X.decide(r3, .01)[0] == "INCONCLUSIVE: UNDERPOWERED"
    r4 = X.analyze_counts(500, 4000, 400, 4000, delta=.01); assert X.decide(r4, .01)[0] == "DO NOT SHIP"


def test_decision_matrix_on_warehouse_experiments():
    res = pd.read_csv(os.path.join(ROOT, "data", "artifacts", "experiment_results.csv")).set_index("experiment_id")
    assert res.loc[1, "decision"] == "SHIP" and res.loc[2, "decision"] == "CONFLICT" and res.loc[5, "decision"] == "DO NOT TRUST"
    assert res.loc[4, "decision"].startswith("INCONCLUSIVE") and res.loc[6, "decision"].startswith("STOP")
    assert not res.loc[[3, 6], "decision"].str.startswith("SHIP").any()          # true nulls are never shipped


def test_type_s_and_m_errors():
    low = X.type_sm(.02, .0236); assert low["power"] < .2 and low["exaggeration"] > 2 and low["type_s"] > 0       # underpowered: exaggerates
    hi = X.type_sm(.02, .004); assert hi["power"] > .99 and abs(hi["exaggeration"] - 1) < .05


def test_monte_carlo_validates_the_statistics():
    mc = pd.read_csv(os.path.join(ROOT, "data", "artifacts", "ab_monte_carlo.csv")); null = mc[mc.scenario == "null"]
    assert null.reject_rate.between(.035, .065).all(), "type I error off"
    assert mc.newcombe_coverage.between(.93, .97).all()
    eff = mc[mc.scenario != "null"]; assert (abs(eff.reject_rate - eff.analytic_power) < .04).all(), "empirical power disagrees with analytic"
    import json; pk = json.load(open(os.path.join(ROOT, "data", "artifacts", "ab_peeking.json")))
    assert pk["false_positive_rate_stop_at_first_significant_of_5"] > .10 and abs(pk["false_positive_rate_final_look_only"] - .05) < .015


def test_bootstrap_ci_covers_known_difference():
    rng = np.random.default_rng(3); a = rng.lognormal(3, 1.5, 3000); b = a.copy()[::-1] + 5; m, lo, hi = X.bootstrap_mean_diff(a, b, B=800)
    assert lo < m < hi and lo < 5 < hi and (hi - lo) > 5          # heavy tails: the interval must be WIDE and contain the true +5


if __name__ == "__main__":
    fails = 0
    for n, f in sorted((n, f) for n, f in globals().items() if n.startswith("test_")):
        try: f(); print("PASS", n)
        except Exception as ex: fails += 1; print("FAIL", n, "->", repr(ex)[:300])
    sys.exit(1 if fails else 0)
