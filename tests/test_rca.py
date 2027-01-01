"""RCA tests. Run: python tests/test_rca.py"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import numpy as np, pandas as pd
import rca as R

ROOT = os.path.join(os.path.dirname(__file__), "..")


class StubEng:
    def __init__(self, meta): self._m = meta
    def meta(self, k): return self._m


def toy(rows, ratio=True, additivity="ratio"):
    """rows: (period_start, slice, numerator, denominator)."""
    df = pd.DataFrame(rows, columns=["period_start", "s", "numerator", "denominator"]); df["period_start"] = pd.to_datetime(df.period_start)
    if not ratio: df["denominator"] = np.nan
    r = R.RCA(StubEng(dict(additivity=additivity, display_name="toy", unit="pct", dimensions=["s"]))); r._cache[("toy", "day", ("s",))] = df; return r


def dec(r, **kw): return r.decompose("toy", "day", ("2025-01-02", "2025-01-02"), ("2025-01-09", "2025-01-09"), ["s"])   # both Thursdays


def test_ratio_identity_exact():
    r = toy([("2025-01-02", "A", 10, 100), ("2025-01-02", "B", 50, 100), ("2025-01-09", "A", 20, 100), ("2025-01-09", "B", 40, 100)])
    d = dec(r); assert abs(d.contribution.sum() - d.attrs["delta"]) < 1e-12
    assert abs(d.set_index("s").rate_effect["A"] - 0.05) < 1e-12 and abs(d.set_index("s").rate_effect["B"] + 0.05) < 1e-12   # opposite rate moves cancel
    assert d.mix_effect.abs().max() < 1e-12


def test_pure_mix_has_zero_rate_effect():
    """Simpson-style: every slice keeps its rate, traffic shifts toward the low-rate slice -> KPI falls, all of it is mix."""
    r = toy([("2025-01-02", "A", 5, 50), ("2025-01-02", "B", 25, 50), ("2025-01-09", "A", 8, 80), ("2025-01-09", "B", 10, 20)])
    d = dec(r).set_index("s"); assert d.rate_effect.abs().max() < 1e-12
    assert abs(d.attrs if False else d.contribution.sum() - (-0.12)) < 1e-12 and d.loc["A", "mix_effect"] < 0 and d.loc["B", "mix_effect"] < 0


def test_slice_missing_in_one_period_is_pure_mix():
    r = toy([("2025-01-02", "A", 10, 100), ("2025-01-09", "A", 10, 100), ("2025-01-09", "NEW", 0, 100)])
    d = dec(r).set_index("s"); assert abs(d.contribution.sum() - d.attrs["delta"]) < 1e-12
    r2 = toy([("2025-01-02", "A", 10, 100), ("2025-01-09", "A", 10, 100), ("2025-01-09", "NEW", 30, 100)]); d2 = dec(r2).set_index("s")
    assert d2.loc["NEW", "rate_effect"] == 0 and abs(d2.contribution.sum() - d2.attrs["delta"]) < 1e-12


def test_additive_contributions_sum_to_change():
    r = toy([("2025-01-02", "US", 100, 0), ("2025-01-02", "DE", 50, 0), ("2025-01-09", "US", 90, 0), ("2025-01-09", "DE", 20, 0)], ratio=False, additivity="additive")
    d = dec(r).set_index("s"); assert d.contribution["DE"] == -30 and d.contribution["US"] == -10 and abs(d.contribution_rel_pct.sum() - (-40 / 150 * 100)) < 1e-9


def test_weekday_matching_for_short_windows():
    assert R.RCA.dows("day", ("2025-11-12", "2025-11-14")) == {2, 3, 4}          # Wed-Fri
    assert R.RCA.dows("day", ("2025-06-10", "2025-07-20")) is None               # long windows are not restricted
    assert R.RCA.dows("month", ("2025-01-01", "2025-03-01")) is None


def test_real_data_identity():
    r = R.RCA()
    for kpi, g, b, c, dims in [("revenue", "day", ("2025-10-22", "2025-11-11"), ("2025-11-12", "2025-11-14"), ["country"]),
                               ("conversion_rate", "day", ("2025-04-20", "2025-06-09"), ("2025-06-10", "2025-07-20"), ["country", "device"]),
                               ("mrr_churn", "month", ("2025-01-01", "2025-03-01"), ("2025-04-01", "2025-06-01"), ["country", "segment"]),
                               ("cac", "month", ("2025-04-01", "2025-05-01"), ("2025-08-01", "2025-09-01"), ["channel"])]:
        d = r.decompose(kpi, g, b, c, dims); assert abs(d.contribution.sum() - d.attrs["delta"]) < 1e-9 * max(1, abs(d.attrs["delta"])), kpi


def test_placebo_windows_are_clean():
    r = R.RCA(); planted = [("2025-04-01", "2025-06-30"), ("2025-06-10", "2025-07-20"), ("2025-08-01", "2025-09-30"), ("2025-11-12", "2025-11-14"), ("2024-12-20", "2025-01-02")]
    for grain, lens in (("day", (41, 41)), ("month", (3, 3))):
        ws = r.placebo_windows(grain, *lens, n=40)
        assert len(ws) >= 5
        for b, c in ws:
            for s, e in planted: assert not (pd.Timestamp(b[0]) <= pd.Timestamp(e) and pd.Timestamp(c[1]) >= pd.Timestamp(s)), (b, c, s, e)


def test_evaluation_claims():
    rk = pd.read_csv(os.path.join(ROOT, "data", "artifacts", "rca_ranks.csv")); ev = pd.read_csv(os.path.join(ROOT, "data", "artifacts", "rca_evidence.csv"))
    full = rk[rk.method == "full"].set_index("case").rank_worst_truth
    for c in ["A1 MRR churn (US x Enterprise)", "A2 conversion (mobile)", "A3 conversion (paid_social)", "A3 visits (paid_social)", "A3 CAC (paid_social)"]: assert full[c] == 1, c
    e = ev.set_index("case")
    assert abs(e.loc["A2 conversion (mobile)", "T3_did_ratio"] / 0.55 - 1) < .10 and e.loc["A2 conversion (mobile)", "T3_placebo_p"] < .05
    assert abs(e.loc["A3 visits (paid_social)", "T3_did_ratio"] / 2.2 - 1) < .10
    summ = rk.groupby("method").hit_top_k.mean(); assert summ["full"] > summ["correlation"] and summ["full"] > summ["size"]
    nl = pd.read_csv(os.path.join(ROOT, "data", "artifacts", "rca_concentration.csv")); assert (nl.heldout_false_claim_rate <= .15).all()


if __name__ == "__main__":
    fails = 0
    for n, f in sorted((n, f) for n, f in globals().items() if n.startswith("test_")):
        try: f(); print("PASS", n)
        except Exception as ex: fails += 1; print("FAIL", n, "->", repr(ex)[:300])
    sys.exit(1 if fails else 0)
