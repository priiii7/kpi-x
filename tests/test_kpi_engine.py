"""KPI engine tests. Run: python tests/test_kpi_engine.py   (or pytest tests/)"""
import os, sys, math
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import pandas as pd
from kpi_engine import KPIEngine

E = KPIEngine()
con = E.con
close = lambda a, b, tol=1e-6: abs(a - b) <= tol * max(1, abs(b))


def test_metadata_complete():
    heads = E.names("headline")
    assert len(heads) >= 16, heads
    want = {"revenue", "dau", "mau", "arpu", "conversion_rate", "retention", "churn", "cac", "ltv", "aov", "gross_margin",
            "session_duration", "activation_rate", "feature_adoption", "customer_acquisition", "marketing_roi"}
    assert want <= set(heads), want - set(heads)
    for k in E.names():
        m = E.meta(k)
        assert m["business_meaning"] and m["formula_text"] and m["interpretation"] and m["grains"] and m["dimensions"], k
        assert m["warn_z"] < m["crit_z"], k


def test_revenue_matches_raw_sql():
    kpi = E.df("revenue", "month").set_index("period_start").value
    raw = con.execute("""SELECT CAST(date_trunc('month', txn_date) AS DATE) m, sum(amount_usd) FROM transactions
                         WHERE status='succeeded' GROUP BY 1""").df().set_index("m").iloc[:, 0]
    assert all(close(kpi[i], raw[i]) for i in raw.index)


def test_slices_add_up_to_total():
    """For every KPI with numerator/denominator, one-way slices must sum to the total (needed for valid RCA)."""
    v = con.execute("SELECT * FROM kpi.kpi_values WHERE numerator IS NOT NULL").df()
    checked = 0
    for (k, g), grp in v.groupby(["kpi_name", "grain"]):
        tot = grp[grp.dim_name == "total"].set_index("period_start")
        for dim, s in grp[grp.dim_name != "total"].groupby("dim_name"):
            if dim == "feature": continue                       # per-feature rows are different numerators over the same MAU
            sm = s.groupby("period_start")[["numerator", "denominator"]].sum(min_count=1)
            j = sm.join(tot, rsuffix="_t", how="inner")
            assert len(j), (k, dim)
            assert ((j.numerator - j.numerator_t).abs() <= 1e-6 * j.numerator_t.abs().clip(lower=1)).all(), (k, g, dim, "numerator")
            if j.denominator_t.notna().any():
                assert ((j.denominator - j.denominator_t).abs() <= 1e-6 * j.denominator_t.abs().clip(lower=1)).all(), (k, g, dim, "denominator")
            checked += 1
    assert checked > 100, checked


def test_derived_equals_components():
    a = E.df("arpu", "month").set_index("period_start").value
    r = E.df("revenue", "month").set_index("period_start").value
    m = E.df("mau", "month").set_index("period_start").value
    assert all(close(a[i], r[i] / m[i]) for i in a.index)
    # LTV = avg_mrr * gross_margin / churn at total level
    l = E.df("ltv", "month").set_index("period_start").value.dropna()
    p = [E.df(x, "month").set_index("period_start").value for x in ("avg_mrr", "gross_margin", "churn")]
    assert all(close(l[i], p[0][i] * p[1][i] / p[2][i]) for i in l.index)


def test_cohort_kpis_drop_incomplete_periods():
    assert E.df("retention", "day").period_start.max() <= pd.Timestamp(E.data_end) - pd.Timedelta(days=37)
    assert E.df("activation_rate", "day").period_start.max() <= pd.Timestamp(E.data_end) - pd.Timedelta(days=7)
    assert E.df("marketing_roi", "month").period_start.max() <= pd.Timestamp("2025-09-01")


def test_planted_A1_us_enterprise_churn():
    """Pool cancellations/denominators (single months have only 2-9 events) and compare against the rest of Enterprise."""
    def pooled(where, lo, hi):
        d = E.df("churn", "month", where=where).set_index("period_start")[lo:hi]
        return d.numerator.sum() / d.denominator.sum()
    us, rest = "country='US' AND segment='Enterprise'", "NOT (country='US') AND segment='Enterprise'"
    us_ratio = pooled(us, "2025-04-01", "2025-05-01") / pooled(us, "2025-01-01", "2025-03-01")
    rest_ratio = pooled(rest, "2025-04-01", "2025-05-01") / pooled(rest, "2025-01-01", "2025-03-01")
    assert us_ratio > 2.5 and us_ratio > 1.5 * rest_ratio, (us_ratio, rest_ratio)


def test_planted_A2_mobile_conversion():
    c = E.df("conversion_rate", "month", ["device"]).pivot(index="period_start", columns="device", values="value")
    assert c.loc["2025-06-01", "mobile"] < 0.8 * c.loc["2025-05-01", "mobile"]
    assert abs(c.loc["2025-06-01", "desktop"] / c.loc["2025-05-01", "desktop"] - 1) < 0.08


def test_planted_A3_paid_social_cac():
    c = E.df("cac", "month", ["channel"]).pivot(index="period_start", columns="channel", values="value")["paid_social"]
    assert c["2025-09-01"] > 1.5 * c["2025-06-01":"2025-07-01"].mean()


def test_planted_A4_payment_outage():
    d = E.df("revenue", "day", ["country"]).pivot(index="period_start", columns="country", values="value").fillna(0)
    defr = d[["DE", "FR"]].sum(axis=1)
    ratio = defr["2025-11-12":"2025-11-14"].mean() / defr["2025-10-29":"2025-11-11"].mean()
    us = d["US"]["2025-11-12":"2025-11-14"].mean() / d["US"]["2025-10-29":"2025-11-11"].mean()
    assert ratio < 0.4 and us > 0.7, (ratio, us)


def test_validation_errors():
    for bad in [lambda: E.query("cac", "month", ["country"]), lambda: E.query("dau", "month"), lambda: E.query("nope", "day")]:
        try: bad(); raise AssertionError("expected an error")
        except (ValueError, KeyError): pass


def test_add_new_kpi_without_code_changes():
    """Refund rate: one metadata row -> a working, sliceable KPI."""
    E.register_kpi(dict(kpi_name="refund_rate", display_name="Refund Rate", category="headline", unit="pct", additivity="ratio",
        business_meaning="Share of charges that were refunded.", formula_text="refunded charges / all charges",
        base_relation="kpi.v_revenue", date_column="d", numerator_sql="count(*) FILTER (WHERE status = 'refunded')",
        denominator_sql="count(*)", grains=["day", "month"], dimensions=["country", "segment", "plan"],
        direction="lower_is_better", warn_z=2.0, crit_z=3.0, min_denominator=100, interpretation="Spikes suggest product or billing problems."))
    try:
        v = E.df("refund_rate", "month").value
        assert 0.005 < v.mean() < 0.025, v.mean()                       # generator refunds 1.2% of charges
        assert len(E.df("refund_rate", "month", ["country", "segment"])) > 100
    finally:
        con.execute("DELETE FROM kpi.kpi_dimension_map WHERE kpi_name='refund_rate'; DELETE FROM kpi.kpi_metadata WHERE kpi_name='refund_rate'")


if __name__ == "__main__":
    fails = 0
    for n, f in sorted((n, f) for n, f in globals().items() if n.startswith("test_")):
        try: f(); print("PASS", n)
        except Exception as ex: fails += 1; print("FAIL", n, "->", repr(ex)[:300])
    sys.exit(1 if fails else 0)
