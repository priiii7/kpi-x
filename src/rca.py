#!/usr/bin/env python3
"""
Phase 6 -- automated root-cause analysis (RCA) for KPI changes.

Three evidence tiers, never conflated:
  T1 CONTRIBUTION   exact arithmetic: how much of the KPI change each slice accounts for. Says nothing about cause.
       additive KPI (revenue, visits, signups, spend):  c_i = avg_per_period_i(cur) - avg_per_period_i(base)
       ratio KPI  R = sum n_i / sum d_i  (conversion, churn, CAC, ARPU, ROI ...), with weights w_i = d_i/D and rates r_i = n_i/d_i:
            w1 r1 - w0 r0 = (r1 - r0) * wbar   +   (w1 - w0) * rbar        (exact identity, midpoint weights)
            rate_i = (r1_i - r0_i) * wbar_i         "the slice itself got better/worse"
            mix_i  = (w1_i - w0_i) * (rbar_i - Rbar)   "traffic/customers shifted toward higher/lower-rate slices" (centred, so it sums to 0 over a dimension's mix of equal rates)
          sum_i (rate_i + mix_i) = R1 - R0 exactly. A slice missing from one period has its missing rate set to the other period's (pure mix).
  T2 CORROBORATED   the slice's own change is unusual vs placebo windows (same lengths, no planted events): empirical p-value.
  T3 QUASI-CAUSAL   difference-in-differences vs unaffected control slices, with a placebo-in-time distribution. Assumes parallel trends and no
                    spillover; it is evidence, not proof. Experiment-grade causal claims need an A/B test (Phase 7).
"""
import os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from kpi_engine import KPIEngine, ROOT

# Clean ranges (no planted event, no holiday) from which placebo windows are drawn
CLEAN = [("2024-02-15", "2024-12-19"), ("2025-01-03", "2025-03-25"), ("2025-10-01", "2025-11-08")]   # excludes the year-end slowdown


class RCA:
    def __init__(self, eng=None):
        self.eng = eng or KPIEngine(read_only=False); self._cache = {}

    # ---------------- data ----------------
    def frame(self, kpi, grain, dims):
        key = (kpi, grain, tuple(dims))
        if key not in self._cache:
            d = self.eng.df(kpi, grain, list(dims)); d["period_start"] = pd.to_datetime(d.period_start)
            for c in dims: d[c] = d[c].astype(str)
            self._cache[key] = d
        return self._cache[key]

    def is_ratio(self, df): return df.denominator.notna().any()

    @staticmethod
    def dows(grain, cur):
        """Weekdays present in a SHORT (<7 day) current window; the baseline is restricted to the same weekdays so a Wed-Fri incident is
        not compared against a baseline diluted by weekends."""
        if grain != "day": return None
        days = pd.date_range(cur[0], cur[1]); return set(days.dayofweek) if len(days) < 7 else None

    def agg(self, df, dims, win, ratio, kpi_meta, dows=None):
        s, e = pd.Timestamp(win[0]), pd.Timestamp(win[1]); m = (df.period_start >= s) & (df.period_start <= e)
        if dows is not None: m &= df.period_start.dt.dayofweek.isin(dows)
        periods = df.loc[m, "period_start"].nunique() or 1
        g = df[m].groupby(list(dims))[["numerator", "denominator"]].sum(min_count=1)
        if kpi_meta["additivity"] == "distinct": g["numerator"] = g["numerator"] / periods        # DAU/MAU: mean over the window
        elif not ratio: g["numerator"] = g["numerator"] / periods                                   # additive: average per period
        return g.fillna(0), periods

    # ---------------- T1: contribution ----------------
    def decompose(self, kpi, grain, base, cur, dims):
        """Return one row per slice (dims = 1 or 2 dimension names) with contribution split into rate and mix effects."""
        meta = self.eng.meta(kpi); df = self.frame(kpi, grain, dims); ratio = self.is_ratio(df)
        dw = self.dows(grain, cur); a0, p0 = self.agg(df, dims, base, ratio, meta, dw); a1, p1 = self.agg(df, dims, cur, ratio, meta)
        if a0.empty or a1.empty: raise ValueError("empty window (for windows < 7 days the baseline is weekday-matched: it must contain the same weekdays)")
        idx = a0.index.union(a1.index); a0, a1 = a0.reindex(idx, fill_value=0), a1.reindex(idx, fill_value=0)
        out = pd.DataFrame(index=idx)
        if not ratio:
            V0, V1 = a0.numerator.sum(), a1.numerator.sum()
            out["rate_effect"] = np.nan; out["mix_effect"] = np.nan; out["contribution"] = a1.numerator - a0.numerator
            out["base_value"], out["cur_value"] = a0.numerator, a1.numerator
            out["base_weight"], out["cur_weight"] = a0.numerator / V0 if V0 else 0, a1.numerator / V1 if V1 else 0
        else:
            D0, D1 = a0.denominator.sum(), a1.denominator.sum(); R0, R1 = a0.numerator.sum() / D0, a1.numerator.sum() / D1
            w0, w1 = a0.denominator / D0, a1.denominator / D1
            r0 = (a0.numerator / a0.denominator.replace(0, np.nan)); r1 = (a1.numerator / a1.denominator.replace(0, np.nan))
            r0, r1 = r0.fillna(r1), r1.fillna(r0)                           # missing in one period -> pure mix
            keep = ~(r0.isna() | r1.isna()); wbar, rbar = (w0 + w1) / 2, (r0 + r1) / 2; Rbar = (R0 + R1) / 2
            out["rate_effect"] = ((r1 - r0) * wbar).where(keep, 0.0); out["mix_effect"] = ((w1 - w0) * (rbar - Rbar)).where(keep, 0.0)
            out["contribution"] = out.rate_effect + out.mix_effect
            out["base_value"], out["cur_value"], out["base_weight"], out["cur_weight"] = r0, r1, w0, w1
            V0, V1 = R0, R1
        out.attrs.update(V0=V0, V1=V1, delta=V1 - V0, ratio=ratio, unit=meta["unit"], periods=(p0, p1))
        out["share_of_change"] = out.contribution / (V1 - V0) if V1 != V0 else np.nan
        out["contribution_rel_pct"] = out.contribution / abs(V0) * 100 if V0 else np.nan     # pp of the KPI's relative change
        out = out.reset_index()
        if len(dims) == 1 and out.columns[0] != dims[0]: out = out.rename(columns={out.columns[0]: dims[0]})
        return out

    def rank(self, d, how="full"):
        """Order slices by explanatory power in the direction of the total change."""
        sgn = np.sign(d.attrs["delta"]) or 1
        key = {"full": sgn * d.contribution, "rate_only": sgn * d.rate_effect.fillna(d.contribution),
               "size": d.cur_weight, "pct_change": ((d.cur_value / d.base_value.replace(0, np.nan) - 1).abs()).where(d.base_value != 0, np.where(d.cur_value > 0, np.inf, 0.0)).fillna(0)}[how]
        return d.assign(_k=key).sort_values("_k", ascending=False).drop(columns="_k").reset_index(drop=True)

    def concentration(self, d):
        """Share of total absolute movement carried by the single biggest slice (stable even when the net change is ~0)."""
        a = d.contribution.abs(); return float(a.max() / a.sum()) if a.sum() > 0 else np.nan

    # ---------------- T2: placebo windows ----------------
    def placebo_windows(self, grain, base_len, cur_len, n=60, seed=0):
        rng = np.random.default_rng(seed); step = pd.Timedelta(days=1) if grain == "day" else pd.offsets.MonthBegin(1); out = []
        for _ in range(n * 20):
            lo, hi = CLEAN[rng.integers(len(CLEAN))]; lo, hi = pd.Timestamp(lo), pd.Timestamp(hi)
            if grain == "month":
                lo, hi = lo + pd.offsets.MonthBegin(1), hi - pd.offsets.MonthBegin(1)
                tot = base_len + cur_len; months = pd.date_range(lo, hi, freq="MS")
                if len(months) < tot: continue
                i = rng.integers(0, len(months) - tot + 1); b0 = months[i]; b1 = months[i + base_len - 1]; c0 = months[i + base_len]; c1 = months[i + tot - 1]
            else:
                tot = base_len + cur_len; span = (hi - lo).days + 1
                if span < tot: continue
                b0 = lo + pd.Timedelta(days=int(rng.integers(0, span - tot + 1))); b1 = b0 + pd.Timedelta(days=base_len - 1); c0 = b1 + pd.Timedelta(days=1); c1 = c0 + pd.Timedelta(days=cur_len - 1)
            out.append(((b0, b1), (c0, c1)))
            if len(out) == n: break
        return out

    def null_concentration(self, kpi, grain, dims, base_len, cur_len, n=60):
        return np.array([self.concentration(self.decompose(kpi, grain, b, c, dims)) for b, c in self.placebo_windows(grain, base_len, cur_len, n)], float)

    def slice_change(self, kpi, grain, dims, key, base, cur):
        """log(v1/v0) of one slice (or of the whole KPI if key is None)."""
        meta = self.eng.meta(kpi); df = self.frame(kpi, grain, dims) if dims else self.frame(kpi, grain, [])
        if dims: m = np.ones(len(df), bool); [m := m & (df[d] == str(k)) for d, k in zip(dims, np.atleast_1d(key))]; df = df[m]
        ratio = self.is_ratio(df); v = []; dw = self.dows(grain, cur)
        for w, dd in ((base, dw), (cur, None)):
            a, _ = self.agg(df.assign(_all="x"), ["_all"], w, ratio, meta, dd)
            v.append(float(a.numerator.sum() / a.denominator.sum()) if ratio and a.denominator.sum() > 0 else float(a.numerator.sum()))
        return np.log(v[1] / v[0]) if v[0] > 0 and v[1] > 0 else np.nan

    def placebo_pvalue(self, kpi, grain, dims, key, base, cur, n=60):
        lens = (self._len(grain, base), self._len(grain, cur)); obs = self.slice_change(kpi, grain, dims, key, base, cur)
        null = np.array([self.slice_change(kpi, grain, dims, key, b, c) for b, c in self.placebo_windows(grain, *lens, n=n)], float); null = null[~np.isnan(null)]
        return obs, float((np.sum(np.abs(null) >= abs(obs)) + 1) / (len(null) + 1)), null

    @staticmethod
    def _len(grain, w):
        s, e = pd.Timestamp(w[0]), pd.Timestamp(w[1]); return (e - s).days + 1 if grain == "day" else (e.year - s.year) * 12 + e.month - s.month + 1

    # ---------------- T3: difference-in-differences ----------------
    def did(self, kpi, grain, dims, treated, base, cur, control=None, n=60):
        """DiD in log space: [ln v_T(cur)/v_T(base)] - [ln v_C(cur)/v_C(base)].  `treated` / `control` are predicates on the slice frame
        (control defaults to everything not treated). Placebo-in-time over clean windows gives the empirical p-value."""
        meta = self.eng.meta(kpi); df = self.frame(kpi, grain, dims); ratio = self.is_ratio(df); T = treated(df); C = ~T if control is None else control(df)

        def est(b, c):
            vals = []
            for mask in (T, C):
                x = []; dw = self.dows(grain, c)
                for w, dd in ((b, dw), (c, None)):
                    a, _ = self.agg(df[mask].assign(_all="x"), ["_all"], w, ratio, meta, dd)
                    x.append(float(a.numerator.sum() / a.denominator.sum()) if ratio and a.denominator.sum() > 0 else float(a.numerator.sum()))
                vals.append(np.log(x[1] / x[0]) if x[0] > 0 and x[1] > 0 else np.nan)
            return vals[0] - vals[1], vals[0], vals[1]
        e, lt, lc = est(base, cur); lens = (self._len(grain, base), self._len(grain, cur))
        null = np.array([est(b, c)[0] for b, c in self.placebo_windows(grain, *lens, n=n)], float); null = null[~np.isnan(null)]
        return dict(did_log=float(e), treated_log_change=float(lt), control_log_change=float(lc), ratio_effect=float(np.exp(e)),
                    p_placebo=float((np.sum(np.abs(null) >= abs(e)) + 1) / (len(null) + 1)), null_sd=float(null.std()), n_placebo_distinct=len(np.unique(null.round(8))))

    # ---------------- narrative ----------------
    def explain(self, kpi, grain, base, cur, dims_list=(("country",), ("device",), ("segment",), ("channel",), ("plan",)), top=3):
        """Human-readable RCA: one-way contributions per dimension, e.g. 'Revenue -8.7%: country=US -4.1pp ...'."""
        m = self.eng.meta(kpi); lines = []; tot = None
        for dims in dims_list:
            if not set(dims) <= set(m["dimensions"]): continue
            d = self.rank(self.decompose(kpi, grain, base, cur, list(dims))); tot = d.attrs
            parts = []
            for r in d.head(top).itertuples():
                lab = "|".join(str(getattr(r, c)) for c in dims); parts.append(f"{lab} {r.contribution_rel_pct:+.1f}pp" + (f" (rate {r.rate_effect / abs(tot['V0']) * 100:+.1f}, mix {r.mix_effect / abs(tot['V0']) * 100:+.1f})" if tot["ratio"] else ""))
            lines.append(f"  by {'x'.join(dims)}: " + "; ".join(parts))
        head = f"{m['display_name']} {tot['V0']:.4g} -> {tot['V1']:.4g} ({(tot['V1'] / tot['V0'] - 1) * 100:+.1f}%), contributions in pp of that relative change:"
        return head + "\n" + "\n".join(lines)
