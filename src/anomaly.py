#!/usr/bin/env python3
"""
Phase 5a -- anomaly detection on KPI series, evaluated against the planted ground truth.

Detectors (all CAUSAL: the score at day t uses data < t only; Isolation Forest is walk-forward):
  rolling  : z vs trailing 28-day mean/std          zscore : z vs expanding history
  iqr      : robust z = (x - median) / (IQR/1.349)  ewma   : standardized one-step EWMA forecast error (lambda 0.2)
  iforest  : IsolationForest refit every 30 days on the trailing 180 days; score -> robust z of its own training scores
Each runs on two inputs:  raw (log1p KPI)  and  dow (log1p KPI minus the same-weekday mean of the prior 8 weeks).
Thresholds are label-free: each detector's threshold = 99th percentile of its |z| on the 2024-H2 calibration window
(which contains no planted anomalies; known-holiday days excluded). Nothing is tuned on the labelled events.

  python src/anomaly.py        -> data/artifacts/*.csv, docs/anomaly_report.md, docs/img/anomaly_detection.png
"""
import os, sys, json, warnings
import numpy as np, pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.metrics import average_precision_score
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from kpi_engine import KPIEngine, ROOT
warnings.filterwarnings("ignore")

EVENTS = {"A2": ("2025-06-10", "2025-07-20"), "A3": ("2025-08-01", "2025-09-30"), "A4": ("2025-11-12", "2025-11-14")}
# name: (kpi, where, scale for log1p, planted events that truly affect this series)
SERIES = {
    "revenue_total": ("revenue", None, 1, ["A4"]), "revenue_DE": ("revenue", "country='DE'", 1, ["A4"]),
    "revenue_FR": ("revenue", "country='FR'", 1, ["A4"]), "revenue_US": ("revenue", "country='US'", 1, []),
    "conversion_total": ("conversion_rate", None, 100, ["A2", "A3"]), "conversion_mobile": ("conversion_rate", "device='mobile'", 100, ["A2", "A3"]),
    "conversion_desktop": ("conversion_rate", "device='desktop'", 100, ["A3"]),
    "visits_total": ("visits", None, 1, ["A3"]), "visits_paid_social": ("visits", "channel='paid_social'", 1, ["A3"]),
    "dau_total": ("dau", None, 1, [])}                     # dau_total carries the expected year-end dip (decoy)
START_EVAL, CAL_END = 180, 365                              # eval from 2024-06-29; calibration window = idx 180..364
METHODS = ["rolling", "zscore", "iqr", "ewma", "iforest"]
CAP = 8.0
VARIANTS = ("raw", "dow", "dow+cal")


# ---------------- inputs ----------------
def dow_adjust(x):
    """x minus the mean of the same weekday over the previous 8 weeks (>=4 needed). Causal."""
    s = pd.Series(x); st = np.column_stack([s.shift(7 * k).values for k in range(1, 9)])
    cnt = np.sum(~np.isnan(st), axis=1); base = np.where(cnt >= 4, np.nanmean(st, axis=1), np.nan)
    return x - base, base


# ---------------- detectors (return signed z; NaN where not yet defined) ----------------
def d_rolling(v):
    s = pd.Series(v).shift(1); m, sd = s.rolling(28, min_periods=21).mean(), s.rolling(28, min_periods=21).std()
    return ((pd.Series(v) - m) / sd.replace(0, np.nan)).values


def d_zscore(v):
    s = pd.Series(v).shift(1); m, sd = s.expanding(min_periods=60).mean(), s.expanding(min_periods=60).std()
    return ((pd.Series(v) - m) / sd.replace(0, np.nan)).values


def d_iqr(v):
    s = pd.Series(v).shift(1).rolling(56, min_periods=42)
    q1, q3, med = s.quantile(.25), s.quantile(.75), s.median()
    return ((pd.Series(v) - med) / ((q3 - q1) / 1.349).replace(0, np.nan)).values


def d_ewma(v, lam=.2):
    s = pd.Series(v); f = s.shift(1).ewm(alpha=lam, adjust=False, min_periods=30).mean()
    e = s - f; var = (e.shift(1) ** 2).ewm(alpha=lam, adjust=False, min_periods=30).mean()
    return (e / np.sqrt(var).replace(0, np.nan)).values


def d_iforest(v, train=180, step=30):
    s = pd.Series(v); F = np.column_stack([v, s.diff().values, s.rolling(7).mean().values, s.rolling(7).std().values])
    z = np.full(len(v), np.nan)
    for a in range(START_EVAL, len(v), step):
        tr = F[max(0, a - train):a]; tr = tr[~np.isnan(tr).any(axis=1)]
        te = F[a:a + step]; ok = ~np.isnan(te).any(axis=1)
        if len(tr) < 60 or not ok.any(): continue
        m = IsolationForest(n_estimators=200, random_state=0).fit(tr)
        ts, ss = -m.score_samples(tr), -m.score_samples(te[ok])
        mad = 1.4826 * np.median(np.abs(ts - np.median(ts))) or 1e-9
        zz = np.full(len(te), np.nan); zz[ok] = (ss - np.median(ts)) / mad; z[a:a + step] = zz[:len(z[a:a + step])]
    return z


DET = dict(rolling=d_rolling, zscore=d_zscore, iqr=d_iqr, ewma=d_ewma, iforest=d_iforest)


# ---------------- data ----------------
def load(eng):
    dates = eng.con.execute("SELECT date_id, is_holiday_period FROM dates ORDER BY 1").df()
    idx = pd.to_datetime(dates.date_id); hol = dates.is_holiday_period.values
    raw = {}
    for name, (kpi, where, scale, ev) in SERIES.items():
        y = eng.df(kpi, "day", where=where).set_index("period_start").value
        y.index = pd.to_datetime(y.index); raw[name] = y.reindex(idx).fillna(0 if kpi != "conversion_rate" else np.nan).ffill().values
    labels = {}
    for name, (_, _, _, evs) in SERIES.items():
        lab = np.zeros(len(idx), bool)
        for e in evs: lab |= (idx >= EVENTS[e][0]) & (idx <= EVENTS[e][1])
        labels[name] = lab
    return idx, hol, raw, labels


def score_all(raw, hol):
    """z[series][variant][method] -> array; masked before START_EVAL."""
    out = {}
    for name, y in raw.items():
        x = np.log1p(SERIES[name][2] * y); r, _ = dow_adjust(x); out[name] = {}
        for var, v in (("raw", x), ("dow", r)):
            out[name][var] = {}
            for m, f in DET.items():
                z = f(v).copy(); z[:START_EVAL] = np.nan; out[name][var][m] = z
        out[name]["dow+cal"] = {m: np.where(hol, 0.0, z) for m, z in out[name]["dow"].items()}   # known holidays suppressed
    return out


# ---------------- evaluation ----------------
def clusters(flag, gap=2):
    idx = np.flatnonzero(flag); out = []
    for i in idx:
        if out and i - out[-1][1] <= gap + 1: out[-1][1] = i
        else: out.append([i, i])
    return out


def event_metrics(flag, lab, idx):
    """Event-level: a true window is detected only if a flag falls INSIDE [start, end]; a flagged cluster is a true positive if it overlaps a window +-2d."""
    wins = clusters(lab, gap=0); cl = clusters(flag)
    det = [bool(flag[a:b + 1].any()) for a, b in wins]
    delay = [int(np.flatnonzero(flag[a:b + 1])[0]) for (a, b), d in zip(wins, det) if d]
    tp_cl = sum(any(not (c1 < a - 2 or c0 > b + 2) for a, b in wins) for c0, c1 in cl)
    return dict(w=len(wins), wd=sum(det), cl=len(cl), cltp=tp_cl, delay=delay)


def evaluate(Z, labels, hol, thr, variant_fn):
    """Pool all series. thr[(variant, method)] = threshold. variant_fn -> (variant, suppress_calendar)."""
    rows = []
    for var in VARIANTS:
        for meth in METHODS + ["unified"]:
            tp = fp = fn = 0; ew = ewd = ecl = ecltp = 0; delays = []; hol_fp = 0; ys = []; ss = []
            for name in SERIES:
                z = np.abs(Z[name][var][meth]) if meth != "unified" else unified(Z[name][var])
                ok = ~np.isnan(z); lab = labels[name]; t = thr[(var, meth)]
                flag = (np.nan_to_num(z) >= t) & ok
                tp += (flag & lab).sum(); fp += (flag & ~lab).sum(); fn += (~flag & lab & ok).sum()
                hol_fp += (flag & hol & ~lab).sum()
                em = event_metrics(flag, lab, None); ew += em["w"]; ewd += em["wd"]; ecl += em["cl"]; ecltp += em["cltp"]; delays += em["delay"]
                ys += list(lab[ok]); ss += list(z[ok])
            P, R = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
            rows.append(dict(variant=var, method=meth, point_precision=P, point_recall=R, point_f1=2 * P * R / max(P + R, 1e-9),
                             event_recall=ewd / ew, event_precision=ecltp / max(ecl, 1),
                             avg_precision=average_precision_score(ys, ss), holiday_false_alarm_days=int(hol_fp),
                             median_delay_days=float(np.median(delays)) if delays else np.nan, false_clusters=ecl - ecltp))
    return pd.DataFrame(rows)


def unified(zd):
    """Equal-weight mean of capped |z| across the 5 detectors (no tuned weights: a deliberate, transparent baseline)."""
    M = np.vstack([np.minimum(np.abs(zd[m]), CAP) for m in METHODS])
    return np.where(np.isnan(M).any(axis=0), np.nan, M.mean(axis=0))


def policy_flags(u, Tw, Tc):
    """Alert policy (fixed a priori): Critical score alerts immediately; Warning needs 2 consecutive days.
    Under independent noise a 1% daily false-alarm rate becomes ~0.01% for two consecutive days."""
    u = np.nan_to_num(u); prev = np.r_[0, u[:-1]]
    return (u >= Tc) | ((u >= Tw) & (prev >= Tw))


def policy_row(Z, labels, hol, Tw, Tc):
    tp = fp = fn = 0; ew = ewd = ecl = ecltp = 0; delays = []; ys = []; ss = []
    for name in SERIES:
        u = unified(Z[name]["dow+cal"]); ok = ~np.isnan(u); lab = labels[name]; flag = policy_flags(u, Tw, Tc) & ok
        tp += (flag & lab).sum(); fp += (flag & ~lab).sum(); fn += (~flag & lab & ok).sum()
        em = event_metrics(flag, lab, None); ew += em["w"]; ewd += em["wd"]; ecl += em["cl"]; ecltp += em["cltp"]; delays += em["delay"]
        ys += list(lab[ok]); ss += list(u[ok])
    P, R = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
    return dict(variant="dow+cal", method="unified+policy", point_precision=P, point_recall=R, point_f1=2 * P * R / max(P + R, 1e-9),
                event_recall=ewd / ew, event_precision=ecltp / max(ecl, 1), avg_precision=average_precision_score(ys, ss), holiday_false_alarm_days=0,
                median_delay_days=float(np.median(delays)) if delays else np.nan, false_clusters=ecl - ecltp)


def calibrate(Z, hol, q=.99):
    thr = {}
    cal = np.zeros(len(hol), bool); cal[START_EVAL:CAL_END] = True; cal &= ~hol
    for var in VARIANTS:
        for meth in METHODS + ["unified"]:
            vals = np.concatenate([(np.abs(Z[n][var][meth]) if meth != "unified" else unified(Z[n][var]))[cal] for n in SERIES])
            thr[(var, meth)] = float(np.nanquantile(vals, q))
    return thr


# ---------------- contributors (preview of Phase 6) ----------------
def contributors(eng, kpi, start, end, top=3):
    """Which one-way slices explain the gap vs the same-weekday baseline (prior 8 weeks)? Additive KPIs: share of expected total.
    Rate KPIs: rate effect only, w_i*(r_i - r_i_expected), in percentage points; mix effects are Phase 6."""
    v = eng.con.execute("SELECT dim_name, dim_value, period_start, numerator, denominator FROM kpi.kpi_values WHERE kpi_name=? AND grain='day' AND dim_name<>'total'", [kpi]).df()
    v.period_start = pd.to_datetime(v.period_start); win = pd.date_range(start, end); res = []
    for dim, g in v.groupby("dim_name"):
        num = g.pivot(index="period_start", columns="dim_value", values="numerator").reindex(pd.date_range("2024-01-01", "2025-12-31")).fillna(0)
        den = g.pivot(index="period_start", columns="dim_value", values="denominator").reindex(num.index).fillna(0) if g.denominator.notna().any() else None
        def base(p): return sum(p.shift(7 * k) for k in range(1, 9)) / 8
        bn = base(num)
        if den is None:
            gap = (num.loc[win] - bn.loc[win]).sum(); tot = bn.loc[win].sum().sum()
            for c, val in gap.items(): res.append((dim, c, val / tot * 100, "% of expected"))
        else:
            bd = base(den); w = den.loc[win].sum(); wt = w / w.sum()
            r = num.loc[win].sum() / w.replace(0, np.nan); re = bn.loc[win].sum() / bd.loc[win].sum().replace(0, np.nan)
            eff = (wt * (r - re)).fillna(0) * 100
            for c, val in eff.items(): res.append((dim, c, val, "pp (rate effect)"))
    df = pd.DataFrame(res, columns=["dim", "value", "contribution", "unit"]).dropna()
    df = df.reindex(df.contribution.abs().sort_values(ascending=False).index).groupby("dim").head(1)   # best slice per dimension
    return df.head(top)


def main():
    eng = KPIEngine(read_only=False); idx, hol, raw, labels = load(eng)
    Z = score_all(raw, hol); thr = calibrate(Z, hol)
    ev = evaluate(Z, labels, hol, thr, None)
    art = os.path.join(ROOT, "data", "artifacts"); os.makedirs(art, exist_ok=True); os.makedirs(os.path.join(ROOT, "docs", "img"), exist_ok=True)
    Tw0 = thr[("dow+cal", "unified")]
    Tc0 = float(np.nanquantile(np.concatenate([unified(Z[n]["dow"])[START_EVAL:CAL_END][~hol[START_EVAL:CAL_END]] for n in SERIES]), .995))
    ev = pd.concat([ev, pd.DataFrame([policy_row(Z, labels, hol, Tw0, Tc0)])], ignore_index=True)
    ev.round(3).to_csv(os.path.join(art, "anomaly_eval.csv"), index=False)
    json.dump({f"{a}|{b}": v for (a, b), v in thr.items()}, open(os.path.join(art, "anomaly_thresholds.json"), "w"), indent=1)
    pd.set_option("display.width", 200); print(ev.round(3).to_string(index=False))

    # ---- operating configuration: dow input, unified score, calendar-aware (known holidays suppressed) ----
    var, T = "dow+cal", thr[("dow+cal", "unified")]; Tc = float(np.nanquantile(np.concatenate([unified(Z[n]["dow"])[START_EVAL:CAL_END][~hol[START_EVAL:CAL_END]] for n in SERIES]), .995))
    rows, per = [], []
    for name in SERIES:
        u = unified(Z[name][var]); flag = policy_flags(u, T, Tc)
        for e in SERIES[name][3]:
            a, b = [np.flatnonzero(idx == pd.Timestamp(x))[0] for x in EVENTS[e]]
            fl = np.flatnonzero(flag[a:b + 1]); per.append(dict(series=name, event=e, detected=bool(len(fl)), delay_days=int(fl[0]) if len(fl) else None,
                                                                 peak_unified=round(float(np.nanmax(u[a:b + 1])), 2)))
        for c0, c1 in clusters(flag):
            base_ = pd.Series(raw[name]); wk = np.nanmean(np.column_stack([base_.shift(7 * k).values for k in range(1, 9)]), axis=1)
            sc_ = 100 if SERIES[name][0] == "conversion_rate" else 1      # conversion shown in %
            exp_, act = sc_ * np.nanmean(wk[c0:c1 + 1]), sc_ * raw[name][c0:c1 + 1].mean(); peak = float(np.nanmax(u[c0:c1 + 1]))
            rows.append(dict(series=name, start=str(idx[c0].date()), end=str(idx[c1].date()), expected=exp_, actual=act, deviation_pct=100 * (act / exp_ - 1),
                             severity="Critical" if peak >= Tc else "Warning", peak_score=round(peak, 2),
                             true_event=any(c0 <= bb + 2 and c1 >= aa - 2 for aa, bb in clusters(labels[name], 0)),
                             note="recovery echo (baseline still contains the incident)" if any(0 < c0 - bb <= 14 for aa, bb in clusters(labels[name], 0)) else ""))
    ev_df = pd.DataFrame(rows)
    contrib = []
    for _, r in ev_df.iterrows():
        if r.series.endswith("_total") and r.true_event:
            k = SERIES[r.series][0]
            try: c = contributors(eng, k, r.start, r.end); contrib.append("; ".join(f"{d}={v} ({x:+.1f} {u})" for d, v, x, u in c[["dim", "value", "contribution", "unit"]].values))
            except Exception as ex: contrib.append(f"n/a ({ex})")
        else: contrib.append("")
    ev_df["possible_contributors"] = contrib
    ev_df.round(2).to_csv(os.path.join(art, "anomaly_events.csv"), index=False); pd.DataFrame(per).to_csv(os.path.join(art, "anomaly_detection_by_event.csv"), index=False)
    json.dump(dict(warning=float(T), critical=float(Tc), rule="Critical alerts immediately; Warning needs 2 consecutive days", series=list(SERIES)), open(os.path.join(art, "anomaly_operating.json"), "w"), indent=1)
    print("\nthresholds (unified, dow): warn %.2f  critical %.2f" % (T, Tc)); print(pd.DataFrame(per).to_string(index=False))
    print("\n", ev_df.round(1).to_string(index=False, max_colwidth=70))
    plot(idx, raw, Z, hol, labels, T, Tc)
    return ev, ev_df, pd.DataFrame(per), T, Tc


def plot(idx, raw, Z, hol, labels, T, Tc):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    names = ["revenue_DE", "conversion_mobile", "visits_paid_social", "dau_total"]
    fig, ax = plt.subplots(4, 1, figsize=(11, 10), sharex=True)
    for a, n in zip(ax, names):
        u = unified(Z[n]["dow+cal"]); fl = policy_flags(u, T, Tc)
        a.plot(idx, raw[n], lw=.8, color="#444"); a.scatter(idx[fl], raw[n][fl], s=14, color="#d62728", zorder=3, label="flagged")
        for e, (s, t) in EVENTS.items():
            if e in SERIES[n][3]: a.axvspan(pd.Timestamp(s), pd.Timestamp(t), color="#d62728", alpha=.15)
        for s, t in (("2024-12-20", "2025-01-02"), ("2025-12-20", "2025-12-31")): a.axvspan(pd.Timestamp(s), pd.Timestamp(t), color="#1f77b4", alpha=.12)
        a.set_title(n + "   (red band = planted anomaly, blue band = expected year-end slowdown)", fontsize=9, loc="left"); a.legend(loc="upper left", fontsize=8)
    plt.tight_layout(); plt.savefig(os.path.join(ROOT, "docs", "img", "anomaly_detection.png"), dpi=110)


if __name__ == "__main__":
    main()
