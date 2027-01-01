#!/usr/bin/env python3
"""
Phase 7b -- experimentation analytics.

`analyze_counts()` is a pure function (control/treatment counts in, full statistical readout out) so the API and the assistant can call it
for any user-supplied numbers. `run_all()` applies it to the six warehouse experiments.

Statistics
  difference in proportions with a Newcombe hybrid-score CI (valid for small/large n and extreme p; Wald is shown for comparison),
  pooled two-proportion z-test, Cohen's h, relative lift, minimum detectable effect (MDE) and required sample size, power at a target effect,
  sample-ratio-mismatch (SRM) chi-square, Type S / Type M error of the observed estimate (Gelman & Carlin), bootstrap CI for heavy-tailed revenue.
Decisions are CI-based, never p-value-only:  ship needs  CI_lower >= delta  (the smallest effect worth shipping).
delta is a BUSINESS parameter (assumed here: 1.0pp activation, 0.5pp paid conversion; replace with break-even from unit economics).

  python src/experiments.py
"""
import os, sys, json
import numpy as np, pandas as pd
from scipy import stats
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
DELTA = {"activation_7d": 0.010, "paid_conversion_30d": 0.005}      # smallest absolute lift worth shipping (assumption, see docstring)
TRUTH = {1: .04, 2: .025, 3: 0.0, 4: .02, 5: .03, 6: 0.0}           # planted true absolute effects on the primary metric (ground truth)


def wilson(x, n, z):
    p = x / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d; h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d; return c - h, c + h


def newcombe(xc, nc, xt, nt, alpha=.05):
    z = stats.norm.ppf(1 - alpha / 2); pc, pt = xc / nc, xt / nt; lc, uc = wilson(xc, nc, z); lt, ut = wilson(xt, nt, z)
    return (pt - pc) - np.sqrt((pt - lt) ** 2 + (uc - pc) ** 2), (pt - pc) + np.sqrt((ut - pt) ** 2 + (pc - lc) ** 2)


def mde(p, n_c, n_t, alpha=.05, power=.8):
    """Smallest absolute lift detectable with the given power (solves for p_t = p + d with unpooled variance at p_t)."""
    za, zb = stats.norm.ppf(1 - alpha / 2), stats.norm.ppf(power); d = (za + zb) * np.sqrt(p * (1 - p) * (1 / n_c + 1 / n_t))
    for _ in range(20): d = (za + zb) * np.sqrt(p * (1 - p) / n_c + (p + d) * (1 - p - d) / n_t)
    return d


def power_at(p, d, n_c, n_t, alpha=.05):
    za = stats.norm.ppf(1 - alpha / 2); se0 = np.sqrt(p * (1 - p) * (1 / n_c + 1 / n_t) if d == 0 else (p * (1 - p) / n_c + (p + d) * (1 - p - d) / n_t))
    pbar = p + d * n_t / (n_c + n_t); se_null = np.sqrt(pbar * (1 - pbar) * (1 / n_c + 1 / n_t))
    return float(stats.norm.cdf((abs(d) - za * se_null) / se0) + stats.norm.cdf((-abs(d) - za * se_null) / se0))


def n_required(p, d, alpha=.05, power=.8):
    za, zb = stats.norm.ppf(1 - alpha / 2), stats.norm.ppf(power); return int(np.ceil((za + zb) ** 2 * (p * (1 - p) + (p + d) * (1 - p - d)) / d ** 2))


def type_sm(true_d, se, alpha=.05, sims=200_000, seed=0):
    """Gelman-Carlin Type S (wrong sign) and Type M (exaggeration) for a study with standard error `se` and true effect `true_d`."""
    rng = np.random.default_rng(seed); est = rng.normal(true_d, se, sims); sig = np.abs(est / se) > stats.norm.ppf(1 - alpha / 2)
    if sig.sum() == 0: return dict(power=0.0, type_s=np.nan, exaggeration=np.nan)
    return dict(power=float(sig.mean()), type_s=float((np.sign(est[sig]) != np.sign(true_d)).mean()), exaggeration=float(np.abs(est[sig]).mean() / abs(true_d)))


def analyze_counts(xc, nc, xt, nt, alpha=.05, power=.8, delta=None, planned_split=.5, srm_alpha=1e-3):
    """Full readout for a two-arm conversion experiment. xc/xt = conversions, nc/nt = users (control/treatment)."""
    pc, pt = xc / nc, xt / nt; d = pt - pc; lo, hi = newcombe(xc, nc, xt, nt, alpha); z = stats.norm.ppf(1 - alpha / 2)
    pbar = (xc + xt) / (nc + nt); se0 = np.sqrt(pbar * (1 - pbar) * (1 / nc + 1 / nt)); zs = d / se0; se_u = np.sqrt(pc * (1 - pc) / nc + pt * (1 - pt) / nt)
    srm = stats.chisquare([nt, nc], [(nc + nt) * planned_split, (nc + nt) * (1 - planned_split)]).pvalue
    out = dict(n_control=nc, n_treatment=nt, rate_control=pc, rate_treatment=pt, abs_lift=d, rel_lift=d / pc if pc else np.nan, ci_low=lo, ci_high=hi,
               wald_low=d - z * se_u, wald_high=d + z * se_u, z=zs, p_value=2 * stats.norm.sf(abs(zs)), cohens_h=2 * np.arcsin(np.sqrt(pt)) - 2 * np.arcsin(np.sqrt(pc)),
               significant=bool(2 * stats.norm.sf(abs(zs)) < alpha), srm_p=srm, srm_flag=bool(srm < srm_alpha), mde_80=mde(pc, nc, nt, alpha, power),
               se=se_u, type_sm_at_observed=type_sm(d, se_u) if abs(d) > 0 else None)
    if delta is not None:
        out.update(delta=delta, power_at_delta=power_at(pc, delta, nc, nt, alpha), n_per_arm_for_delta=n_required(pc, delta, alpha, power),
                   type_sm_at_delta=type_sm(delta, se_u))
    return out


def bootstrap_mean_diff(a, b, B=4000, seed=0, alpha=.05):
    """Percentile bootstrap CI for mean(b)-mean(a); heavy-tailed revenue breaks normal-theory intervals."""
    rng = np.random.default_rng(seed); out = np.empty(B); i = 0
    while i < B:
        k = min(250, B - i); ia = rng.integers(0, len(a), (k, len(a))); ib = rng.integers(0, len(b), (k, len(b)))
        out[i:i + k] = b[ib].mean(axis=1) - a[ia].mean(axis=1); i += k
    return float(b.mean() - a.mean()), float(np.quantile(out, alpha / 2)), float(np.quantile(out, 1 - alpha / 2))


def decide(r, delta, guard=None):
    """Returns (decision, reason). Statistical significance alone never produces 'Ship'."""
    lo, hi, d = r["ci_low"], r["ci_high"], r["abs_lift"]; g = ""
    if r["srm_flag"]: return "DO NOT TRUST", f"sample-ratio mismatch (p={r['srm_p']:.1e}): assignment/logging is broken; any lift estimate is suspect. Fix and rerun."
    if hi < 0: return "DO NOT SHIP", f"significantly harmful (CI [{lo * 100:+.2f}, {hi * 100:+.2f}]pp)."
    if guard is not None and guard["ci_high"] < 0 and lo > 0:
        return "CONFLICT", f"primary metric improves ({d * 100:+.2f}pp) but revenue per user falls significantly; needs a business decision."
    if lo >= delta:
        if guard is not None and guard["ci_low"] <= 0 <= guard["ci_high"] and guard["diff"] < 0:
            return "CONFLICT", f"primary clears the {delta * 100:.1f}pp bar (CI lower {lo * 100:+.2f}pp) but revenue per enrolled user is not up (point {guard['diff']:+.2f}, CI [{guard['ci_low']:+.2f}, {guard['ci_high']:+.2f}]): conversion gain may be low-value."
        return "SHIP", f"CI lower bound {lo * 100:+.2f}pp is above the {delta * 100:.1f}pp practical threshold."
    if lo > 0 and hi < delta: return "DO NOT SHIP (too small)", f"statistically significant but even the CI upper bound {hi * 100:+.2f}pp is below the {delta * 100:.1f}pp threshold."
    if lo > 0: return "EXTEND / LIKELY POSITIVE", f"effect is positive (CI lower {lo * 100:+.2f}pp) but may be smaller than the {delta * 100:.1f}pp threshold (CI upper {hi * 100:+.2f}pp); tighten the interval before committing."
    if hi < delta: return "STOP: NO MEANINGFUL EFFECT", f"CI [{lo * 100:+.2f}, {hi * 100:+.2f}]pp rules out effects as large as {delta * 100:.1f}pp."
    return "INCONCLUSIVE: UNDERPOWERED", f"CI [{lo * 100:+.2f}, {hi * 100:+.2f}]pp includes both zero and the {delta * 100:.1f}pp threshold; do not conclude 'no effect'. Needs {r.get('n_per_arm_for_delta', 0):,} per arm for 80% power at the threshold (has {min(r['n_control'], r['n_treatment']):,})."


def run_all(con=None):
    import duckdb
    con = con or duckdb.connect(os.path.join(ROOT, "data", "kpix.duckdb"), read_only=True)
    ex = con.execute("SELECT * FROM experiments ORDER BY 1").df(); rows = []
    for e in ex.itertuples():
        d = con.execute("SELECT variant, converted, revenue_30d_usd FROM experiment_events WHERE experiment_id=?", [e.experiment_id]).df()
        c, t = d[d.variant == "control"], d[d.variant == "treatment"]; delta = DELTA[e.primary_metric]
        r = analyze_counts(int(c.converted.sum()), len(c), int(t.converted.sum()), len(t), delta=delta, planned_split=float(e.planned_split))
        guard = None
        if e.primary_metric == "paid_conversion_30d":
            m, lo, hi = bootstrap_mean_diff(c.revenue_30d_usd.values.astype(float), t.revenue_30d_usd.values.astype(float)); guard = dict(diff=m, ci_low=lo, ci_high=hi)
        dec, why = decide(r, delta, guard); tr = TRUTH[e.experiment_id]
        r.pop("type_sm_at_observed"); r.pop("type_sm_at_delta")
        rows.append(dict(experiment_id=e.experiment_id, name=e.experiment_name, metric=e.primary_metric, true_effect=tr, decision=dec, reason=why,
                         rev_per_user_diff=guard["diff"] if guard else np.nan, rev_ci_low=guard["ci_low"] if guard else np.nan, rev_ci_high=guard["ci_high"] if guard else np.nan, **r))
    return pd.DataFrame(rows)


# ---------------- Monte Carlo validation of the statistics themselves ----------------
def monte_carlo(sims=4000, seed=0):
    rng = np.random.default_rng(seed); rows = []
    for p in (.07, .43):
        for n in (500, 2000, 8000):
            for true_d, label in ((0.0, "null"), (.02, "effect +2pp")):
                xc = rng.binomial(n, p, sims); xt = rng.binomial(n, p + true_d, sims); pc, pt = xc / n, xt / n
                pbar = (xc + xt) / (2 * n); se0 = np.sqrt(2 * pbar * (1 - pbar) / n); z = (pt - pc) / se0; sig = np.abs(z) > 1.96
                lo = np.empty(sims); hi = np.empty(sims)
                for i in range(sims): lo[i], hi[i] = newcombe(xc[i], n, xt[i], n)
                se_u = np.sqrt(pc * (1 - pc) / n + pt * (1 - pt) / n); wl, wh = (pt - pc) - 1.96 * se_u, (pt - pc) + 1.96 * se_u
                ship_p = sig & (pt > pc); ship_ci = lo >= .01
                rows.append(dict(base_rate=p, n_per_arm=n, scenario=label, reject_rate=sig.mean(), analytic_power=power_at(p, true_d, n, n) if true_d else .05,
                                 newcombe_coverage=np.mean((lo <= true_d) & (true_d <= hi)), wald_coverage=np.mean((wl <= true_d) & (true_d <= wh)),
                                 ship_if_p_lt_05=ship_p.mean(), ship_if_ci_lower_ge_1pp=ship_ci.mean()))
    # peeking: 5 equally spaced looks, stop at the first p<0.05 under the NULL
    p, n, K = .1, 4000, 5; xc = rng.binomial(n // K, p, (sims, K)).cumsum(1); xt = rng.binomial(n // K, p, (sims, K)).cumsum(1); m = (np.arange(1, K + 1) * (n // K))[None, :]
    pb = (xc + xt) / (2 * m); z = (xt / m - xc / m) / np.sqrt(2 * pb * (1 - pb) / m); peek = (np.abs(z) > 1.96).any(1).mean(); final = (np.abs(z[:, -1]) > 1.96).mean()
    return pd.DataFrame(rows), dict(false_positive_rate_final_look_only=float(final), false_positive_rate_stop_at_first_significant_of_5=float(peek))


def main():
    art = os.path.join(ROOT, "data", "artifacts"); os.makedirs(art, exist_ok=True)
    res = run_all(); res.round(5).to_csv(f"{art}/experiment_results.csv", index=False)
    mc, peek = monte_carlo(); mc.round(4).to_csv(f"{art}/ab_monte_carlo.csv", index=False); json.dump(peek, open(f"{art}/ab_peeking.json", "w"), indent=1)
    pd.set_option("display.width", 230); pd.set_option("display.max_colwidth", 70)
    print(res[["experiment_id", "name", "n_control", "n_treatment", "rate_control", "rate_treatment", "abs_lift", "ci_low", "ci_high", "p_value", "srm_p", "mde_80", "power_at_delta", "true_effect", "decision"]].round(4).to_string(index=False))
    print(mc.round(3).to_string(index=False)); print(peek)
    forest(res)


def forest(res):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(9, 4.2)); y = np.arange(len(res))[::-1]
    for yi, r in zip(y, res.itertuples()):
        col = "#d62728" if r.srm_flag else "#1f77b4"
        ax.errorbar(r.abs_lift * 100, yi, xerr=[[(r.abs_lift - r.ci_low) * 100], [(r.ci_high - r.abs_lift) * 100]], fmt="o", color=col, capsize=3)
        ax.scatter(r.true_effect * 100, yi, marker="D", color="k", zorder=3, s=26)
        ax.axvline(r.delta * 100, ymin=(yi) / len(res) + .02, ymax=(yi + 1) / len(res) - .02, color="#2ca02c", lw=2, alpha=.7)
    ax.axvline(0, color="#999", lw=.8); ax.set_yticks(y); ax.set_yticklabels([f"E{r.experiment_id} {r.name[:24]}" for r in res.itertuples()], fontsize=8)
    ax.set_xlabel("absolute lift on the primary metric (pp), 95% Newcombe CI"); ax.set_title("Observed lift vs planted truth (black diamond) and practical threshold (green); red = SRM", fontsize=9)
    plt.tight_layout(); plt.savefig(os.path.join(ROOT, "docs", "img", "ab_forest.png"), dpi=110)


if __name__ == "__main__":
    main()
