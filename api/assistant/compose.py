"""
Deterministic answer composer. Every number is formatted from an evidence item and every sentence that carries a number carries a citation, so the
template answer is faithful by construction; the verifier still checks it (and any LLM rewrite) independently.
"""
import re

CAUSAL_FREE = True


def money(v):
    a = abs(v); sg = "-" if v < 0 else ""
    return f"{sg}${a / 1e6:.2f}M" if a >= 1e6 else f"{sg}${a / 1e3:.1f}k" if a >= 1e4 else f"{sg}${a:,.0f}"


def fmt(v, unit, signed=False):
    sg = "+" if signed and v > 0 else ""
    if unit == "usd": return money(v)
    if unit == "ratio": return f"{v * 100:.2f}%"
    if unit == "pct": return f"{sg}{v:.0f}%" if abs(v - round(v)) < 1e-9 else f"{sg}{v:.1f}%"
    if unit == "pp": return f"{sg}{v:.1f}pp"
    if unit == "count": return f"{v:,.0f}"
    if unit == "p": return f"{v:.3f}"
    if unit == "x": return f"{v:.2f}x"
    if unit == "seconds": return f"{v:,.0f}s"
    return f"{v:.2f}"


def N(ev, name, signed=False):
    v, u = ev.nums[name]; return fmt(v, u, signed)


def cite(*ids): return "".join(f"[{i}]" for i in ids if i)
def cap(s): return s[:1].upper() + s[1:]


def compose(P, R, ctx):
    return {"why_change": why, "kpi_value": value, "definition": definition, "segment_compare": segment, "forecast": forecast, "experiment_decision": experiment,
            "anomaly": anomaly, "priority": priority}[P.intent](P, R)


def why(P, R):
    b, r = R.bundle, R.refs
    if "unavailable" in r: e = b.get(r["unavailable"]); return f"I cannot explain that yet: {e.text['detail']} {cite(e.id)}."
    ch = b.get(r["change"]); lab = ch.text["label"]; d = ch.text["direction"]; pct = ch.nums["change_pct"][0]; per, base = ch.text["period_cur"], ch.text["period_base"]
    verb = {"up": "rose", "down": "fell", "flat": "was flat"}[d]; out = []
    move = f"{verb} {abs(pct):.1f}%" if d != "flat" else "was flat"
    head = f"{lab} {move} from {N(ch, 'v0')} in {base} to {N(ch, 'v1')} in {per} {cite(ch.id)}."
    if "premise" in r:
        asked = b.get(r["premise"]).text["asked"]; head = f"{lab} did not {'fall' if asked == 'down' else 'rise'}; it {move} from {N(ch, 'v0')} in {base} to {N(ch, 'v1')} in {per} {cite(ch.id)}, the opposite of what the question assumes."
    out.append(head)
    cs = [b.get(i) for i in r.get("contrib", [])]; conc = b.get(r["conc"]) if "conc" in r else None
    t2p = b.get(r["t2"]).nums["placebo_p"][0] if "t2" in r else None
    if conc and conc.text["verdict"] == "concentrated" and cs:
        c = cs[0]; strong = t2p is None or t2p < .05
        s = (f"The change is concentrated in {c.text['dimension']} = {c.text['slice']}" if strong else f"The change leans toward {c.text['dimension']} = {c.text['slice']}, but only as a weak lead") + f": it accounts for {N(c, 'contribution_pp', True)} of the total change"
        if "share_of_change_pct" in c.nums: s += f" ({N(c, 'share_of_change_pct')} of it)"
        if "rate_pp" in c.nums: s += f", split into a rate effect of {N(c, 'rate_pp', True)} and a mix effect of {N(c, 'mix_pp', True)}"
        out.append(s + f" {cite(c.id, conc.id)}.")
    elif conc:
        c = cs[0] if cs else None
        s = f"No single slice stands out: the largest {conc.text['dimension']} slice carries {N(conc, 'concentration_pct')} of the absolute movement, which is within what no-event periods produce ({N(conc, 'null_pctile')}th percentile {N(conc, 'null_q95_pct')}, p = {N(conc, 'p')}) {cite(conc.id)}"
        if c: s += f"; the biggest contributor, {c.text['dimension']} = {c.text['slice']}, accounts for {N(c, 'contribution_pp', True)} of the change {cite(c.id)}"
        out.append(s + ", so the change is broad rather than tied to one segment.")
        if len(cs) > 1: out.append("Other leading contributors: " + "; ".join(f"{x.text['dimension']} = {x.text['slice']} ({N(x, 'contribution_pp', True)}) {cite(x.id)}" for x in cs[1:]) + ". These slices overlap, so their contributions are not additive across dimensions.")
    elif cs == [] and "t2" in r: pass
    if "t2" in r:
        t2 = b.get(r["t2"]); out.append(f"The {t2.text['slice']} slice changed by {N(t2, 'slice_change_pct', True)} against a placebo p-value of {N(t2, 'placebo_p')}, " + ("which is unusual compared with comparable no-event periods" if t2.nums["placebo_p"][0] < .05 else "which is not unusual compared with comparable no-event periods") + f" {cite(t2.id)}.")
    if "t3" in r:
        t3 = b.get(r["t3"]); out.append(f"A difference-in-differences comparison with the other slices gives a ratio of {N(t3, 'did_ratio')} (placebo p = {N(t3, 'placebo_p')}) {cite(t3.id)}; this is quasi-causal evidence that assumes the slices would otherwise have moved in parallel, not proof.")
    if "holiday" in r:
        h = b.get(r["holiday"]); hc, hb = h.nums["holiday_days_cur"][0], h.nums["holiday_days_base"][0]
        if hc and not hb: out.append(f"{N(h, 'holiday_days_cur')} of the {N(h, 'days_in_period')} days in {per} fall in the known year-end slowdown, so a seasonal dip in activity is expected {cite(h.id)}.")
        elif hb and not hc: out.append(f"The comparison period ({base}) contains {N(h, 'holiday_days_base')} days of the known year-end slowdown while {per} contains none, so the baseline is seasonally low {cite(h.id)}.")
        else: out.append(f"The known year-end slowdown covers {N(h, 'holiday_days_cur')} days of {per} and {N(h, 'holiday_days_base')} days of {base}, which distorts the comparison {cite(h.id)}.")
    if "yoy" in r:
        y = b.get(r["yoy"]); out.append(f"Compared with the same period a year earlier ({y.text['period']}) it is {y.text['direction']} {abs(y.nums['yoy_pct'][0]):.1f}% {cite(y.id)}.")
    for a in r.get("anoms", []):
        e = b.get(a); out.append(f"The anomaly detector raised a {e.text['severity']} alert from {e.text['start']} to {e.text['end']} ({N(e, 'deviation_pct', True)} vs expected, peak score {N(e, 'peak')}) {cite(e.id)}.")
    return " ".join(out)


def value(P, R):
    b, r = R.bundle, R.refs
    if "unavailable" in r: e = b.get(r["unavailable"]); return f"I cannot report that: {e.text['detail']} {cite(e.id)}."
    e = b.get(r["value"]); lab = e.text["label"]; basis = f" ({e.text['basis']})" if e.text.get("basis") else ""
    s = f"{lab} was {N(e, 'value')}{basis} in {e.text['period']} {cite(e.id)}."
    if "change_pct" in e.nums: s += f" That is {e.text['direction']} {abs(e.nums['change_pct'][0]):.1f}% from {e.text['previous_period']} ({N(e, 'previous')}) {cite(e.id)}."
    if "yoy" in r: y = b.get(r["yoy"]); s += f" Versus a year earlier ({N(y, 'yoy_value')}) it is {y.text['direction']} {abs(y.nums['yoy_pct'][0]):.1f}% {cite(y.id)}."
    if "health" in r: h = b.get(r["health"]); s += f" Its health status is {h.text['status']} with a score of {N(h, 'score')} {cite(h.id)}; the health score is a triage ranking, not an alarm."
    return s


def definition(P, R):
    e = R.bundle.get(R.refs["defn"]); s = f"{e.text['label']}: {e.text['meaning']} {cite(e.id)} Formula: {e.text['formula']} {cite(e.id)} How to read it: {e.text['interpretation']} {cite(e.id)}"
    if e.text.get("caveats"): s += f" Caveat: {e.text['caveats']} {cite(e.id)}"
    return s


def segment(P, R):
    b, r = R.bundle, R.refs
    if "note" in r: return cap(b.get(r["note"]).text["detail"]) + f" {cite(r['note'])}."
    pe = b.get(r["period"]); items = [b.get(i) for i in r["items"]]; lead = items[0]
    def one(e, first=False):
        s = f"{e.text['slice']} at {N(e, 'value')}"
        if "n_denominator" in e.nums: s += f" (base of {N(e, 'n_denominator')}"; s += f", {N(pe, 'ci_level')} interval {N(e, 'ci_low')} to {N(e, 'ci_high')})" if "ci_low" in e.nums else ")"
        return s + f" {cite(e.id, pe.id if 'ci_low' in e.nums else None)}"
    out = [f"By {pe.text['dimension']}, {pe.text['kpi']} is {pe.text['order']} for {one(lead)} over {pe.text['detail']}" + (", followed by " + "; ".join(one(x) for x in items[1:]) if len(items) > 1 else "") + "."]
    if "sep" in r:
        sp = b.get(r["sep"]).text["separated"] == "True"; out.append(f"The top two intervals {'do not overlap, so the ranking is statistically clear' if sp else 'overlap, so the ranking between the top two is not statistically clear'} {cite(r['sep'])}.")
    out.append("This is an observed ranking, not an explanation of why the slices differ.")
    return " ".join(out)


def forecast(P, R):
    b, r = R.bundle, R.refs
    if "note" in r: return cap(b.get(r["note"]).text["detail"]) + f" {cite(r['note'])}."
    f, a = b.get(r["fc"]), b.get(r["acc"])
    if f.text["kind"] == "revenue_total": s = f"Revenue is forecast at {N(f, 'total')} for the next {N(f, 'horizon_days')} days ({f.text['start']} to {f.text['end']}), about {N(f, 'mean_daily')} per day, using the {f.text['model']} model {cite(f.id)}."
    else: s = f"{f.text['label']} is forecast at an average of {N(f, 'mean_daily')} per day for the next {N(f, 'horizon_days')} days ({f.text['start']} to {f.text['end']}) using the {f.text['model']} model {cite(f.id)}."
    s += f" In walk-forward tests this model missed the {N(a, 'total28_ape_pct')[:-1]}% mark on 28-day totals on average" if False else ""
    s += f" In walk-forward validation the average error on a {N(f, 'horizon_days')}-day total was {N(a, 'total28_ape_pct')} and the daily MAPE was {N(a, 'mape_pct')} {cite(f.id, a.id)}."
    s += f" The {N(a, 'nominal_pct')} intervals covered only {N(a, 'coverage_pct')} of outcomes, so treat them as optimistic {cite(a.id)}. Forecasts cannot anticipate incidents or pricing changes."
    return s


def experiment(P, R):
    b, r = R.bundle, R.refs
    if R.clarification: return R.clarification["reason"]
    e = b.get(r["exp"]); t = e.text; dec = t["decision"]
    s = [f"{t['name']} ({t['experiment']}) compared {N(e, 'n_control')} control and {N(e, 'n_treatment')} treatment users on {t['metric']}: {N(e, 'rate_control')} vs {N(e, 'rate_treatment')} {cite(e.id)}.",
         f"The lift is {N(e, 'lift_pp', True)} ({N(e, 'ci_level')} interval {N(e, 'ci_low_pp', True)} to {N(e, 'ci_high_pp', True)}, " + (f"p below {N(e, 'p_floor')}" if e.nums["p_value"][0] < .001 else f"p = {N(e, 'p_value')}") + f") {cite(e.id)}."]
    if dec == "DO NOT TRUST": s.append(f"Recommendation: do not rely on this result. The arm sizes differ more than random assignment allows (sample-ratio-mismatch test p below {N(e, 'srm_threshold')}), which means assignment or logging is broken; fix it and rerun {cite(e.id)}.")
    elif dec == "SHIP": s.append(f"Recommendation: ship. The lower end of the interval ({N(e, 'ci_low_pp', True)}) clears the practical threshold of {N(e, 'delta_pp')} {cite(e.id)}.")
    elif dec == "CONFLICT": s.append(f"Recommendation: do not ship on conversion alone. The primary metric clears the practical threshold of {N(e, 'delta_pp')}, but revenue per enrolled user changed by {N(e, 'rev_diff')} (interval {N(e, 'rev_ci_low')} to {N(e, 'rev_ci_high')}), so the extra conversions may be low value; this needs a business decision {cite(e.id)}.")
    elif dec.startswith("INCONCLUSIVE"): s.append(f"Recommendation: do not ship yet and do not conclude there is no effect. The interval includes both zero and the practical threshold of {N(e, 'delta_pp')}; the test could only reliably detect lifts of {N(e, 'mde_pp')} or more, and its power at the threshold is {N(e, 'power_at_delta_pct')} {cite(e.id)}.")
    elif dec.startswith("STOP"): s.append(f"Recommendation: stop. The interval's upper end ({N(e, 'ci_high_pp', True)}) is below the practical threshold of {N(e, 'delta_pp')}, so effects that large can be ruled out {cite(e.id)}.")
    elif dec.startswith("DO NOT SHIP (too small)"): s.append(f"Recommendation: do not ship. The effect is statistically detectable but the interval's upper end ({N(e, 'ci_high_pp', True)}) is below the practical threshold of {N(e, 'delta_pp')} {cite(e.id)}.")
    elif dec.startswith("DO NOT SHIP"): s.append(f"Recommendation: do not ship. The treatment is significantly worse than control {cite(e.id)}.")
    else: s.append(f"Recommendation: keep testing. The effect looks positive but may be smaller than the practical threshold of {N(e, 'delta_pp')}; tighten the interval before committing {cite(e.id)}.")
    s.append(f"The {N(e, 'delta_pp')} practical threshold is an assumption, not derived from unit economics {cite(e.id)}.")
    return " ".join(s)


def anomaly(P, R):
    b, r = R.bundle, R.refs
    if "note" in r: return cap(b.get(r["note"]).text["detail"]) + f" {cite(r['note'])}."
    sc = b.get(r["scope"]); n = int(sc.nums["n_events"][0]); evs = [b.get(i) for i in r["events"]]
    if n == 0: return f"No alerts met the anomaly policy for {sc.text['kpi']} since {sc.text['since']}: {N(sc, 'n_events')} events {cite(sc.id)}."
    s = [f"The detector raised {N(sc, 'n_events')} alert(s) for {sc.text['kpi']} since {sc.text['since']} {cite(sc.id)}; the strongest:"]
    for e in evs: s.append(f"{e.text['severity']} {e.text['direction']}ward alert from {e.text['start']} to {e.text['end']}: {N(e, 'actual')} vs {N(e, 'expected')} expected ({N(e, 'deviation_pct', True)}), peak score {N(e, 'peak')} {cite(e.id)}.")
    s.append("Known holidays are suppressed; run a root-cause analysis on an alert's dates to see which slices carry it.")
    return " ".join(s)


def priority(P, R):
    b, r = R.bundle, R.refs
    if "note" in r: return cap(b.get(r["note"]).text["detail"]) + f" {cite(r['note'])}."
    items = [b.get(i) for i in r["items"]]
    s = ["The three KPIs with the lowest health scores are: " + "; ".join(f"{e.text['label']} ({e.text['status']}, score {N(e, 'score')} in {e.text['month']}; main drivers: {e.text['drivers']}) {cite(e.id)}" for e in items) + "."]
    s.append("The health score is a triage ranking: it ranks well but raises many false alarms, so confirm with the root-cause analysis before acting.")
    return " ".join(s)
