#!/usr/bin/env python3
"""
KPI-X synthetic data generator -- fictional company "Lumen" (collaboration SaaS, freemium).

Writes DIRTY raw parquet files to data/raw/ plus data/ground_truth/ (planted shifts, experiment
true effects, injected defects) so downstream modules can be *evaluated*, not just demoed.

Usage:  python src/generate_data.py --scale 2.0 --seed 42
        (scale 2.0 (default) ~ 6.6M visits, ~300k signups, ~11M events, ~270k transactions, ~2.4GB peak RAM; use --scale 0.05 for a quick test)

Causal structure (documented so analysts can reason about it):
  latent engagement e -> activation, paid conversion, feature adoption, usage, tickets, churn
  feature adoption (smart_search) -> LOWER churn  (true causal effect; confounded by e)
  ai_summary adoption -> NO effect on churn       (correlated with e only; a causal-inference trap)
"""
import argparse, json, os
import numpy as np, pandas as pd

START, END = pd.Timestamp("2024-01-01"), pd.Timestamp("2025-12-31")
DAYS = pd.date_range(START, END)
ND = len(DAYS)
DS = DAYS.values.astype("datetime64[s]").astype("int64")  # epoch secs at day start
sig = lambda x: 1 / (1 + np.exp(-x))
d_idx = lambda s: (pd.Timestamp(s) - START).days

REG = [(1, "US", "United States", "NA", 1.00, .34), (2, "CA", "Canada", "NA", 1.00, .07),
       (3, "GB", "United Kingdom", "EMEA", 1.00, .09), (4, "DE", "Germany", "EMEA", 1.00, .09),
       (5, "FR", "France", "EMEA", 1.00, .06), (6, "IN", "India", "APAC", .55, .12),
       (7, "AU", "Australia", "APAC", 1.00, .05), (8, "JP", "Japan", "APAC", .95, .06),
       (9, "SG", "Singapore", "APAC", 1.00, .05), (10, "BR", "Brazil", "LATAM", .60, .07)]
REG_W = np.array([r[5] for r in REG]); REG_PI = np.array([r[4] for r in REG])
REG_CONV = np.array([1.0, 1.0, 1.05, 1.0, 1.0, .8, 1.05, .9, 1.0, .85])
US, DE, FR = 0, 3, 4

CH = ["organic_search", "paid_search", "paid_social", "referral", "email", "direct", "partnerships"]
CH_SHARE = np.array([.28, .18, .14, .10, .08, .15, .07])
CH_CONV = np.array([.045, .05, .03, .08, .06, .06, .05])
CH_E = np.array([.03, .0, -.08, .08, .02, .0, .04])         # engagement shift by channel
CAMP_CH = [1, 2, 4, 6]
CPC = {1: 3.0, 2: 1.6, 4: .3, 6: 2.0}
DEV = ["desktop", "mobile", "tablet"]; DEV_CONV = np.array([1.15, .8, .9])
SEG = ["Consumer", "SMB", "Mid-Market", "Enterprise"]
SEG_BY_CH = np.array([[.45, .40, .14, .01], [.36, .43, .205, .005], [.62, .30, .075, .005],
                      [.30, .42, .26, .02], [.41, .40, .18, .01], [.32, .38, .27, .03], [.15, .30, .50, .05]])
PLANS = ["Pro", "Team", "Enterprise"]; PRICE = np.array([12., 20., 35.]); COGS = np.array([.22, .20, .17, .10, .12, .15, .14])
FEATS = ["dashboards", "collaboration", "reports", "integrations", "automation", "api_access", "smart_search", "ai_summary"]
F_BASE = np.array([.55, .5, .35, .3, .2, .1, .35, .3]); F_W = np.array([3, 2, 1.5, 1, .8, .3, 1.5, 1.2])
F_LAUNCH = np.array([0, 0, 0, 0, 0, 0, d_idx("2024-09-01"), d_idx("2025-05-01")])
SS, AIS = 6, 7

# --- planted ground truth ---------------------------------------------------------------------------
A1 = (d_idx("2025-04-01"), d_idx("2025-06-30"))   # US Enterprise churn x5  (competitor launch)
A2 = (d_idx("2025-06-10"), d_idx("2025-07-20"))   # mobile signup conversion x0.55 (app release bug)
A3 = (d_idx("2025-08-01"), d_idx("2025-09-30"))   # paid_social blast: volume x2.2, conv x0.5, CPC x1.5
A4 = (d_idx("2025-11-12"), d_idx("2025-11-14"))   # payment outage DE+FR: 85% of charges fail
EXPS = [  # id, name, hypothesis, metric, start, end, traffic, true_effect_abs, note
    (1, "Onboarding checklist", "A guided checklist raises 7-day activation", "activation_7d", "2024-04-01", "2024-04-30", .5, .04, ""),
    (2, "Pricing page redesign", "Simpler pricing page raises paid conversion", "paid_conversion_30d", "2024-07-01", "2024-07-31", .6, .025,
     "converts more but treatment buyers pick fewer seats (ARPU -25%): metric conflict"),
    (3, "Annual plan nudge", "Banner nudging annual billing raises paid conversion", "paid_conversion_30d", "2024-11-01", "2024-11-30", .6, 0.0, "true null"),
    (4, "Smart-search onboarding prompt", "Prompting smart search raises activation", "activation_7d", "2025-02-01", "2025-02-28", .15, .02,
     "real but small effect, low traffic -> underpowered"),
    (5, "One-page checkout", "One-page checkout raises paid conversion", "paid_conversion_30d", "2025-08-01", "2025-08-31", .6, .03,
     "sample-ratio mismatch injected: 12% of treatment rows dropped from logs"),
    (6, "Dark mode default", "Dark mode default raises activation", "activation_7d", "2025-10-01", "2025-11-15", .7, .0, "true null")]


def nullable(v, ok):
    """Int32 array with NA where ok is False."""
    return pd.arrays.IntegerArray(np.asarray(v, dtype=np.int32), ~np.asarray(ok))


def expand(n):
    n = n.astype(np.int64); idx = np.repeat(np.arange(len(n)), n)
    return idx, np.arange(n.sum()) - np.repeat(np.cumsum(n) - n, n)


def main(scale, seed, out):
    rng = np.random.default_rng(seed)
    raw = os.path.join(out, "raw"); gt = os.path.join(out, "ground_truth")
    os.makedirs(raw, exist_ok=True); os.makedirs(gt, exist_ok=True)
    W = lambda df, name: df.to_parquet(os.path.join(raw, name + ".parquet"), index=False)
    stats = {}

    # ---------------- dimensions ----------------
    regions = pd.DataFrame(REG, columns=["region_id", "country_code", "country_name", "market", "price_index", "w"]).drop(columns="w")
    dow, doy, mon = DAYS.dayofweek.values, DAYS.dayofyear.values, DAYS.month.values
    hol = ((mon == 12) & (DAYS.day.values >= 20)) | ((mon == 1) & (DAYS.day.values <= 2))
    dates = pd.DataFrame({"date_id": DAYS.date, "year": DAYS.year, "quarter": DAYS.quarter, "month": mon,
                          "week_of_year": DAYS.isocalendar().week.values.astype(int), "day_of_week": dow,
                          "is_weekend": dow >= 5, "is_holiday_period": hol})
    products = pd.DataFrame({"product_id": range(1, 8),
                             "product_name": PLANS + ["Advanced Analytics", "Priority Support", "Extra Storage", "AI Assistant"],
                             "product_type": ["plan"] * 3 + ["addon"] * 4,
                             "unit_price": list(PRICE) + [49., 99., 19., 29.], "cogs_pct": COGS,
                             "launch_date": [START.date()] * 6 + [pd.Timestamp("2025-02-01").date()]})
    W(regions, "regions"); W(dates, "dates"); W(products, "products")

    # ---------------- daily activity profile (seasonality) ----------------
    t = np.arange(ND)
    annual = 1 + .12 * np.cos(2 * np.pi * (doy - 270) / 365) + .06 * np.cos(4 * np.pi * (doy - 15) / 365)
    mult = (1 + .45 * t / ND) * np.where(dow < 5, 1.12, .55) * annual * np.where(hol, .6, 1.0)
    acc = np.where(dow < 5, 1.0, .35) * annual / 1.18 * np.where(hol, .6, 1.0)  # thinning profile for product sessions

    # ---------------- campaigns ----------------
    mi_day = (DAYS.year.values - 2024) * 12 + DAYS.month.values - 1
    glob = np.full((7, 24), -1, np.int32); regc = np.full((7, 24, 10), -1, np.int32); camps = []; cid = 1
    for ch in CAMP_CH:
        for m in range(24):
            ms = pd.Timestamp(2024 + m // 12, m % 12 + 1, 1); me = ms + pd.offsets.MonthEnd(0)
            camps.append((cid, f"{CH[ch]}_{ms:%Y-%m}_GLOBAL", CH[ch], None, ms.date(), me.date(), rng.choice(["acquisition", "retargeting", "trial_promo", "brand"]))); glob[ch, m] = cid; cid += 1
            for r in rng.choice(10, 2, replace=False):
                camps.append((cid, f"{CH[ch]}_{ms:%Y-%m}_{REG[r][1]}", CH[ch], REG[r][0], ms.date(), me.date(), "acquisition")); regc[ch, m, r] = cid; cid += 1
    SPECIAL = cid
    camps.append((SPECIAL, "PS_Summer_Push_2025", "paid_social", None, DAYS[A3[0]].date(), DAYS[A3[1]].date(), "acquisition"))
    campaigns = pd.DataFrame(camps, columns=["campaign_id", "campaign_name", "channel", "region_id", "start_date", "end_date", "objective"])
    campaigns["region_id"] = campaigns["region_id"].astype("Int64")
    camp_ch = np.zeros(SPECIAL + 1, np.int8)
    for r in camps: camp_ch[r[0]] = CH.index(r[2])

    # ---------------- visits (acquisition sessions) ----------------
    total = 3.3e6 * scale
    cnt_d, cnt_c, cnt_s = [], [], []
    for c in range(7):
        lam = CH_SHARE[c] * total / mult.sum() * mult * rng.lognormal(0, .05, ND)
        n = rng.poisson(lam); cnt_d.append(np.repeat(t, n)); cnt_c.append(np.full(n.sum(), c, np.int8)); cnt_s.append(np.zeros(n.sum(), bool))
        if c == 2:
            ex = np.zeros(ND); ex[A3[0]:A3[1] + 1] = 1.2 * lam[A3[0]:A3[1] + 1]
            n2 = rng.poisson(ex); cnt_d.append(np.repeat(t, n2)); cnt_c.append(np.full(n2.sum(), c, np.int8)); cnt_s.append(np.ones(n2.sum(), bool))
    day = np.concatenate(cnt_d).astype(np.int16); ch = np.concatenate(cnt_c); special = np.concatenate(cnt_s); del cnt_d, cnt_c, cnt_s
    N = len(day)
    ts = DS[day] + (np.clip(rng.normal(14.5, 4.5, N), 0, 23.4) * 3600 + rng.random(N) * 600).astype(np.int64)
    o = np.argsort(ts, kind="stable"); day, ch, special, ts = day[o], ch[o], special[o], ts[o]
    reg = rng.choice(10, N, p=REG_W / REG_W.sum()).astype(np.int8)
    pm = np.clip(.30 + .15 * day / ND + np.where(ch == 2, .2, 0), 0, .8)
    u = rng.random(N); dev = np.where(u < pm, 1, np.where(u < pm + .05, 2, 0)).astype(np.int8)
    mi = mi_day[day]; g = glob[ch, mi]; r_ = regc[ch, mi, reg]
    camp = np.where((r_ >= 0) & (rng.random(N) < .5), r_, g).astype(np.int32); camp[special] = SPECIAL
    p = CH_CONV[ch] * REG_CONV[reg] * DEV_CONV[dev] * np.where(dow[day] >= 5, .8, 1.0)
    p *= .045 / p.mean()
    p = np.where((dev == 1) & (day >= A2[0]) & (day <= A2[1]), p * .55, p)
    p = np.where(special, p * .5, p)
    signup = rng.random(N) < p
    dur = np.clip(rng.lognormal(np.log(75), .9, N) * np.where(signup, 3.2, 1), 1, 86400).astype(np.int32)
    acq = pd.DataFrame({"session_id": np.arange(1, N + 1), "visitor_id": 10_000_000 + np.arange(N, dtype=np.int64),
                        "customer_id": pd.array([pd.NA] * N, dtype="Int32"), "session_ts": ts.astype("datetime64[s]"),
                        "session_type": "acquisition", "duration_sec": dur,
                        "device": pd.Categorical.from_codes(dev, DEV), "channel": pd.Categorical.from_codes(ch, CH),
                        "campaign_id": nullable(camp, camp >= 0),
                        "region_id": (reg + 1).astype(np.int16)})
    # spend from clicks
    m_ = camp >= 0; key = camp[m_].astype(np.int64) * 1000 + day[m_]
    uk, uc = np.unique(key, return_counts=True); sc, sd = uk // 1000, uk % 1000
    cpc = np.array([CPC.get(int(camp_ch[c]), 1) for c in sc]) * np.where(sc == SPECIAL, 1.5, 1) * rng.lognormal(0, .08, len(sc))
    ctr = rng.uniform(.012, .04, SPECIAL + 1)[sc]
    spend = pd.DataFrame({"campaign_id": sc.astype(np.int32), "spend_date": DAYS[sd].date, "spend": np.round(uc * cpc, 2),
                          "impressions": (uc / ctr).astype(np.int32), "clicks": uc.astype(np.int32)})
    avg = spend.groupby("campaign_id").spend.mean()
    del m_, key
    # ---------------- customers ----------------
    ci = np.flatnonzero(signup); nC = len(ci); cust = np.arange(1, nC + 1)
    c_day, c_ts, c_reg, c_ch, c_dev, c_camp = day[ci].astype(np.int64), ts[ci], reg[ci].astype(np.int64), ch[ci].astype(np.int64), dev[ci].astype(np.int64), camp[ci]
    acq.loc[ci, "customer_id"] = cust.astype(np.int32)
    seg = np.zeros(nC, np.int64)
    for c in range(7):
        mk = c_ch == c; seg[mk] = rng.choice(4, mk.sum(), p=SEG_BY_CH[c] / SEG_BY_CH[c].sum())
    e = np.clip(rng.beta(2.2, 2.8, nC) + CH_E[c_ch] + np.array([0, 0, .02, .05])[seg], .02, .98)
    csize = np.where(seg == 0, np.nan, np.where(seg == 1, rng.integers(2, 51, nC), np.where(seg == 2, np.clip(rng.lognormal(5.5, .6, nC), 50, 1000), np.clip(rng.lognormal(8.0, .7, nC), 1000, 50000)))).round()
    csize[(seg > 0) & (rng.random(nC) < .12)] = np.nan  # missing
    del day, ch, special, ts, reg, dev, camp, p, signup, dur, mi, g, r_, pm, u

    # ---------------- experiments (assignment + true effects) ----------------
    act_d = np.zeros(nC); paid_d = np.zeros(nC); mrr_mult = np.ones(nC); enrolled = {}
    for (eid, nm, hy, met, s, e_, tr, eff, note) in EXPS:
        inw = (c_day >= d_idx(s)) & (c_day <= d_idx(e_)); en = inw & (rng.random(nC) < tr); tre = en & (rng.random(nC) < .5)
        enrolled[eid] = (np.flatnonzero(en), tre)
        (act_d if met == "activation_7d" else paid_d)[tre] += eff
        if eid == 2: mrr_mult[tre] = .75

    # ---------------- activation, conversion, plans ----------------
    act = rng.random(nC) < np.clip(sig(-.55 + 3 * (e - .5) + np.array([.2, -.35, -.05])[c_dev] + np.array([0, .1, .2, .3])[seg]) + act_d, .01, .99)
    pp = np.clip(sig(-3.8 + 3.5 * (e - .5) + 1.7 * act + np.array([-.2, .2, .5, .9])[seg] + np.array([0, .1, -.3, .2, 0, 0, .3])[c_ch]) + paid_d, .001, .99)
    paid_raw = rng.random(nC) < pp
    lag = np.minimum(rng.exponential(9, nC).astype(np.int64), 400)
    paid = paid_raw & (c_day + lag < ND)
    P = np.flatnonzero(paid); nP = len(P)
    plan = np.zeros(nC, np.int64)
    for s_, pr in enumerate([[1, 0, 0], [.55, .45, 0], [0, .85, .15], [0, .15, .85]]):
        mk = seg == s_; plan[mk] = rng.choice(3, mk.sum(), p=pr)
    seats = np.where(seg == 0, 1, np.where(seg == 1, rng.integers(2, 9, nC), np.where(seg == 2, np.clip(rng.lognormal(np.log(12), .5, nC), 5, 40), np.clip(rng.lognormal(np.log(60), .5, nC), 30, 200)))).round().astype(np.int64)
    annual = rng.random(nC) < .25
    mrr = np.round(seats * PRICE[plan] * REG_PI[c_reg] * mrr_mult * np.where(annual, .85, 1.0), 2)

    # ---------------- feature adoption ----------------
    adopt = rng.random((nC, 8)) < np.clip(F_BASE * (.4 + 1.2 * e[:, None]) * np.where(act, 1, .35)[:, None], 0, .95)
    adopt[:, 0] |= True  # everyone can use the core feature
    ad_day = np.maximum(c_day[:, None] + rng.exponential(14, (nC, 8)), F_LAUNCH + rng.exponential(21, (nC, 8)) * (F_LAUNCH > 0)[None, :])
    ad_day = np.where(adopt, ad_day, 9999)

    # ---------------- churn simulation (30-day periods) ----------------
    tick_n = rng.poisson((.15 + 1.4 * (1 - e) ** 2 * np.array([.6, .9, 1.2, 1.6])[seg]) * np.where(paid, 1.3, 1.0))
    start = (c_day + lag)[P]; eP, planP, annP, segP, regP = e[P], plan[P], annual[P], seg[P], c_reg[P]
    h0 = np.array([.050, .032, .014])[planP] * np.exp(-2.0 * (eP - .5)) * (1 + .10 * np.minimum(tick_n[P], 6))
    churn_k = np.zeros(nP, np.int64); alive = np.ones(nP, bool)
    for k in range(1, 25):
        b = start + 30 * k; el = alive & (b <= ND - 1) & (~annP | (k % 12 == 0))
        h = h0 * np.where(k <= 2, 1.8, 1.0) * np.where(ad_day[P, SS] <= b, .78, 1.0)
        h = h * np.where((regP == US) & (segP == 3) & (b >= A1[0]) & (b <= A1[1]), 5.0, 1.0)
        h = np.where(annP, 1 - (1 - np.minimum(h, .5)) ** 6, np.minimum(h, .6))  # annual plans are stickier
        ch_ = el & (rng.random(nP) < h); churn_k[ch_] = k; alive &= ~ch_
    cyc = np.where(annP, 360, 30)
    end_d = np.where(churn_k > 0, start + 30 * churn_k, -1)
    comp = (regP == US) & (segP == 3) & (end_d >= A1[0]) & (end_d <= A1[1])
    rs = rng.choice(["price", "no_need", "competitor", "support", "other"], nP, p=[.3, .3, .15, .15, .1])
    rs = np.where(comp & (rng.random(nP) < .7), "competitor", rs)
    subs = pd.DataFrame({"subscription_id": np.arange(1, nP + 1), "customer_id": cust[P].astype(np.int32),
                         "product_id": (planP + 1).astype(np.int16), "start_date": DAYS[start].date,
                         "end_date": pd.Series(DAYS[np.where(end_d >= 0, end_d, 0)].date).where(end_d >= 0),
                         "billing_cycle": np.where(annP, "annual", "monthly"), "seats": seats[P].astype(np.int16), "mrr_usd": mrr[P],
                         "status": np.where(end_d >= 0, "cancelled", "active"),
                         "cancel_reason": pd.Series(rs).where(end_d >= 0)})
    W(subs, "subscriptions")

    # ---------------- transactions ----------------
    life_end = np.full(nC, ND - 1, np.int64)
    life_end[P] = np.where(end_d >= 0, end_d, ND - 1)
    npay = np.where(end_d >= 0, churn_k // np.where(annP, 12, 1), (ND - 1 - start) // cyc + 1)
    conv_secs = (np.clip(rng.normal(14.5, 4.5, nP), 0, 23.4) * 3600).astype(np.int64)

    ix, j = expand(npay)
    tt = DS[start[ix] + j * cyc[ix]] + conv_secs[ix] + (j == 0) * rng.integers(60, 1200, len(ix))
    tx = [pd.DataFrame({"customer_id": cust[P][ix].astype(np.int32), "sub": ix + 1, "product_id": planP[ix] + 1, "ts": tt,
                        "type": np.where(j == 0, "new", "renewal"), "amount": np.where(annP, 12, 1)[ix] * mrr[P][ix], "cogs_pct": COGS[planP][ix]})]
    alive_end = np.where(end_d >= 0, end_d, ND - 1)
    for ai, (pid, base_p, price, launch) in enumerate([(4, [.06, .12, .25], 49., 0), (5, [0, .10, .30], 99., 0), (6, [.08, .12, .15], 19., 0), (7, [.10, .18, .22], 29., d_idx("2025-02-01"))]):
        has = rng.random(nP) < np.array(base_p)[planP] * (.6 + .8 * eP)
        st = np.maximum(start + rng.exponential(30, nP).astype(np.int64), launch + rng.exponential(20, nP).astype(np.int64) if launch else 0)
        has &= st < alive_end
        n = np.where(has, (alive_end - st) // 30 + 1, 0)
        ix, j = expand(n)
        sd = st[ix] + j * 30
        tx.append(pd.DataFrame({"customer_id": cust[P][ix].astype(np.int32), "sub": ix + 1, "product_id": pid, "ts": DS[sd] + conv_secs[ix],
                                "type": "addon", "amount": np.round(price * REG_PI[regP[ix]], 2), "cogs_pct": COGS[pid - 1]}))
    txn = pd.concat(tx, ignore_index=True); del tx
    txn = txn[DS[0] <= txn.ts].copy(); txn["day"] = ((txn.ts - DS[0]) // 86400).astype(int); txn = txn[txn.day < ND]
    txn["cogs"] = np.round(txn.amount * txn.cogs_pct * rng.uniform(.9, 1.1, len(txn)), 2)
    reg_t = regP[txn["sub"].values - 1]
    fail = (np.isin(reg_t, [DE, FR])) & (txn.day.values >= A4[0]) & (txn.day.values <= A4[1]) & (rng.random(len(txn)) < .85)
    status = np.where(fail, "failed", np.where(rng.random(len(txn)) < .012, "refunded", "succeeded"))
    txn_df = pd.DataFrame({"transaction_id": np.arange(1, len(txn) + 1), "customer_id": txn.customer_id.values,
                           "subscription_id": txn["sub"].values, "product_id": txn.product_id.astype(np.int16).values,
                           "txn_ts": txn.ts.values.astype("datetime64[s]"), "txn_type": txn.type.values,
                           "amount_usd": txn.amount.values, "cogs_usd": txn.cogs.values, "status": status})
    txn_df = txn_df.sort_values("txn_ts").reset_index(drop=True); txn_df["transaction_id"] = np.arange(1, len(txn_df) + 1)
    first_amt = pd.Series(1.0 * (np.where(annP, 12, 1) * mrr[P]), index=cust[P])

    # ---------------- support tickets ----------------
    free_dorm = np.minimum(ND - 1, c_day + rng.exponential(25 + 200 * e ** 2 * np.where(act, 1, .3)).astype(np.int64))
    life_end = np.where(paid, life_end, free_dorm)
    tc = np.repeat(np.arange(nC), tick_n); span = np.maximum(life_end[tc] - c_day[tc], 0)
    td = c_day[tc] + (rng.random(len(tc)) * (span + 1)).astype(np.int64)
    end_all = np.full(nC, -1, np.int64); end_all[P] = end_d
    near = (end_all[tc] >= 0) & (rng.random(len(tc)) < .4); td = np.where(near, np.maximum(end_all[tc] - rng.integers(0, 30, len(tc)), c_day[tc]), td)
    cat = rng.choice(["bug", "how_to", "billing", "outage", "feature_request", "account"], len(tc), p=[.28, .25, .15, .07, .15, .10])
    # A4 billing tickets from failed charges
    fl = txn_df[txn_df.status == "failed"].customer_id.values; fl = fl[rng.random(len(fl)) < .4]
    fd = d_idx("2025-11-12") + rng.integers(0, 4, len(fl))
    tcust = np.concatenate([cust[tc], fl]); tday = np.concatenate([td, fd]); tcat = np.concatenate([cat, np.full(len(fl), "billing")])
    tts = DS[np.minimum(tday, ND - 1)] + rng.integers(8 * 3600, 20 * 3600, len(tcust))
    resh = rng.lognormal(np.log(10), .9, len(tcust)) * 3600
    ee = np.concatenate([e[tc], e[fl - 1]])
    tick = pd.DataFrame({"ticket_id": np.arange(1, len(tcust) + 1), "customer_id": tcust.astype(np.int32), "created_ts": tts.astype("datetime64[s]"),
                         "resolved_ts": (tts + resh.astype(np.int64)).astype("datetime64[s]"), "category": tcat,
                         "priority": rng.choice(["low", "medium", "high"], len(tcust), p=[.5, .35, .15]),
                         "csat": pd.array(np.where(rng.random(len(tcust)) < .5, pd.NA, np.clip(np.round(3.2 + 2.0 * (ee - .5) - np.log1p(resh / 3600) * .25 + rng.normal(0, .8, len(tcust))), 1, 5)), dtype="Int16")})
    tick.loc[rng.random(len(tick)) < .04, "resolved_ts"] = pd.NaT
    W(tick, "support_tickets")

    # ---------------- product / onboarding / conversion sessions ----------------
    lam = np.where(paid, 9.0 * (1 + .3 * plan), 4.5) * (.3 + 1.4 * e) * np.where(act | paid, 1, .35)
    L = life_end - c_day + 1
    nS = rng.poisson(lam * L / 30 / acc.mean())
    sc_ = np.repeat(np.arange(nC), nS); sday = c_day[sc_] + (rng.random(len(sc_)) * L[sc_]).astype(np.int64)
    ok = rng.random(len(sc_)) < acc[np.minimum(sday, ND - 1)]; sc_, sday = sc_[ok], sday[ok]
    s_ts = DS[sday] + (np.clip(rng.normal(14, 4, len(sc_)), 0, 23.4) * 3600).astype(np.int64) + rng.integers(0, 600, len(sc_))
    ob_c = np.flatnonzero(act); ob_ts = c_ts[ob_c] + rng.integers(300, 6 * 86400, len(ob_c))
    late_c = np.flatnonzero(~act & (rng.random(nC) < .15)); late_ts = c_ts[late_c] + rng.integers(8 * 86400, 60 * 86400, len(late_c))
    ob_c = np.concatenate([ob_c, late_c]); ob_ts = np.concatenate([ob_ts, late_ts]); okb = ob_ts < DS[-1] + 86400; ob_c, ob_ts = ob_c[okb], ob_ts[okb]
    cv_c = P; cv_ts = DS[start] + conv_secs
    all_c = np.concatenate([sc_, ob_c, cv_c]); all_ts = np.concatenate([s_ts, ob_ts, cv_ts])
    all_type = np.concatenate([np.zeros(len(sc_), np.int8), np.ones(len(ob_c), np.int8), np.full(len(cv_c), 2, np.int8)])
    M = len(all_c); sid = N + 1 + np.arange(M, dtype=np.int64)
    sdev = np.where(rng.random(M) < .85, c_dev[all_c], rng.integers(0, 3, M)).astype(np.int8)
    sdur = np.clip(rng.lognormal(np.log(600), .8, M) * np.where(sdev == 1, .55, 1) * (.7 + .6 * e[all_c]), 5, 86400).astype(np.int32)
    TYPES = ["product", "onboarding", "conversion"]
    sess = pd.DataFrame({"session_id": sid, "visitor_id": 1_000_000 + all_c.astype(np.int64), "customer_id": cust[all_c].astype(np.int32),
                         "session_ts": all_ts.astype("datetime64[s]"), "session_type": pd.Categorical.from_codes(all_type, TYPES),
                         "duration_sec": sdur, "device": pd.Categorical.from_codes(sdev, DEV), "channel": None, "campaign_id": pd.array([pd.NA] * M, dtype="Int32"),
                         "region_id": (c_reg[all_c] + 1).astype(np.int16)})

    # ---------------- events ----------------
    EN = ["project_created", "invite_sent", "feature_used", "upgrade_viewed", "checkout_started"]
    CW = np.cumsum(adopt * F_W[None, :] + np.array([1] + [0] * 7)[None, :], axis=1).astype(np.float32)
    ev = []; eid0 = 1
    free_before = lambda c, tsx: (~paid[c]) | (tsx < DS[np.minimum(c_day[c] + lag[c], ND - 1)])
    for lo in range(0, np.sum(all_type == 0), 1_000_000):
        pi = np.flatnonzero(all_type == 0)[lo:lo + 1_000_000]
        k = 1 + rng.poisson(1.3, len(pi)); ix = np.repeat(pi, k)
        cc = all_c[ix]; tsx = all_ts[ix] + (rng.random(len(ix)) * sdur[ix] * .9).astype(np.int64)
        uu = rng.random(len(ix)) * CW[cc, -1]; f = (uu[:, None] > CW[cc]).sum(1).clip(0, 7)
        f = np.where(ad_day[cc, f] > ((tsx - DS[0]) // 86400), 0, f)
        up = (rng.random(len(ix)) < .04) & free_before(cc, tsx)
        nm = np.where(up, 3, 2); fn = np.where(up, -1, f)
        ev.append(pd.DataFrame({"session_id": sid[ix], "customer_id": cust[cc].astype(np.int32), "ts": tsx, "nm": nm.astype(np.int8), "fn": fn.astype(np.int8)}))
    oi = np.flatnonzero(all_type == 1)
    ev.append(pd.DataFrame({"session_id": sid[oi], "customer_id": cust[all_c[oi]].astype(np.int32), "ts": all_ts[oi] + 30, "nm": np.zeros(len(oi), np.int8), "fn": np.full(len(oi), -1, np.int8)}))
    oi2 = oi[rng.random(len(oi)) < .6]
    ev.append(pd.DataFrame({"session_id": sid[oi2], "customer_id": cust[all_c[oi2]].astype(np.int32), "ts": all_ts[oi2] + 120, "nm": np.ones(len(oi2), np.int8), "fn": np.full(len(oi2), -1, np.int8)}))
    vi = np.flatnonzero(all_type == 2)
    for nm_, off in [(3, 10), (4, 200)]:
        ev.append(pd.DataFrame({"session_id": sid[vi], "customer_id": cust[all_c[vi]].astype(np.int32), "ts": all_ts[vi] + off, "nm": np.full(len(vi), nm_, np.int8), "fn": np.full(len(vi), -1, np.int8)}))
    ev = pd.concat(ev, ignore_index=True).sort_values("ts", kind="stable").reset_index(drop=True)
    events = pd.DataFrame({"event_id": np.arange(1, len(ev) + 1, dtype=np.int64), "session_id": ev.session_id, "customer_id": ev.customer_id,
                           "event_ts": ev.ts.values.astype("datetime64[s]"), "event_name": pd.Categorical.from_codes(ev.nm.values, EN),
                           "feature_name": pd.Categorical.from_codes(ev.fn.values, FEATS)})
    del ev

    # ---------------- experiments tables ----------------
    exps = pd.DataFrame([(a, b, c, d, pd.Timestamp(s).date(), pd.Timestamp(e_).date(), tr, .5) for (a, b, c, d, s, e_, tr, _, _) in EXPS],
                        columns=["experiment_id", "experiment_name", "hypothesis", "primary_metric", "start_date", "end_date", "traffic_pct", "planned_split"])
    paid30 = paid & (lag <= 30); fa = pd.Series(mrr * np.where(annual, 12, 1), index=np.arange(nC)).where(paid30, 0.0)
    xe = []
    for (eid, nm, hy, met, *_r) in EXPS:
        idx, tre = enrolled[eid]; tr_ = tre[idx]
        d = pd.DataFrame({"experiment_id": eid, "customer_id": cust[idx].astype(np.int32), "variant": np.where(tr_, "treatment", "control"),
                          "assigned_ts": c_ts[idx].astype("datetime64[s]"), "converted": (act if met == "activation_7d" else paid30)[idx],
                          "revenue_30d_usd": fa.values[idx].round(2)})
        if eid == 5: d = d.drop(d[(d.variant == "treatment")].sample(frac=.12, random_state=seed).index)
        xe.append(d)
    xe = pd.concat(xe, ignore_index=True)

    # ---------------- customers table ----------------
    camp_out = nullable(c_camp, c_camp >= 0)
    customers = pd.DataFrame({"customer_id": cust.astype(np.int32), "signup_date": DAYS[c_day].date, "signup_ts": c_ts.astype("datetime64[s]"),
                              "region_id": (c_reg + 1).astype(np.int16), "segment": pd.Categorical.from_codes(seg, SEG),
                              "acquisition_channel": pd.Categorical.from_codes(c_ch, CH), "acquisition_campaign_id": camp_out,
                              "primary_device": pd.Categorical.from_codes(c_dev, DEV), "company_size": pd.array(csize, dtype="Int32")})

    # ---------------- inject raw-layer defects (logged in ground truth) ----------------
    defects = {}; dlog = []                                           # dlog: which KEYS were corrupted (row-level ground truth for the data-quality evaluation)
    def L(table, keys, defect): dlog.append(pd.DataFrame({"table": table, "key": pd.Series(keys).astype(str).values, "defect": defect}))
    def dup(df, frac, name, key):
        d = df.sample(frac=frac, random_state=seed); defects[name + "_duplicate_rows"] = len(d); L(name, d[key], name + "_duplicate"); return pd.concat([df, d], ignore_index=True)
    events = dup(events, .0005, "events", "event_id")
    o = rng.random(len(events)) < .0001; events.loc[o, "customer_id"] = (9_000_000 + rng.integers(0, 1000, o.sum())).astype(np.int32); defects["events_orphan_customer"] = int(o.sum()); L("events", events.loc[o, "event_id"], "events_orphan_customer")
    for nm_, df in (("sessions_acq", acq), ("sessions_prod", sess)):
        o = rng.random(len(df)) < .0002; df.loc[o, "duration_sec"] = (-rng.integers(1, 500, o.sum())).astype(np.int32); defects[nm_ + "_negative_duration"] = int(o.sum()); L("sessions", df.loc[o, "session_id"], "sessions_negative_duration")
        o = rng.random(len(df)) < .0001; df.loc[o, "duration_sec"] = rng.integers(90000, 400000, o.sum()).astype(np.int32); defects[nm_ + "_impossible_duration"] = int(o.sum()); L("sessions", df.loc[o, "session_id"], "sessions_impossible_duration")
        o = rng.random(len(df)) < (.02 if nm_ == "sessions_acq" else .01); df.loc[o, "device"] = None; defects[nm_ + "_null_device"] = int(o.sum()); L("sessions", df.loc[o, "session_id"], "sessions_null_device")
        df["region_id"] = df["region_id"].astype("Int16")
        o = rng.random(len(df)) < .003; df.loc[o, "region_id"] = pd.NA; defects[nm_ + "_null_region"] = int(o.sum()); L("sessions", df.loc[o, "session_id"], "sessions_null_region")
    txn_df = dup(txn_df, .001, "transactions", "transaction_id")
    o = rng.random(len(txn_df)) < .0002; txn_df.loc[o, "amount_usd"] *= -1; defects["transactions_negative_amount"] = int(o.sum()); L("transactions", txn_df.loc[o, "transaction_id"], "transactions_negative_amount")
    o = rng.random(len(txn_df)) < .0001; txn_df.loc[o, "amount_usd"] *= 100; defects["transactions_100x_outlier"] = int(o.sum()); L("transactions", txn_df.loc[o, "transaction_id"], "transactions_100x_outlier")
    o = rng.random(len(txn_df)) < .0002; txn_df.loc[o, "txn_ts"] = pd.Timestamp("1970-01-01"); defects["transactions_epoch_date"] = int(o.sum()); L("transactions", txn_df.loc[o, "transaction_id"], "transactions_epoch_date")
    o = rng.random(len(txn_df)) < .0002; txn_df.loc[o, "txn_ts"] = pd.Timestamp("2031-01-01"); defects["transactions_future_date"] = int(o.sum()); L("transactions", txn_df.loc[o, "transaction_id"], "transactions_future_date")
    customers = dup(customers, .0005, "customers", "customer_id")
    o = rng.random(len(spend)) < .005; spend.loc[o, "impressions"] = pd.NA; spend["impressions"] = spend["impressions"].astype("Int32"); defects["marketing_spend_null_impressions"] = int(o.sum()); L("marketing_spend", spend.loc[o, "campaign_id"].astype(str) + "|" + spend.loc[o, "spend_date"].astype(str), "marketing_spend_null_impressions")
    cut = pd.Timestamp("2025-07-01").date()
    W(spend[spend.spend_date < cut], "marketing_spend_2024_2025H1")                               # column: spend
    W(spend[spend.spend_date >= cut].rename(columns={"spend": "spend_usd"}), "marketing_spend_2025H2")  # schema drift
    defects["marketing_spend_schema_drift"] = "column 'spend' renamed 'spend_usd' from 2025-07-01"
    camp_f = campaigns.copy(); camp_f["daily_budget_hint"] = camp_f.campaign_id.map(avg).round(2)
    W(camp_f.drop(columns="daily_budget_hint"), "marketing_campaigns")
    pd.concat(dlog, ignore_index=True).to_parquet(os.path.join(gt, "defect_log.parquet"), index=False)
    W(customers, "customers"); W(txn_df, "transactions"); W(acq, "sessions_acq"); W(sess, "sessions_prod"); W(events, "events")
    W(exps, "experiments"); W(xe, "experiment_events")

    # ---------------- ground truth ----------------
    json.dump({
        "seed": seed, "scale": scale,
        "planted_shifts": [
            {"id": "A1", "type": "churn_spike", "kpi": ["churn", "revenue", "mrr"], "start": str(DAYS[A1[0]].date()), "end": str(DAYS[A1[1]].date()), "dims": {"country": "US", "segment": "Enterprise"}, "magnitude": "monthly churn hazard x5"},
            {"id": "A2", "type": "conversion_drop", "kpi": ["signup_conversion"], "start": str(DAYS[A2[0]].date()), "end": str(DAYS[A2[1]].date()), "dims": {"device": "mobile"}, "magnitude": "x0.55 visit->signup"},
            {"id": "A3", "type": "traffic_spike_low_quality", "kpi": ["visits", "cac", "marketing_roi", "signup_conversion"], "start": str(DAYS[A3[0]].date()), "end": str(DAYS[A3[1]].date()), "dims": {"channel": "paid_social", "campaign": "PS_Summer_Push_2025"}, "magnitude": "visits +120% vs channel base, conv x0.5, CPC x1.5"},
            {"id": "A4", "type": "payment_outage", "kpi": ["revenue"], "start": str(DAYS[A4[0]].date()), "end": str(DAYS[A4[1]].date()), "dims": {"country": ["DE", "FR"]}, "magnitude": "85% of charges fail"}],
        "expected_non_anomalies": [{"id": "S1", "type": "year_end_seasonal_dip", "start": "2024-12-20", "end": "2025-01-02", "note": "activity x0.6; a seasonality-aware detector should NOT flag it"},
                                   {"id": "S2", "type": "weekend_dip", "note": "weekend activity x0.5"}],
        "causal_structure": {"smart_search_launch": "2024-09-01", "smart_search_effect_on_churn_hazard": 0.78, "ai_summary_effect_on_churn_hazard": 1.0,
                             "confounder": "latent engagement drives both adoption and retention"},
        "experiments": [{"experiment_id": a, "name": b, "metric": d, "true_abs_effect": eff, "note": n} for (a, b, c, d, s, e_, tr, eff, n) in EXPS],
        "injected_defects": defects}, open(os.path.join(gt, "ground_truth.json"), "w"), indent=2, default=str)
    pd.DataFrame({"customer_id": cust, "engagement": e.round(4), "activated": act, "paid": paid, "paid_lag_days": lag}
                 ).to_parquet(os.path.join(gt, "latent_customers.parquet"), index=False)  # hidden truth, for evaluation only
    tot = dict(customers=nC, sessions=N + M, events=len(events), transactions=len(txn_df), subscriptions=nP, tickets=len(tick), spend_rows=len(spend), experiment_rows=len(xe))
    print(json.dumps(tot, indent=1)); print("defects:", json.dumps(defects, indent=1, default=str))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--scale", type=float, default=2.0); ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default=os.path.join(os.path.dirname(__file__), "..", "data"))
    a = ap.parse_args(); main(a.scale, a.seed, a.out)
