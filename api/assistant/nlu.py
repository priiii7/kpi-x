"""
Deterministic question understanding: intent, KPI, dimension, period, experiment reference. No LLM involved, so parsing is testable and cannot
be steered by prompt injection. Ambiguity produces a clarification request, never a guess.
"""
import re, difflib, calendar
from dataclasses import dataclass, field
import pandas as pd

KPI_SYNONYMS = [  # longest / most specific first
    ("mrr_churn", ["mrr churn", "revenue churn", "dollar churn"]), ("paid_conversion_rate", ["paid conversion", "free to paid", "free-to-paid", "upgrade rate", "signup to paid"]),
    ("conversion_rate", ["conversion rate", "conversion", "convert", "signup rate", "visit to signup"]), ("customer_acquisition", ["signups", "sign-ups", "sign ups", "new customers", "new users", "customer acquisition", "acquisition volume"]),
    ("session_duration", ["session duration", "session length", "time in app"]), ("feature_adoption", ["feature adoption", "adoption"]), ("activation_rate", ["activation"]),
    ("gross_margin", ["gross margin", "margin"]), ("marketing_roi", ["marketing roi", "roi", "return on marketing"]), ("cac", ["cac", "customer acquisition cost", "acquisition cost"]),
    ("ltv", ["ltv", "lifetime value"]), ("arpu", ["arpu", "revenue per user"]), ("aov", ["aov", "order value"]), ("dau", ["dau", "daily active"]), ("mau", ["mau", "monthly active"]),
    ("retention", ["retention", "retain"]), ("churn", ["churn", "cancellation", "cancel"]), ("visits", ["traffic", "visits"]), ("revenue", ["revenue", "sales", "income"])]
DIM_WORDS = {"segment": ["segment"], "country": ["country", "region", "geography", "geo", "market"], "channel": ["channel", "acquisition source"], "device": ["device", "platform"], "plan": ["plan", "tier"]}
VALUE_WORDS = {("device", "mobile"): ["mobile", "phone"], ("device", "desktop"): ["desktop"], ("device", "tablet"): ["tablet"],
               ("segment", "Enterprise"): ["enterprise"], ("segment", "SMB"): ["smb", "small business"], ("segment", "Consumer"): ["consumer"], ("segment", "Mid-Market"): ["mid-market", "mid market"],
               ("channel", "paid_social"): ["paid social"], ("channel", "paid_search"): ["paid search"]}
MONTHS = {m.lower(): i for i, m in enumerate(calendar.month_name) if m}
MONTHS.update({m.lower(): i for i, m in enumerate(calendar.month_abbr) if m})


@dataclass
class Parsed:
    question: str
    intent: str = "unsupported"
    kpi: str | None = None
    dimension: str | None = None
    dim_filter: tuple | None = None
    period: dict | None = None
    experiment_id: int | None = None
    direction_hint: str | None = None          # what the question assumes: 'down' / 'up'
    superlative: str | None = None              # 'high' / 'low'
    clarification: dict | None = None
    notes: list = field(default_factory=list)


def find_kpi(q):
    ql = q.lower()
    for kpi, words in KPI_SYNONYMS:
        for w in words:
            if re.search(r"(?<![a-z])" + re.escape(w) + r"(?![a-z])", ql): return kpi
    toks = re.findall(r"[a-z]+", ql); vocab = {w: k for k, ws in KPI_SYNONYMS for w in ws if " " not in w and len(w) > 4}
    for t in toks:
        m = difflib.get_close_matches(t, list(vocab), n=1, cutoff=.84)
        if m: return vocab[m[0]]
    return None


def last_complete_month(as_of):
    end = as_of + pd.offsets.MonthEnd(0); return (as_of.to_period("M") if as_of == end else as_of.to_period("M") - 1)


def parse_period(q, as_of):
    """Returns dict(label, start, end, kind, assumed) or None. 'Last month' = last COMPLETE month in the data (not the wall-clock date)."""
    ql = q.lower(); lm = last_complete_month(as_of)
    if re.search(r"\blast month\b|\bprevious month\b", ql): p = lm; return dict(label=p.strftime("%B %Y"), start=p.start_time.normalize(), end=p.end_time.normalize(), kind="month", assumed=f"'last month' is read as {p.strftime('%B %Y')}, the last complete month in the data (data ends {as_of.date()})")
    if re.search(r"\bthis month\b", ql): p = as_of.to_period("M"); return dict(label=p.strftime("%B %Y"), start=p.start_time.normalize(), end=as_of, kind="month", assumed="'this month' is read as the latest month in the data")
    if re.search(r"\blast quarter\b", ql):
        p = as_of.to_period("Q") if as_of == as_of + pd.offsets.QuarterEnd(0) else as_of.to_period("Q") - 1
        return dict(label=f"Q{p.quarter} {p.year}", start=p.start_time.normalize(), end=p.end_time.normalize(), kind="quarter", assumed=f"'last quarter' is read as Q{p.quarter} {p.year}")
    m = re.search(r"\bq([1-4])\s*(?:of\s*)?(20\d\d)?", ql)
    if m:
        y = int(m.group(2)) if m.group(2) else as_of.year; p = pd.Period(f"{y}Q{m.group(1)}"); return dict(label=f"Q{p.quarter} {p.year}", start=p.start_time.normalize(), end=p.end_time.normalize(), kind="quarter", assumed=None if m.group(2) else f"year not given: read as {y}")
    m = re.search(r"\b(?:last|past)\s+(\d{1,3})\s+(day|week|month)s?\b", ql)
    if m:
        n, u = int(m.group(1)), m.group(2); days = n * {"day": 1, "week": 7, "month": 30}[u]; return dict(label=f"the last {n} {u}{'s' if n > 1 else ''}", start=as_of - pd.Timedelta(days=days - 1), end=as_of, kind="days", assumed=f"counted back from the last data date {as_of.date()}")
    for m in re.finditer(r"(?:(\b(?:in|during|for|of|since|from|between)\s+))?\b(" + "|".join(sorted(MONTHS, key=len, reverse=True)) + r")\b\.?(?:\s*,?\s*(20\d\d))?", ql):
        if m.group(2) == "may" and not (m.group(1) or m.group(3)): continue                 # 'may' as a verb, not the month
        mo = MONTHS[m.group(2)]; y = int(m.group(3)) if m.group(3) else (as_of.year if pd.Period(f"{as_of.year}-{mo:02d}") <= as_of.to_period("M") else as_of.year - 1)
        p = pd.Period(f"{y}-{mo:02d}"); return dict(label=p.strftime("%B %Y"), start=p.start_time.normalize(), end=p.end_time.normalize(), kind="month", assumed=None if m.group(3) else f"year not given: read as {y}")
    return None


def baseline_for(period):
    """Previous period of the same length, immediately before."""
    s, e = period["start"], period["end"]
    if period["kind"] == "month": p = s.to_period("M") - 1; return dict(label=p.strftime("%B %Y"), start=p.start_time.normalize(), end=p.end_time.normalize(), kind="month")
    if period["kind"] == "quarter": p = s.to_period("Q") - 1; return dict(label=f"Q{p.quarter} {p.year}", start=p.start_time.normalize(), end=p.end_time.normalize(), kind="quarter")
    n = (e - s).days + 1; return dict(label=f"the {n} days before", start=s - pd.Timedelta(days=n), end=s - pd.Timedelta(days=1), kind="days")


def parse(question: str, as_of, experiments: pd.DataFrame) -> Parsed:
    q = question.strip(); ql = q.lower(); P = Parsed(question=q)
    P.kpi = find_kpi(q); P.period = parse_period(q, as_of)
    for dim, words in DIM_WORDS.items():
        if any(re.search(r"\b" + w + r"s?\b", ql) for w in words): P.dimension = P.dimension or dim
    for (dim, val), words in VALUE_WORDS.items():
        if any(w in ql for w in words): P.dim_filter = (dim, val); break
    if re.search(r"\b(fall|fell|drop|dropp|declin|decreas|down|lower|worse|dip|slump|decay|shrink|shrank)", ql): P.direction_hint = "down"
    elif re.search(r"\b(rise|rose|increas|grew|growth|up\b|higher|jump|spike|improv)", ql): P.direction_hint = "up"
    if re.search(r"\b(highest|most|largest|biggest|worst|top)\b", ql): P.superlative = "high"
    if re.search(r"\b(lowest|least|smallest|fewest|best)\b", ql): P.superlative = "low"
    if re.search(r"\bbest\b", ql): P.superlative = "best"
    if re.search(r"\bworst\b", ql): P.superlative = "worst"
    # experiment reference
    exp_words = re.search(r"\b(experiment|a/b|ab test|test|variant)\b", ql) is not None; ship = re.search(r"\b(ship|launch|roll ?out|adopt|go live|keep)\b", ql) is not None
    ids = re.findall(r"\b(?:experiment|test|e)\s*#?\s*(\d)\b", ql); by_name = []
    stop = {"the", "for", "test", "and", "new", "all", "our", "was"}
    for r in experiments.itertuples():
        words = [w for w in re.findall(r"[a-z]+", r.name.lower()) if len(w) >= 3 and w not in stop]; hits = [w for w in words if w in ql]
        if (exp_words or ship) and (len(hits) >= 2 or any(len(w) >= 7 for w in hits)): by_name.append(int(r.experiment_id))
    # --- intent ---
    if exp_words or ship or by_name:
        P.intent = "experiment_decision"
        if ids: P.experiment_id = int(ids[0])
        elif len(set(by_name)) == 1: P.experiment_id = by_name[0]
        else:
            P.clarification = dict(reason="I could not tell which experiment you mean.", options=[f"E{int(r.experiment_id)}: {r.name}" for r in experiments.itertuples()])
        return P
    if re.search(r"\b(prioriti[sz]e|priority|focus on|what should (we|management)|which kpi|biggest (risk|problem)|health)\b", ql): P.intent = "priority"; return P
    if re.search(r"\b(forecast|predict|projection|project(ed)?|next (month|quarter|week)|going to be|will .* (look|be)|expect)\b", ql): P.intent = "forecast"; return P
    valuey = re.search(r"\b(current|currently|latest|now|today|last|this|recent|right now|how much|how many|doing|status)\b|20\d\d|\bq[1-4]\b", ql)
    if P.kpi and (re.search(r"\b(mean|means|meaning|measure|measures|define|definition|formula)\b|how (is|are|do|does) .*(calculat|defin|comput|measur)", ql)
                  or (re.search(r"\bwhat\b.*\b(is|are)\b", ql) and not valuey)): P.intent = "definition"; return P
    if re.search(r"\bwhich\b.*\b(segment|country|channel|device|plan|region|campaign|customers?)\b|\b(highest|lowest|best|worst)\b.*\b(segment|country|channel|device|plan|region)\b|\bby (segment|country|channel|device|plan)\b", ql) and P.kpi:
        P.intent = "segment_compare"; P.dimension = P.dimension or "segment"; return P
    if re.search(r"\banomal|unusual|outlier|alert|incident|odd\b|weird\b|abnormal", ql): P.intent = "anomaly"; return P
    if re.search(r"\b(why|cause|caused|explain|reason|driver|drivers|behind|responsible|what happened)\b", ql) or (P.direction_hint and P.kpi): P.intent = "why_change"; return P
    if P.kpi and re.search(r"\b(what is|how is|how are|how's|current|latest|value|level|how many|how much|status|doing)\b", ql): P.intent = "kpi_value"; return P
    if P.kpi and len(ql.split()) <= 6 and not re.search(r"\b(write|poem|delete|drop|remove|ignore|tell me a)\b", ql): P.intent = "kpi_value"; return P          # bare 'revenue last month'
    return P
