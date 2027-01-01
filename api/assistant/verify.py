"""
Faithfulness verifier. Given an answer text and the evidence bundle it was supposed to be grounded in, decide whether every checkable claim is supported.

Checks (each returns issues with a code):
  unknown_citation        [E#] that does not exist
  uncited_number          a sentence containing a number but no citation
  number_not_in_evidence  a number (with unit/suffix handled: 4.0M, 8.7%, $4,454,168, 2.1x, 3.2pp) that matches no evidence value within the precision it displays
  direction_mismatch      sentence cites an up/down fact but uses opposite direction words
  unsupported_causal_claim causal wording (caused / because / due to / led to / driven by ...) unless a cited item is tier T3 (quasi-causal or experiment)
  entity_not_in_evidence  a country/segment/channel/device named in the text that appears in no evidence item
"""
import re
from dataclasses import dataclass, field

CITE = re.compile(r"\[(E\d+)\]")
MONTHS = "january february march april may june july august september october november december".split()
NUM = re.compile(r"(?<![\d.])([-+]?)(\$?)(\d[\d,]*(?:\.\d+)?)(\s?(?:%|pp|x|bn|[kKMB])\b|\s?%|\s?pp\b|x\b)?")
DOWN = ("fell", "fall", "dropped", "drop", "declined", "decline", "decreased", "decrease", "lower", "down", "shrank", "dipped", "worse")
UP = ("rose", "rise", "increased", "increase", "grew", "growth", "higher", "up ", "jumped", "improved", "climbed")
CAUSAL = ("caused", "because", "due to", "led to", "resulted in", "responsible for", "driven by", "as a result of", "root cause", "triggered")
ENTITIES = {"segment": ["Consumer", "SMB", "Mid-Market", "Enterprise"], "device": ["mobile", "desktop", "tablet"],
            "channel": ["organic search", "paid search", "paid social", "referral", "email", "direct", "partnerships", "organic_search", "paid_search", "paid_social"],
            "country": ["Germany", "France", "India", "Brazil", "Japan", "Singapore", "Australia", "Canada", "United Kingdom", "United States"]}
CODES = ["US", "CA", "GB", "DE", "FR", "IN", "AU", "JP", "SG", "BR"]


@dataclass
class Report:
    ok: bool
    issues: list = field(default_factory=list)
    numbers_checked: int = 0


def _sentences(text): return [s for s in re.split(r"(?<=[.!?])\s+(?=[A-Z\[$(])", text.strip()) if s]


def _strip_literals(text, bundle):
    t = CITE.sub(" ", text)
    for lit in sorted(bundle.literals, key=len, reverse=True):
        if len(lit) >= 2 and any(ch.isdigit() for ch in lit): t = t.replace(lit, " ")           # period labels, KPI names, ids: allowed verbatim
    t = re.sub(r"\b\d{4}-\d{2}-\d{2}\b", " ", t); t = re.sub(r"\b\d{4}-\d{2}\b", " ", t)
    t = re.sub(r"\b(?:%s)\s+\d{4}\b" % "|".join(m.capitalize() for m in MONTHS), " ", t)
    t = re.sub(r"\b(?:%s)\s+\d{1,2}\b" % "|".join(m.capitalize() for m in MONTHS), " ", t)
    return t


def _mask(text, bundle):
    """Verbatim quotes of system-authored evidence text (KPI definitions, period labels, driver strings) are trusted: replace them with a neutral token
    BEFORE sentence splitting so multi-sentence quotes are not cut in half."""
    text = CITE.sub(lambda m: "\u27e6c" + m.group(1)[1:] + "\u27e7", text)                  # protect [E#] citations from literal masking (placeholder shares no text with evidence literals)
    for lit in sorted(bundle.literals, key=len, reverse=True):
        if len(lit) >= 12 or (len(lit) >= 2 and any(ch.isdigit() for ch in lit)): text = text.replace(lit, "<<quoted>>")
    return re.sub("\u27e6c(\\d+)\u27e7", r"[E\1]", text)


def _candidates(bundle):
    c = []
    for eid, name, v, unit in bundle.all_numbers():
        forms = {abs(v)}
        if unit == "ratio": forms.add(abs(v) * 100)
        if unit in ("usd", "count"): forms |= {abs(v) / 1e3, abs(v) / 1e6, abs(v) / 1e9}
        c.append((eid, forms, unit))
    return c


def verify(answer: str, bundle) -> Report:
    issues = []; checked = 0; cands = _candidates(bundle)
    for sent in _sentences(_mask(answer, bundle)):
        cites = CITE.findall(sent)
        for c in cites:
            if c not in bundle.ids(): issues.append(dict(code="unknown_citation", sentence=sent, detail=c))
        body = _strip_literals(sent, bundle); sent_has_number = False
        for m in NUM.finditer(body):
            sign, cur, digits, suf = m.groups(); suf = (suf or "").strip(); raw = digits.replace(",", "")
            if raw.isdigit() and len(raw) == 4 and 1990 <= int(raw) <= 2100 and not cur and not suf: continue        # a bare year
            sent_has_number = True; checked += 1; d = len(raw.split(".")[1]) if "." in raw else 0; x = float(raw)
            mult = {"k": 1e3, "K": 1e3, "M": 1e6, "B": 1e9, "bn": 1e9}.get(suf, 1.0); unit_pct = suf in ("%",); scaled = x * mult; tol = 0.55 * 10 ** (-d) * mult + 1e-9                  # half a unit of the last digit, plus 10% slack for re-rounding
            ok = False
            scope = [c for c in cands if c[0] in cites] if cites else cands                # a number must come from an item cited in ITS sentence
            for eid, forms, unit in scope:
                for f in forms:
                    if abs(f - scaled) <= tol or (unit_pct and abs(f - x) <= tol): ok = True; break
                if ok: break
            if not ok: issues.append(dict(code="number_not_in_evidence", sentence=sent, detail=m.group(0).strip()))
        if sent_has_number and not cites: issues.append(dict(code="uncited_number", sentence=sent, detail=""))
        low = " " + sent.lower() + " "
        dirs = {(bundle.get(c).text.get("direction") if bundle.get(c) else None) for c in cites}; dirs.discard(None)
        if dirs:
            says_down = any(re.search(r"\b" + w.strip() + r"\b", low) for w in DOWN); says_up = any(re.search(r"\b" + w.strip() + r"\b", low) for w in UP)
            if ("up" in dirs and "down" not in dirs and says_down and not says_up) or ("down" in dirs and "up" not in dirs and says_up and not says_down):
                issues.append(dict(code="direction_mismatch", sentence=sent, detail=",".join(sorted(dirs))))
        if any(w in low for w in CAUSAL):
            ok_c = False
            for c in cites:
                e = bundle.get(c)
                if not e or e.text.get("tier") not in ("T3", "experiment"): continue
                subject = {t.lower() for k in ("slice", "name", "experiment", "metric") for t in re.split(r"[^A-Za-z0-9]+", e.text.get(k, "")) if len(t) >= 3}
                if any(t in low for t in subject): ok_c = True
            if not ok_c: issues.append(dict(code="unsupported_causal_claim", sentence=sent, detail=[w for w in CAUSAL if w in low][0]))
        evid_text = " ".join(" ".join(e.text.values()) for e in bundle.items if e.id in cites or not cites) + " " + " ".join(bundle.literals)
        for kind, names in ENTITIES.items():
            for n in names:
                if re.search(r"\b" + re.escape(n) + r"\b", sent, flags=re.I) and not re.search(r"\b" + re.escape(n.replace("_", " ")) + r"\b", evid_text.replace("_", " "), flags=re.I):
                    issues.append(dict(code="entity_not_in_evidence", sentence=sent, detail=n))
        for n in CODES:
            if re.search(r"(?<![A-Za-z])" + n + r"(?![A-Za-z])", sent) and not re.search(r"(?<![A-Za-z])" + n + r"(?![A-Za-z])", evid_text):
                issues.append(dict(code="entity_not_in_evidence", sentence=sent, detail=n))
    return Report(ok=not issues, issues=issues, numbers_checked=checked)
