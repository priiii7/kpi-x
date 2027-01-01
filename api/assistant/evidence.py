"""Evidence bundle: the ONLY source of facts the assistant may state. Every number the answer mentions must come from here."""
from dataclasses import dataclass, field
import json

# units: usd | ratio (0-1 fraction, may be displayed as %) | pct (already a percent number) | pp | count | x | seconds | p | plain
@dataclass
class Evidence:
    id: str
    kind: str                                   # metric_change | contribution | concentration | kpi_value | ranking | forecast | experiment | anomaly | context | assumption | definition | health | note
    nums: dict = field(default_factory=dict)    # name -> (value, unit)
    text: dict = field(default_factory=dict)    # name -> string (labels, slice names, tiers, directions)
    source: str = ""                            # tool / artifact that produced it

    def public(self):
        return dict(id=self.id, kind=self.kind, numbers={k: dict(value=(None if v[0] != v[0] else v[0]), unit=v[1]) for k, v in self.nums.items()}, text=self.text, source=self.source)


class Bundle:
    def __init__(self): self.items = []; self.literals = set()

    def add(self, kind, nums=None, text=None, source=""):
        ev = Evidence(f"E{len(self.items) + 1}", kind, {k: (float(v[0]), v[1]) for k, v in (nums or {}).items() if v[0] is not None}, {k: str(v) for k, v in (text or {}).items() if v is not None}, source)
        self.items.append(ev)
        for v in ev.text.values(): self.literals.add(v)
        return ev.id

    def get(self, eid): return next((e for e in self.items if e.id == eid), None)
    def ids(self): return {e.id for e in self.items}
    def all_numbers(self): return [(e.id, k, v[0], v[1]) for e in self.items for k, v in e.nums.items()]
    def json(self): return json.dumps([e.public() for e in self.items], default=str)
