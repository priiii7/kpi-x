"""Request / response schemas (Pydantic v2). The OpenAPI document is generated from these: docs/openapi.json."""
from typing import Optional, Literal
from pydantic import BaseModel, Field, field_validator, model_validator


class KPISummary(BaseModel):
    name: str; display_name: str; category: Literal["headline", "component"]; unit: str; grains: list[str]; dimensions: list[str]
    direction: str; health_status: Optional[str] = None; health_score: Optional[float] = None


class HealthInfo(BaseModel):
    status: str; score: float; month: str; main_drivers: str; explanation: str


class KPIDetail(BaseModel):
    name: str; display_name: str; business_meaning: str; formula: str; unit: str; grain: str; dimensions: list[str]
    interpretation: str; caveats: str; direction: str
    latest_period: str; latest_value: float; previous_value: Optional[float]; yoy_value: Optional[float]
    health: Optional[HealthInfo]; sql: str = Field(description="engine-generated SQL for the total series (validated, read-only)")


class TrendPoint(BaseModel):
    period_start: str; value: Optional[float]; numerator: Optional[float]; denominator: Optional[float]


class TrendResponse(BaseModel):
    kpi: str; grain: str; slice: Optional[str]; n_points: int; points: list[TrendPoint]; sql: str


class AnomalyEvent(BaseModel):
    start: str; end: str; expected: float; actual: float; deviation_pct: float; severity: Literal["Warning", "Critical"]; peak_score: float


class AnomalyResponse(BaseModel):
    kpi: str; slice: Optional[str]; policy: str; thresholds: dict; events: list[AnomalyEvent]


class RCASlice(BaseModel):
    slice: str; contribution: float; contribution_rel_pct: float; share_of_change: Optional[float]; rate_effect: Optional[float]; mix_effect: Optional[float]; base_value: float; cur_value: float


class RCADimension(BaseModel):
    dimension: str; concentration: float; null_q95: float; p_empirical: Optional[float]; concentrated: Optional[bool]; top: list[RCASlice]


class RCAResponse(BaseModel):
    kpi: str; grain: str; base: list[str]; cur: list[str]; total: dict; dimensions: list[RCADimension]; evidence: Optional[dict] = None
    tiers: dict = Field(description="what each evidence tier does and does not establish")


class ForecastPoint(BaseModel):
    date: str; forecast: float; lo80: float; hi80: float


class ForecastResponse(BaseModel):
    metric: str; model: str; horizon_days: int; total: float; mean_daily: float; points: list[ForecastPoint]; validation: dict; caveats: list[str]


class ExperimentSummary(BaseModel):
    experiment_id: int; name: str; metric: str; n_control: int; n_treatment: int; rate_control: float; rate_treatment: float
    abs_lift: float; ci_low: float; ci_high: float; p_value: float; srm_flag: bool; decision: str; reason: str


class AnalyzeRequest(BaseModel):
    control_conversions: int = Field(ge=0); control_users: int = Field(gt=0); treatment_conversions: int = Field(ge=0); treatment_users: int = Field(gt=0)
    alpha: float = Field(0.05, gt=0, lt=0.5); power: float = Field(0.8, gt=0.5, lt=1); planned_split: float = Field(0.5, gt=0, lt=1)
    practical_threshold: Optional[float] = Field(None, gt=0, lt=1, description="smallest absolute lift worth shipping (e.g. 0.01 = 1pp); required for a ship recommendation")

    @model_validator(mode="after")
    def _counts(self):
        if self.control_conversions > self.control_users or self.treatment_conversions > self.treatment_users: raise ValueError("conversions cannot exceed users")
        return self


class AnalyzeResponse(BaseModel):
    analysis: dict; decision: Optional[str]; reason: Optional[str]; notes: list[str]


class SegmentsResponse(BaseModel):
    snapshot: str; k: int; segments: list[dict]; high_risk_overlay: dict; caveats: list[str]


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=500); use_llm: bool = Field(False, description="rewrite the verified draft with an LLM (needs ANTHROPIC_API_KEY); output is re-verified")

    @field_validator("question")
    @classmethod
    def _strip(cls, v): return v.strip()


class AskResponse(BaseModel):
    question: str; intent: str; answer: str; mode: Literal["template", "llm_verified", "template_fallback", "clarification", "refusal", "error"]
    as_of: str; parsed: dict; assumptions: list[str]; sources: list[str]; evidence: list[dict]; sql: list[str]; verification: Optional[dict]; clarification: Optional[dict]; llm: dict; elapsed_s: Optional[float] = None
