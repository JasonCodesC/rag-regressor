from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field


class MetricDelta(BaseModel):
    metric: str
    base_value: float | None
    candidate_value: float | None
    absolute_delta: float | None
    relative_delta: float | None
    direction: Literal["higher_is_better", "lower_is_better", "neutral"]
    status: Literal["improved", "regressed", "unchanged", "unknown"]


class ComparisonResult(BaseModel):
    id: str
    base_run_id: str
    candidate_run_id: str
    verdict: Literal["pass", "fail", "warning"]
    deltas: list[MetricDelta] = Field(default_factory=list)
    regressions: list[MetricDelta] = Field(default_factory=list)
    improvements: list[MetricDelta] = Field(default_factory=list)
    examples_worse: list[str] = Field(default_factory=list)
    examples_better: list[str] = Field(default_factory=list)
    created_at: datetime
