from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field

from ragguard.schemas.documents import RetrievedChunk

RunStatus = Literal["pending", "running", "succeeded", "failed"]


class Run(BaseModel):
    id: str
    name: str
    config_hash: str
    dataset_hash: str
    status: RunStatus
    started_at: datetime
    finished_at: datetime | None = None
    git_commit: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class ExampleResult(BaseModel):
    run_id: str
    example_id: str
    question: str
    expected_answer: str | None
    generated_answer: str
    retrieved_chunks: list[RetrievedChunk] = Field(default_factory=list)
    metrics: dict[str, float | int | bool | str | None] = Field(default_factory=dict)
    failure_bucket: str | None = None
    latency_ms: int
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    estimated_cost_usd: float | None = None
    error: str | None = None
