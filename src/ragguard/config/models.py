from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class DatasetConfig(StrictModel):
    path: Path


class DocumentsConfig(StrictModel):
    path: Path
    include: list[str] = Field(default_factory=lambda: ["*.md", "*.txt"])
    exclude: list[str] = Field(default_factory=list)


class ChunkingConfig(StrictModel):
    strategy: Literal["recursive_text"] = "recursive_text"
    chunk_size: int = Field(gt=0)
    chunk_overlap: int = Field(ge=0)

    @model_validator(mode="after")
    def validate_overlap(self) -> "ChunkingConfig":
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("chunk_overlap must be smaller than chunk_size")
        return self


class EmbeddingConfig(StrictModel):
    provider: Literal["fake", "openai"] = "fake"
    model: str
    dimensions: int = Field(gt=0)
    base_url: str | None = None


class VectorStoreConfig(StrictModel):
    provider: Literal["numpy", "faiss"] = "numpy"
    persist_path: Path | None = None


class RetrieverConfig(StrictModel):
    top_k: int = Field(gt=0)
    score_threshold: float | None = None


class RerankerConfig(StrictModel):
    provider: Literal["none"] = "none"


class GeneratorConfig(StrictModel):
    provider: Literal["fake", "openai_compatible"] = "fake"
    model: str
    temperature: float = Field(default=0.0, ge=0.0)
    max_tokens: int = Field(default=512, gt=0)
    system_prompt: str
    base_url: str | None = None


class JudgeConfig(StrictModel):
    provider: Literal["heuristic", "llm"] = "heuristic"
    model: str = "heuristic"
    enabled: bool = True


class MetricsConfig(StrictModel):
    retrieval: list[str] = Field(default_factory=list)
    answer: list[str] = Field(default_factory=list)
    system: list[str] = Field(default_factory=list)


class ThresholdsConfig(StrictModel):
    retrieval_recall_at_5_min: float = Field(default=0.0, ge=0.0, le=1.0)
    answer_contains_expected_min: float = Field(default=0.0, ge=0.0, le=1.0)
    faithfulness_min: float = Field(default=0.0, ge=0.0, le=1.0)
    latency_p95_ms_max: float = Field(default=float("inf"), gt=0.0)
    cost_usd_max: float = Field(default=float("inf"), ge=0.0)


class RegressionPolicyConfig(StrictModel):
    max_relative_cost_increase: float = Field(default=0.25, ge=0.0)
    max_latency_p95_increase: float = Field(default=0.30, ge=0.0)
    min_faithfulness_delta: float = -0.03
    min_recall_delta: float = -0.02


class GenerationPricingConfig(StrictModel):
    input_per_1m_tokens_usd: float = Field(default=0.0, ge=0.0)
    output_per_1m_tokens_usd: float = Field(default=0.0, ge=0.0)


class EmbeddingPricingConfig(StrictModel):
    per_1m_tokens_usd: float = Field(default=0.0, ge=0.0)


class PricingConfig(StrictModel):
    generation: GenerationPricingConfig = Field(default_factory=GenerationPricingConfig)
    embedding: EmbeddingPricingConfig = Field(default_factory=EmbeddingPricingConfig)


class RunConfig(StrictModel):
    continue_on_example_error: bool = True


class OutputConfig(StrictModel):
    artifacts_dir: Path = Path(".ragguard/runs")
    save_retrieved_contexts: bool = True
    save_prompts: bool = True


class RagguardConfig(StrictModel):
    name: str
    dataset: DatasetConfig
    documents: DocumentsConfig
    chunking: ChunkingConfig
    embedding: EmbeddingConfig
    vector_store: VectorStoreConfig
    retriever: RetrieverConfig
    reranker: RerankerConfig = Field(default_factory=RerankerConfig)
    generator: GeneratorConfig
    judge: JudgeConfig = Field(default_factory=JudgeConfig)
    metrics: MetricsConfig = Field(default_factory=MetricsConfig)
    thresholds: ThresholdsConfig = Field(default_factory=ThresholdsConfig)
    regression_policy: RegressionPolicyConfig = Field(default_factory=RegressionPolicyConfig)
    pricing: PricingConfig = Field(default_factory=PricingConfig)
    run: RunConfig = Field(default_factory=RunConfig)
    output: OutputConfig = Field(default_factory=OutputConfig)

    @field_validator("name")
    @classmethod
    def name_not_blank(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("name must not be blank")
        return stripped
