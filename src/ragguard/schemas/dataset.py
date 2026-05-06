import json
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field, model_validator

from ragguard.exceptions import DatasetError


class EvalExample(BaseModel):
    id: str
    question: str
    expected_answer: str | None = None
    gold_doc_ids: list[str] = Field(default_factory=list)
    gold_chunk_ids: list[str] = Field(default_factory=list)
    tags: list[str] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def has_signal(self) -> "EvalExample":
        if not self.expected_answer and not self.gold_doc_ids and not self.gold_chunk_ids:
            raise ValueError(
                "at least one of expected_answer, gold_doc_ids, or gold_chunk_ids is required"
            )
        return self


def load_eval_dataset(path: str | Path) -> list[EvalExample]:
    dataset_path = Path(path)
    if not dataset_path.exists():
        raise DatasetError(f"Dataset not found: {dataset_path}")
    examples: list[EvalExample] = []
    with dataset_path.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                examples.append(EvalExample.model_validate(json.loads(stripped)))
            except Exception as exc:
                raise DatasetError(f"Invalid JSONL at {dataset_path}:{line_no}: {exc}") from exc
    return examples
