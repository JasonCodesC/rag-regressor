import json
from typing import Any

from sqlalchemy import delete, select
from sqlalchemy.orm import Session

from ragguard.schemas.documents import RetrievedChunk
from ragguard.schemas.metrics import ComparisonResult
from ragguard.schemas.runs import ExampleResult, Run
from ragguard.storage.models import (
    AggregateMetricRow,
    ComparisonRow,
    ExampleRow,
    RetrievedChunkRow,
    RunRow,
)


class RagguardRepository:
    def __init__(self, session: Session) -> None:
        self.session = session

    def save_run(
        self,
        run: Run,
        config_json: dict[str, Any],
        results: list[ExampleResult],
        aggregate_metrics: dict[str, float],
        error: str | None = None,
    ) -> None:
        self.session.execute(delete(RetrievedChunkRow).where(RetrievedChunkRow.run_id == run.id))
        self.session.execute(delete(ExampleRow).where(ExampleRow.run_id == run.id))
        self.session.execute(delete(AggregateMetricRow).where(AggregateMetricRow.run_id == run.id))
        existing = self.session.get(RunRow, run.id)
        if existing:
            self.session.delete(existing)
            self.session.flush()
        self.session.add(
            RunRow(
                id=run.id,
                name=run.name,
                status=run.status,
                config_json=json.dumps(config_json, sort_keys=True),
                config_hash=run.config_hash,
                dataset_hash=run.dataset_hash,
                started_at=run.started_at,
                finished_at=run.finished_at,
                git_commit=run.git_commit,
                error=error,
                metadata_json=json.dumps(run.metadata, sort_keys=True),
            )
        )
        for result in results:
            self.session.add(
                ExampleRow(
                    run_id=result.run_id,
                    example_id=result.example_id,
                    question=result.question,
                    expected_answer=result.expected_answer,
                    generated_answer=result.generated_answer,
                    failure_bucket=result.failure_bucket,
                    latency_ms=result.latency_ms,
                    prompt_tokens=result.prompt_tokens,
                    completion_tokens=result.completion_tokens,
                    estimated_cost_usd=result.estimated_cost_usd,
                    error=result.error,
                    metrics_json=json.dumps(result.metrics, sort_keys=True),
                )
            )
            for chunk in result.retrieved_chunks:
                self.session.add(
                    RetrievedChunkRow(
                        run_id=result.run_id,
                        example_id=result.example_id,
                        chunk_id=chunk.chunk_id,
                        doc_id=chunk.doc_id,
                        rank=chunk.rank,
                        score=chunk.score,
                        text=chunk.text,
                        metadata_json=json.dumps(chunk.metadata, sort_keys=True),
                    )
                )
        for name, value in aggregate_metrics.items():
            self.session.add(
                AggregateMetricRow(
                    run_id=run.id, metric_name=name, metric_value=value, metric_type="float"
                )
            )
        self.session.commit()

    def list_runs(self, limit: int = 100, offset: int = 0) -> list[Run]:
        rows = self.session.scalars(
            select(RunRow).order_by(RunRow.started_at.desc()).limit(limit).offset(offset)
        ).all()
        return [self._run_from_row(row) for row in rows]

    def find_run(self, run_ref: str) -> Run | None:
        row = self._find_run_row(run_ref)
        return self._run_from_row(row) if row else None

    def get_config_json(self, run_ref: str) -> dict[str, Any] | None:
        row = self._find_run_row(run_ref)
        return json.loads(row.config_json) if row else None

    def get_examples(self, run_ref: str, limit: int = 1000, offset: int = 0) -> list[ExampleResult]:
        row = self._find_run_row(run_ref)
        if not row:
            return []
        examples = self.session.scalars(
            select(ExampleRow)
            .where(ExampleRow.run_id == row.id)
            .order_by(ExampleRow.id)
            .limit(limit)
            .offset(offset)
        ).all()
        chunks = self.session.scalars(
            select(RetrievedChunkRow).where(RetrievedChunkRow.run_id == row.id)
        ).all()
        by_example: dict[str, list[RetrievedChunk]] = {}
        for chunk in chunks:
            by_example.setdefault(chunk.example_id, []).append(
                RetrievedChunk(
                    chunk_id=chunk.chunk_id,
                    doc_id=chunk.doc_id,
                    rank=chunk.rank,
                    score=chunk.score,
                    text=chunk.text,
                    metadata=json.loads(chunk.metadata_json),
                )
            )
        return [
            ExampleResult(
                run_id=example.run_id,
                example_id=example.example_id,
                question=example.question,
                expected_answer=example.expected_answer,
                generated_answer=example.generated_answer,
                retrieved_chunks=sorted(
                    by_example.get(example.example_id, []), key=lambda item: item.rank
                ),
                metrics=json.loads(example.metrics_json),
                failure_bucket=example.failure_bucket,
                latency_ms=example.latency_ms,
                prompt_tokens=example.prompt_tokens,
                completion_tokens=example.completion_tokens,
                estimated_cost_usd=example.estimated_cost_usd,
                error=example.error,
            )
            for example in examples
        ]

    def get_aggregate_metrics(self, run_ref: str) -> dict[str, float]:
        row = self._find_run_row(run_ref)
        if not row:
            return {}
        metrics = self.session.scalars(
            select(AggregateMetricRow).where(AggregateMetricRow.run_id == row.id)
        ).all()
        return {metric.metric_name: metric.metric_value for metric in metrics}

    def save_comparison(self, comparison: ComparisonResult) -> None:
        existing = self.session.get(ComparisonRow, comparison.id)
        if existing:
            self.session.delete(existing)
            self.session.flush()
        self.session.add(
            ComparisonRow(
                id=comparison.id,
                base_run_id=comparison.base_run_id,
                candidate_run_id=comparison.candidate_run_id,
                verdict=comparison.verdict,
                deltas_json=json.dumps(comparison.model_dump(mode="json"), sort_keys=True),
                created_at=comparison.created_at,
            )
        )
        self.session.commit()

    def get_comparison(self, comparison_id: str) -> ComparisonResult | None:
        row = self.session.get(ComparisonRow, comparison_id)
        if not row:
            return None
        return ComparisonResult.model_validate(json.loads(row.deltas_json))

    def _find_run_row(self, run_ref: str) -> RunRow | None:
        direct = self.session.get(RunRow, run_ref)
        if direct:
            return direct
        return self.session.scalars(
            select(RunRow).where(RunRow.name == run_ref).order_by(RunRow.started_at.desc()).limit(1)
        ).first()

    @staticmethod
    def _run_from_row(row: RunRow) -> Run:
        return Run(
            id=row.id,
            name=row.name,
            config_hash=row.config_hash,
            dataset_hash=row.dataset_hash,
            status=row.status,  # type: ignore[arg-type]
            started_at=row.started_at,
            finished_at=row.finished_at,
            git_commit=row.git_commit,
            metadata=json.loads(row.metadata_json),
        )
