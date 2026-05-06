import logging
import subprocess
import time
from pathlib import Path

from ragguard.config.loader import config_to_jsonable
from ragguard.config.models import RagguardConfig
from ragguard.evals.failure_bucketing import classify_failure
from ragguard.metrics.aggregate import aggregate_results
from ragguard.metrics.answers import (
    contains_expected_answer,
    exact_match,
    faithfulness_heuristic,
    token_overlap_f1,
)
from ragguard.metrics.retrieval import mrr, precision_at_k, recall_at_k
from ragguard.pipeline.artifacts import load_documents, write_run_artifacts
from ragguard.providers.cost import estimate_generation_cost
from ragguard.providers.embeddings import build_embedding_provider
from ragguard.providers.generators import (
    GenerationRequest,
    build_generator_provider,
    build_user_prompt,
)
from ragguard.providers.judges import JudgeRequest, build_judge_provider
from ragguard.reports.html import render_run_report
from ragguard.retrieval.chunking import RecursiveTextChunker
from ragguard.retrieval.retriever import Retriever
from ragguard.retrieval.vector_store import NumpyVectorStore
from ragguard.schemas.dataset import EvalExample, load_eval_dataset
from ragguard.schemas.documents import RetrievedChunk
from ragguard.schemas.runs import ExampleResult, Run
from ragguard.storage.db import create_db_engine, create_session_factory
from ragguard.storage.migrations import init_db
from ragguard.storage.repositories import RagguardRepository
from ragguard.utils.hashing import sha256_text, stable_json_hash
from ragguard.utils.ids import make_run_id
from ragguard.utils.time import utc_now

logger = logging.getLogger(__name__)


class RunOutput:
    def __init__(
        self,
        run: Run,
        results: list[ExampleResult],
        aggregate_metrics: dict[str, float],
        artifact_dir: Path,
    ) -> None:
        self.run = run
        self.results = results
        self.aggregate_metrics = aggregate_metrics
        self.artifact_dir = artifact_dir


def run_pipeline(
    config: RagguardConfig,
    project_root: Path = Path("."),
    name: str | None = None,
    limit: int | None = None,
    database_url: str | None = None,
) -> RunOutput:
    run_name = name or config.name
    dataset_path = project_root / config.dataset.path
    docs_path = project_root / config.documents.path
    dataset_raw = dataset_path.read_text(encoding="utf-8")
    config_hash = stable_json_hash(config_to_jsonable(config))
    dataset_hash = sha256_text(dataset_raw)
    run_id = make_run_id(run_name, config_hash + dataset_hash + str(time.time_ns()))
    started_at = utc_now()
    artifact_dir = project_root / config.output.artifacts_dir / run_id
    logger.info("run started", extra={"run_id": run_id})

    documents = load_documents(docs_path, config.documents.include, config.documents.exclude)
    chunks = RecursiveTextChunker(config.chunking.chunk_size, config.chunking.chunk_overlap).chunk(
        documents
    )
    embedding_provider = build_embedding_provider(
        config.embedding.provider,
        config.embedding.model,
        config.embedding.dimensions,
        config.embedding.base_url,
    )
    vectors = embedding_provider.embed_texts([chunk.text for chunk in chunks])
    vector_store = NumpyVectorStore(
        project_root / config.vector_store.persist_path
        if config.vector_store.persist_path
        else None
    )
    vector_store.add(chunks, vectors)
    retriever = Retriever(embedding_provider, vector_store, config.retriever.score_threshold)
    generator = build_generator_provider(
        config.generator.provider, config.generator.model, config.generator.base_url
    )
    judge = build_judge_provider(config.judge.provider) if config.judge.enabled else None
    examples = load_eval_dataset(dataset_path)
    if limit is not None:
        examples = examples[:limit]

    results: list[ExampleResult] = []
    prompts: list[dict[str, str]] = []
    for index, example in enumerate(examples, start=1):
        logger.info("eval example started", extra={"run_id": run_id, "example_id": example.id})
        started = time.perf_counter()
        error: str | None = None
        generated_answer = ""
        retrieved = []
        prompt_tokens: int | None = None
        completion_tokens: int | None = None
        estimated_cost = 0.0
        metrics: dict[str, float | int | bool | str | None] = {}
        try:
            retrieved = retriever.retrieve(example.question, config.retriever.top_k)
            user_prompt = build_user_prompt(example.question, retrieved)
            prompts.append(
                {
                    "example_id": example.id,
                    "system": config.generator.system_prompt,
                    "user": user_prompt,
                }
            )
            response = generator.generate(
                GenerationRequest(
                    system_prompt=config.generator.system_prompt,
                    question=example.question,
                    contexts=retrieved,
                    temperature=config.generator.temperature,
                    max_tokens=config.generator.max_tokens,
                    metadata={"expected_answer": example.expected_answer},
                )
            )
            generated_answer = response.answer
            prompt_tokens = response.prompt_tokens
            completion_tokens = response.completion_tokens
            estimated_cost = estimate_generation_cost(
                prompt_tokens, completion_tokens, config.pricing
            )
            metrics = _compute_metrics(example, generated_answer, retrieved, config.retriever.top_k)
            if judge:
                judge_response = judge.judge(
                    JudgeRequest(
                        question=example.question,
                        expected_answer=example.expected_answer,
                        generated_answer=generated_answer,
                        contexts=retrieved,
                    )
                )
                metrics["judge_faithfulness"] = judge_response.faithfulness_score
                metrics["judge_correctness"] = judge_response.correctness_score
                metrics["judge_hallucination"] = judge_response.hallucination
        except Exception as exc:
            error = str(exc)
            if not config.run.continue_on_example_error:
                raise
        latency_ms = int((time.perf_counter() - started) * 1000)
        metrics["latency_ms"] = latency_ms
        metrics["estimated_cost_usd"] = estimated_cost
        failure_bucket = classify_failure(example, retrieved, generated_answer, metrics, error)
        result = ExampleResult(
            run_id=run_id,
            example_id=example.id,
            question=example.question,
            expected_answer=example.expected_answer,
            generated_answer=generated_answer,
            retrieved_chunks=retrieved,
            metrics=metrics,
            failure_bucket=failure_bucket,
            latency_ms=latency_ms,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            estimated_cost_usd=estimated_cost,
            error=error,
        )
        results.append(result)
        logger.info(
            "eval example finished",
            extra={"run_id": run_id, "example_id": example.id, "status": failure_bucket},
        )
        print(f"[{index}/{len(examples)}] {example.id} {failure_bucket}")

    aggregate_metrics = aggregate_results(results)
    run = Run(
        id=run_id,
        name=run_name,
        config_hash=config_hash,
        dataset_hash=dataset_hash,
        status="succeeded" if not any(result.error for result in results) else "failed",
        started_at=started_at,
        finished_at=utc_now(),
        git_commit=_git_commit(project_root),
        metadata={"documents": len(documents), "chunks": len(chunks), "examples": len(examples)},
    )
    write_run_artifacts(artifact_dir, config, dataset_hash, results, aggregate_metrics, prompts)
    render_run_report(
        run, config_to_jsonable(config), aggregate_metrics, results, artifact_dir / "report.html"
    )
    engine = create_db_engine(database_url)
    init_db(engine)
    session_factory = create_session_factory(engine)
    with session_factory() as session:
        RagguardRepository(session).save_run(
            run, config_to_jsonable(config), results, aggregate_metrics
        )
    logger.info("run completed", extra={"run_id": run_id})
    return RunOutput(run, results, aggregate_metrics, artifact_dir)


MetricValue = float | int | bool | str | None


def _compute_metrics(
    example: EvalExample,
    generated_answer: str,
    retrieved: list[RetrievedChunk],
    top_k: int,
) -> dict[str, MetricValue]:
    return {
        "recall_at_k": recall_at_k(example.gold_doc_ids, example.gold_chunk_ids, retrieved, top_k),
        "precision_at_k": precision_at_k(
            example.gold_doc_ids, example.gold_chunk_ids, retrieved, top_k
        ),
        "mrr": mrr(example.gold_doc_ids, example.gold_chunk_ids, retrieved),
        "exact_match": exact_match(example.expected_answer, generated_answer),
        "contains_expected_answer": contains_expected_answer(
            example.expected_answer, generated_answer
        ),
        "token_overlap_f1": token_overlap_f1(example.expected_answer, generated_answer),
        "faithfulness_heuristic": faithfulness_heuristic(generated_answer, retrieved),
    }


def _git_commit(project_root: Path) -> str | None:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=project_root,
            capture_output=True,
            text=True,
            check=False,
        )
    except Exception:
        return None
    return result.stdout.strip() or None if result.returncode == 0 else None
