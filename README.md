# RAGGuard

RAGGuard is a regression testing framework for RAG and LLM pipelines. It runs eval datasets against configurable RAG systems, stores results, computes retrieval and answer metrics, compares runs, detects regressions, and writes JSON/HTML artifacts.

It exists because RAG systems regress silently: chunk size, prompts, embedding models, retrievers, rerankers, generation models, and context windows can all improve one metric while harming another.

## Installation

```bash
pip install -e ".[dev]"
```

Python 3.11 or newer is required.

## Quickstart

```bash
ragguard init --target demo
cd demo
ragguard validate --config configs/baseline.yaml
ragguard run --config configs/baseline.yaml
ragguard run --config configs/experiment.yaml
ragguard list-runs
ragguard show --run baseline
ragguard compare --base baseline --candidate experiment
ragguard report --run baseline --out reports/baseline.html
ragguard report --base baseline --candidate experiment --out reports/compare.html
```

The demo uses deterministic fake providers and makes no external API calls.

Example output:

```text
RAGGuard run started
[1/4] q1 passed
[2/4] q2 passed
[3/4] q3 passed
[4/4] q4 passed
Run succeeded: baseline_20260506_143012_ab12cd
Aggregate metrics:
contains_expected_answer: 1.0000
faithfulness_heuristic: 1.0000
mrr: 1.0000
recall_at_k: 1.0000
```

## CLI

```bash
ragguard init
ragguard validate --config configs/baseline.yaml
ragguard run --config configs/baseline.yaml --name baseline --limit 10
ragguard run --config configs/baseline.yaml --fail-on-threshold
ragguard list-runs
ragguard show --run baseline
ragguard compare --base baseline --candidate experiment --fail-on-regression
ragguard report --run baseline --out reports/baseline.html
ragguard ci --base baseline --candidate experiment
```

## Config

The YAML config defines the dataset, documents, chunking, embedding provider, vector store, retriever, generator, judge, metrics, thresholds, regression policy, pricing, and artifact output. Pydantic v2 validates configs strictly and rejects unknown keys.

## Dataset Format

Each JSONL row is one eval example:

```json
{"id":"q1","question":"How long do customers have to request a refund?","expected_answer":"Customers can request a refund within 30 days of purchase.","gold_doc_ids":["refund_policy"],"tags":["refunds"]}
```

Each example must include at least one evaluation signal: `expected_answer`, `gold_doc_ids`, or `gold_chunk_ids`.

## Metrics

RAGGuard computes retrieval recall@k, precision@k, MRR, exact match, contains expected answer, token overlap F1, faithfulness heuristic, p50/p95 latency, token counts, estimated cost, error count, and success rate. Aggregate metrics ignore `None` values.

## Providers

The local demo uses:

- `FakeHashEmbeddingProvider`: deterministic token hashing with normalized vectors.
- `FakeGeneratorProvider`: deterministic context-aware responses for tests and demos.
- `HeuristicJudgeProvider`: deterministic faithfulness, correctness, and hallucination checks.

OpenAI-compatible embedding and chat generation providers are implemented behind interfaces. They read API keys from environment variables, fail clearly if dependencies or keys are missing, and are not used in tests.

## API

Run locally:

```bash
uvicorn ragguard.api:app --reload
curl http://localhost:8000/health
```

Endpoints include `/health`, `/version`, `/runs`, `/runs/{run_id}`, `/runs/{run_id}/examples`, `/runs/{run_id}/metrics`, `/compare`, `/compare/{comparison_id}`, and HTML report endpoints.

## Docker

```bash
docker compose up --build
```

The default container runs the FastAPI app on port 8000. Optional Postgres and Redis services are included behind Compose profiles.

## Tests and Quality Gates

```bash
ruff check .
ruff format --check .
mypy src
pytest
```

CI runs the same commands on GitHub Actions.

## Architecture

The package separates interfaces and responsibilities:

- `config`: strict YAML config validation.
- `schemas`: Pydantic document, dataset, run, metric, and report models.
- `providers`: embedding, generation, judge, token, and cost abstractions.
- `retrieval`: chunking, vector store, retriever, and reranker hooks.
- `pipeline`: run orchestration and artifact writing.
- `metrics`: pure retrieval, answer, latency, cost, aggregation, and regression functions.
- `storage`: SQLAlchemy models and repository.
- `reports`: Jinja2 HTML and JSON reports.
- `cli` and `api`: user entrypoints over the same core modules.

## Limitations

The MVP uses exact NumPy vector search and synchronous API job execution. FAISS, Celery/RQ, Anthropic, BM25, hybrid retrieval, and dashboard workflows are extension points rather than default dependencies.

## Roadmap

- BM25 and hybrid retrieval.
- Reranker providers.
- Anthropic and local Ollama generation providers.
- Prompt versioning.
- LangChain and LlamaIndex adapters.
- GitHub Actions PR regression annotations.
- Web dashboard for run inspection.
