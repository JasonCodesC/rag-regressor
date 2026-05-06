# AGENTS.md — RAGGuard Production Build Spec

You are building a full production-quality project called **RAGGuard**.

RAGGuard is an ML infrastructure tool for regression testing RAG and LLM applications. Its purpose is to answer:

> “If I change my chunk size, prompt, embedding model, retriever, reranker, generation model, or context window, did my LLM app get better or worse?”

This should be built like something that could plausibly be shown to engineers at Point72, OpenAI, Anthropic, or a serious ML infra team. The system should be clean, modular, tested, typed, documented, observable, and extensible.

Do **not** build a shallow demo. Build a real tool with a CLI, API, storage layer, eval runner, metrics, reports, and tests.

---

## 1. Product Overview

### Product name

`ragguard`

### One-sentence description

RAGGuard is a regression testing framework for RAG/LLM pipelines that runs eval datasets against configurable RAG systems, stores results, computes retrieval/answer metrics, compares runs, identifies regressions, and produces JSON/HTML reports.

### Core use case

A user has:

```text
docs/
  refund_policy.md
  password_reset.md
  account_limits.md

data/eval.jsonl

configs/baseline.yaml
configs/experiment.yaml
```

They run:

```bash
ragguard run --config configs/baseline.yaml
ragguard run --config configs/experiment.yaml
ragguard compare --base baseline --candidate experiment
ragguard report --run experiment --out reports/experiment.html
```

RAGGuard outputs:

```text
Comparison: baseline -> experiment

retrieval_recall@5:     0.78 -> 0.84   +0.06
retrieval_precision@5:  0.31 -> 0.29   -0.02
mrr:                    0.62 -> 0.69   +0.07
answer_contains_gold:   0.71 -> 0.77   +0.06
faithfulness:           0.91 -> 0.87   -0.04
latency_p95_ms:         1800 -> 2450    +36%
estimated_cost_usd:     0.42 -> 0.61    +45%

Verdict: FAIL
Reason:
- faithfulness dropped below threshold
- cost increased more than allowed
```

---

## 2. What Problem This Solves

LLM/RAG systems regress silently.

Examples:

- Increasing `top_k` improves recall but hurts faithfulness.
- Smaller chunks improve retrieval precision but lose context.
- A new embedding model improves semantic search but costs more.
- A new prompt improves style but increases hallucinations.
- A reranker improves top-1 relevance but adds latency.
- A cheaper generation model lowers cost but fails edge cases.
- A model API change breaks formatting.

RAGGuard should make these regressions measurable, reproducible, and visible.

This is not model training. This is **ML reliability infrastructure**.

---

## 3. Engineering Philosophy

Build this as if it will be maintained by a production ML platform team.

### Priorities

In order:

1. Correctness
2. Reproducibility
3. Modularity
4. Testability
5. Observability
6. Developer ergonomics
7. Performance

### Non-negotiable quality bar

The project must include:

- Strongly typed Python code.
- Clear interfaces for retrievers, embedders, generators, judges, storage, and metrics.
- Unit tests.
- Integration tests.
- End-to-end demo test.
- Fake deterministic providers for tests.
- Real provider abstractions for actual use.
- Config validation.
- Error handling.
- Logging.
- README.
- Example configs.
- Example docs.
- Example eval dataset.
- Dockerfile.
- GitHub Actions CI.
- Linting and formatting.
- No hardcoded secrets.
- No real API calls in tests.

---

## 4. Tech Stack

Use this stack unless there is a strong reason not to.

### Backend / Core

- Python 3.11+
- Typer for CLI
- FastAPI for API
- Pydantic v2 for config/schema validation
- SQLAlchemy 2.0 or SQLModel for database models
- SQLite for local/dev mode
- PostgreSQL support through SQLAlchemy URL
- NumPy for vector math
- Optional FAISS support behind an interface
- Jinja2 for HTML reports
- pytest for tests
- ruff for lint/format
- mypy for typing
- structlog or standard logging with structured fields

### Optional production services

- Redis + Celery or RQ for async API job execution
- For the first version, CLI can run synchronously
- API should support async job status, even if implemented with simple background tasks initially

### Frontend

A frontend is optional for the first implementation, but the API and report output must be complete enough that a dashboard could be added later.

If implementing a frontend:

- React
- TypeScript
- Vite
- Minimal dashboard:
  - list runs
  - view run metrics
  - compare two runs
  - inspect failed examples

Do not prioritize frontend over the core system.

---

## 5. Repository Structure

Create this structure:

```text
ragguard/
  pyproject.toml
  README.md
  Dockerfile
  docker-compose.yml
  .env.example
  .gitignore
  .github/
    workflows/
      ci.yml

  configs/
    baseline.yaml
    experiment.yaml

  data/
    sample_eval.jsonl

  docs_sample/
    refund_policy.md
    password_reset.md
    account_limits.md
    shipping_policy.md

  reports/
    .gitkeep

  src/
    ragguard/
      __init__.py
      version.py

      cli.py
      api.py
      logging_config.py
      exceptions.py

      config/
        __init__.py
        models.py
        loader.py
        validation.py

      schemas/
        __init__.py
        dataset.py
        documents.py
        runs.py
        metrics.py
        reports.py

      storage/
        __init__.py
        db.py
        models.py
        repositories.py
        migrations.py

      providers/
        __init__.py
        embeddings.py
        generators.py
        judges.py
        tokenizers.py
        cost.py

      retrieval/
        __init__.py
        chunking.py
        vector_store.py
        retriever.py
        reranker.py

      pipeline/
        __init__.py
        runner.py
        run_context.py
        artifacts.py

      metrics/
        __init__.py
        retrieval.py
        answers.py
        latency.py
        cost.py
        aggregate.py
        regression.py

      reports/
        __init__.py
        html.py
        json_report.py
        templates/
          run_report.html.j2
          compare_report.html.j2

      evals/
        __init__.py
        failure_bucketing.py
        llm_judge_prompts.py

      utils/
        __init__.py
        hashing.py
        files.py
        time.py
        ids.py

  tests/
    unit/
    integration/
    e2e/
    fixtures/
```

---

## 6. Core Concepts

### 6.1 Document

A source document loaded from disk.

Fields:

```python
class Document(BaseModel):
    id: str
    path: str
    title: str | None = None
    text: str
    metadata: dict[str, Any] = {}
```

Document IDs must be stable across runs.

Recommended document ID:

```text
sha256(relative_path)
```

or explicitly configured if metadata exists.

### 6.2 Chunk

A document chunk used for retrieval.

```python
class Chunk(BaseModel):
    id: str
    doc_id: str
    text: str
    start_char: int
    end_char: int
    metadata: dict[str, Any] = {}
```

Chunk IDs must be deterministic:

```text
sha256(doc_id + start_char + end_char + text)
```

### 6.3 Eval Example

Each eval example is one question/task.

JSONL input format:

```json
{
  "id": "q_refund_001",
  "question": "How long do customers have to request a refund?",
  "expected_answer": "Customers can request a refund within 30 days.",
  "gold_doc_ids": ["refund_policy"],
  "gold_chunk_ids": [],
  "tags": ["refunds", "policy"],
  "metadata": {
    "difficulty": "easy"
  }
}
```

Pydantic schema:

```python
class EvalExample(BaseModel):
    id: str
    question: str
    expected_answer: str | None = None
    gold_doc_ids: list[str] = []
    gold_chunk_ids: list[str] = []
    tags: list[str] = []
    metadata: dict[str, Any] = {}
```

At least one of `expected_answer`, `gold_doc_ids`, or `gold_chunk_ids` should be present.

### 6.4 Run

A run is one execution of an experiment config against a dataset.

```python
class Run(BaseModel):
    id: str
    name: str
    config_hash: str
    dataset_hash: str
    status: Literal["pending", "running", "succeeded", "failed"]
    started_at: datetime
    finished_at: datetime | None
    git_commit: str | None
    metadata: dict[str, Any]
```

Run IDs should be stable enough to reference but unique enough to avoid collisions.

Example:

```text
baseline_2026_05_06_143012_ab12cd
```

### 6.5 Example Result

One row per eval question.

```python
class ExampleResult(BaseModel):
    run_id: str
    example_id: str
    question: str
    expected_answer: str | None
    generated_answer: str
    retrieved_chunks: list[RetrievedChunk]
    metrics: dict[str, float | int | bool | str]
    failure_bucket: str | None
    latency_ms: int
    prompt_tokens: int | None
    completion_tokens: int | None
    estimated_cost_usd: float | None
    error: str | None
```

### 6.6 RetrievedChunk

```python
class RetrievedChunk(BaseModel):
    chunk_id: str
    doc_id: str
    rank: int
    score: float
    text: str
    metadata: dict[str, Any] = {}
```

---

## 7. Config Format

The YAML config is central. It must be validated strictly.

Example:

```yaml
name: baseline

dataset:
  path: data/sample_eval.jsonl

documents:
  path: docs_sample
  include:
    - "*.md"
    - "*.txt"
  exclude:
    - ".DS_Store"

chunking:
  strategy: recursive_text
  chunk_size: 700
  chunk_overlap: 100

embedding:
  provider: fake
  model: fake-hash-embedding
  dimensions: 256

vector_store:
  provider: numpy
  persist_path: .ragguard/indexes/baseline

retriever:
  top_k: 5
  score_threshold: null

reranker:
  provider: none

generator:
  provider: fake
  model: fake-generator
  temperature: 0.0
  max_tokens: 512
  system_prompt: |
    You are a precise assistant. Answer only using the provided context.
    If the context does not contain the answer, say "I don't know."

judge:
  provider: heuristic
  model: heuristic
  enabled: true

metrics:
  retrieval:
    - recall_at_k
    - precision_at_k
    - mrr
  answer:
    - exact_match
    - contains_expected_answer
    - faithfulness_heuristic
  system:
    - latency
    - token_count
    - estimated_cost

thresholds:
  retrieval_recall_at_5_min: 0.75
  answer_contains_expected_min: 0.70
  faithfulness_min: 0.85
  latency_p95_ms_max: 3000
  cost_usd_max: 1.00

output:
  artifacts_dir: .ragguard/runs
  save_retrieved_contexts: true
  save_prompts: true
```

Need Pydantic models for this config.

Invalid configs should produce useful errors.

---

## 8. CLI Commands

Use Typer.

### 8.1 `ragguard init`

Creates starter project files.

```bash
ragguard init
```

Should create:

```text
configs/baseline.yaml
configs/experiment.yaml
data/sample_eval.jsonl
docs_sample/*.md
reports/
.ragguard/
```

Acceptance criteria:

- Command is idempotent.
- Existing files are not overwritten unless `--force` is passed.
- Prints next steps.

### 8.2 `ragguard validate`

```bash
ragguard validate --config configs/baseline.yaml
```

Validates:

- Config schema.
- Dataset file exists.
- Docs folder exists.
- At least one document is found.
- Eval JSONL is parseable.
- Required providers exist.
- Thresholds are valid.

### 8.3 `ragguard run`

```bash
ragguard run --config configs/baseline.yaml
```

Options:

```bash
ragguard run --config configs/baseline.yaml --name baseline
ragguard run --config configs/baseline.yaml --limit 10
ragguard run --config configs/baseline.yaml --fail-on-threshold
ragguard run --config configs/baseline.yaml --output-json
```

Behavior:

1. Load config.
2. Load documents.
3. Chunk documents.
4. Embed chunks.
5. Build vector index.
6. Load eval dataset.
7. For each example:
   - retrieve top-k chunks
   - construct prompt
   - generate answer
   - compute metrics
   - classify failure bucket
   - save result
8. Aggregate run metrics.
9. Store everything.
10. Print summary.

### 8.4 `ragguard list-runs`

```bash
ragguard list-runs
```

Output:

```text
Run ID                         Name          Status      Created
baseline_20260506_ab12cd       baseline      succeeded   2026-05-06 14:30
experiment_20260506_cd34ef     experiment    succeeded   2026-05-06 14:45
```

### 8.5 `ragguard show`

```bash
ragguard show --run baseline
```

Shows run-level metrics and failed examples.

### 8.6 `ragguard compare`

```bash
ragguard compare --base baseline --candidate experiment
```

Compares aggregate metrics and decides pass/fail based on thresholds.

Must output:

- Metric deltas.
- Relative changes.
- Regression warnings.
- Examples that got worse.
- Examples that got better.
- Final verdict.

Options:

```bash
ragguard compare --base baseline --candidate experiment --json
ragguard compare --base baseline --candidate experiment --fail-on-regression
```

### 8.7 `ragguard report`

```bash
ragguard report --run experiment --out reports/experiment.html
ragguard report --base baseline --candidate experiment --out reports/compare.html
```

Generates HTML report.

---

## 9. FastAPI API

Implement a production-style API. It can initially run jobs synchronously or with FastAPI background tasks, but design it so it can later use Celery/Redis.

### Endpoints

```text
GET /health
GET /version

POST /runs
GET /runs
GET /runs/{run_id}
GET /runs/{run_id}/examples
GET /runs/{run_id}/metrics

POST /compare
GET /compare/{comparison_id}

GET /reports/run/{run_id}
GET /reports/compare/{comparison_id}
```

### `POST /runs`

Request:

```json
{
  "config_path": "configs/baseline.yaml",
  "name": "baseline",
  "limit": null
}
```

Response:

```json
{
  "run_id": "baseline_20260506_ab12cd",
  "status": "running"
}
```

### `POST /compare`

Request:

```json
{
  "base_run_id": "baseline_20260506_ab12cd",
  "candidate_run_id": "experiment_20260506_cd34ef"
}
```

Response:

```json
{
  "comparison_id": "cmp_ab12cd",
  "verdict": "fail",
  "regressions": [
    {
      "metric": "faithfulness",
      "base": 0.91,
      "candidate": 0.87,
      "delta": -0.04
    }
  ]
}
```

### API quality requirements

- Use response models.
- Return structured errors.
- Use proper status codes.
- Include request IDs in logs.
- Do not expose stack traces in production mode.
- Add CORS only through config.
- Add pagination for run/example listing.

---

## 10. Providers

Everything external must be behind interfaces.

### 10.1 Embedding Provider Interface

```python
class EmbeddingProvider(Protocol):
    name: str
    dimensions: int

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        ...

    def embed_query(self, text: str) -> list[float]:
        ...
```

Implement:

#### FakeHashEmbeddingProvider

Used for tests and local demo.

Requirements:

- Deterministic.
- No API calls.
- Converts text to fixed-size vector using token hashing.
- Normalize vectors.
- Good enough for sample docs.

#### OpenAIEmbeddingProvider

Optional real provider.

Requirements:

- Reads API key from env.
- Supports configurable model.
- Retries transient failures.
- Has timeout.
- Does not log secrets.
- Handles batching.

If external package is missing or key missing, fail gracefully.

### 10.2 Generator Provider Interface

```python
class GeneratorProvider(Protocol):
    name: str

    def generate(self, request: GenerationRequest) -> GenerationResponse:
        ...
```

Schemas:

```python
class GenerationRequest(BaseModel):
    system_prompt: str
    question: str
    contexts: list[RetrievedChunk]
    temperature: float = 0.0
    max_tokens: int = 512
    metadata: dict[str, Any] = {}

class GenerationResponse(BaseModel):
    answer: str
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    raw_response: dict[str, Any] | None = None
```

Implement:

#### FakeGeneratorProvider

For tests/demo.

Behavior:

- If expected answer is passed through metadata, return a deterministic answer.
- Otherwise, use simple context matching.
- Must never call external APIs.

#### OpenAICompatibleGeneratorProvider

Supports OpenAI-compatible chat completions.

Requirements:

- Configurable base URL.
- Configurable model.
- Env API key.
- Timeout.
- Retries.
- Structured logging.
- Token/cost estimation if usage returned.

#### Optional AnthropicGeneratorProvider

If easy, implement behind interface. Do not block MVP.

### 10.3 Judge Provider Interface

```python
class JudgeProvider(Protocol):
    name: str

    def judge(self, request: JudgeRequest) -> JudgeResponse:
        ...
```

Judge request:

```python
class JudgeRequest(BaseModel):
    question: str
    expected_answer: str | None
    generated_answer: str
    contexts: list[RetrievedChunk]
```

Judge response:

```python
class JudgeResponse(BaseModel):
    faithfulness_score: float | None
    correctness_score: float | None
    hallucination: bool | None
    explanation: str | None
```

Implement:

#### HeuristicJudgeProvider

No external calls.

Rules:

- Faithfulness heuristic:
  - Check whether meaningful answer terms appear in contexts.
  - Penalize answer content absent from context.
- Correctness heuristic:
  - Compare expected answer and generated answer using normalized token overlap.
- Hallucination heuristic:
  - Flag if generated answer contains many terms absent from retrieved context.

#### LLMJudgeProvider

Optional real judge.

Prompt must ask for JSON output only.

Must validate JSON robustly.

---

## 11. Retrieval System

### 11.1 Document loading

Support:

- `.txt`
- `.md`

Rules:

- Recursively load from docs path.
- Respect include/exclude globs.
- Normalize line endings.
- Strip excessive whitespace but preserve content.
- Create stable document IDs.

### 11.2 Chunking

Implement chunker interface.

```python
class Chunker(Protocol):
    def chunk(self, documents: list[Document]) -> list[Chunk]:
        ...
```

Implement:

#### RecursiveTextChunker

Requirements:

- Configurable `chunk_size`.
- Configurable `chunk_overlap`.
- Prefer splitting on:
  1. Markdown headings
  2. Paragraphs
  3. Sentences
  4. Whitespace
  5. Character fallback
- Preserve `doc_id`, `start_char`, `end_char`.
- Deterministic output.

### 11.3 Vector store

Interface:

```python
class VectorStore(Protocol):
    def add(self, chunks: list[Chunk], vectors: list[list[float]]) -> None:
        ...

    def search(self, query_vector: list[float], top_k: int) -> list[VectorSearchResult]:
        ...
```

Implement:

#### NumpyVectorStore

- Exact cosine similarity.
- Stores vectors in NumPy array.
- Good for local/dev/testing.
- Deterministic.
- Can persist to disk with JSON metadata + `.npy` vectors.

Optional:

#### FaissVectorStore

- Behind optional dependency.
- If FAISS unavailable, useful error.

### 11.4 Retriever

```python
class Retriever:
    def retrieve(self, question: str, top_k: int) -> list[RetrievedChunk]:
        ...
```

Responsibilities:

- Embed query.
- Search vector store.
- Return ranked chunks.
- Respect score threshold if configured.

### 11.5 Reranker

Interface exists but MVP can include `NoOpReranker`.

Future extension:

- Cross-encoder reranker.
- LLM reranker.
- Reciprocal rank fusion.

---

## 12. Prompt Construction

Prompt format should be deterministic and inspectable.

System prompt from config:

```text
You are a precise assistant. Answer only using the provided context.
If the context does not contain the answer, say "I don't know."
```

User prompt template:

```text
Question:
{question}

Context:
[1] Source: {doc_id}, Chunk: {chunk_id}
{chunk_text}

[2] Source: {doc_id}, Chunk: {chunk_id}
{chunk_text}

Instructions:
- Answer the question using only the context.
- Be concise.
- If the answer is not present in the context, say "I don't know."
```

Save prompt artifacts if configured.

Do not put secrets in saved prompts.

---

## 13. Metrics

Implement metrics cleanly.

Metric functions should be pure where possible.

### 13.1 Retrieval metrics

#### Recall@k

For an example with gold doc IDs:

```text
recall@k = number of gold docs retrieved in top k / number of gold docs
```

If no gold docs/chunks are available, metric should be `None`, not zero.

#### Precision@k

```text
precision@k = number of retrieved docs/chunks that are gold / k
```

#### MRR

Mean reciprocal rank.

For one example:

```text
mrr = 1 / rank_of_first_relevant_result
```

If no relevant result, zero.

#### nDCG@k

Optional but good.

### 13.2 Answer metrics

#### Exact match

Normalize:

- lowercase
- strip punctuation
- collapse whitespace

#### Contains expected answer

Return true if normalized expected answer is contained in normalized generated answer or vice versa.

#### Token overlap F1

Compute approximate lexical F1 between expected and generated answer.

#### Faithfulness heuristic

Approximate:

- Extract normalized meaningful terms from generated answer.
- Remove stopwords.
- Check fraction present in retrieved context.
- Score from 0 to 1.

This is not perfect, but deterministic.

### 13.3 System metrics

- latency per example
- p50 latency
- p95 latency
- total prompt tokens
- total completion tokens
- estimated cost
- errors count
- success rate

### 13.4 Aggregate metrics

For booleans:

```text
mean true rate
```

For numeric:

```text
mean, median, p95 where appropriate
```

Do not average `None` values.

---

## 14. Regression Detection

Comparison should determine if candidate is better/worse than base.

Config thresholds:

```yaml
thresholds:
  retrieval_recall_at_5_min: 0.75
  answer_contains_expected_min: 0.70
  faithfulness_min: 0.85
  latency_p95_ms_max: 3000
  cost_usd_max: 1.00

regression_policy:
  max_relative_cost_increase: 0.25
  max_latency_p95_increase: 0.30
  min_faithfulness_delta: -0.03
  min_recall_delta: -0.02
```

Comparison output:

```python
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
    deltas: list[MetricDelta]
    regressions: list[MetricDelta]
    improvements: list[MetricDelta]
    created_at: datetime
```

---

## 15. Failure Bucketing

This is one of the most important features.

For each failed example, classify into one of:

```text
retrieval_miss
context_ignored
hallucination
wrong_answer
format_error
model_refusal
timeout_or_error
ambiguous_eval
passed
```

Heuristics:

### retrieval_miss

Gold doc/chunk was not in retrieved top-k.

### context_ignored

Gold doc/chunk was retrieved, but generated answer does not contain expected answer.

### hallucination

Generated answer contains claims not supported by context.

### wrong_answer

Answer is supported by context but does not match expected answer.

### format_error

Answer violates expected output format, if format expectations exist.

### model_refusal

Answer says it cannot answer even though gold context was retrieved.

### timeout_or_error

Provider error, timeout, or exception.

### ambiguous_eval

No expected answer and no gold doc IDs.

### passed

Core metrics passed.

Output should show failure bucket counts.

Example:

```text
Failure Buckets:
retrieval_miss:     8
context_ignored:    5
hallucination:      3
wrong_answer:       4
model_refusal:      1
passed:             79
```

---

## 16. Storage

Use SQLAlchemy or SQLModel.

### Tables

#### runs

Columns:

```text
id primary key
name
status
config_json
config_hash
dataset_hash
started_at
finished_at
git_commit
error
metadata_json
```

#### examples

Columns:

```text
id primary key
run_id foreign key
example_id
question
expected_answer
generated_answer
failure_bucket
latency_ms
prompt_tokens
completion_tokens
estimated_cost_usd
error
metrics_json
```

#### retrieved_chunks

Columns:

```text
id primary key
run_id
example_id
chunk_id
doc_id
rank
score
text
metadata_json
```

#### aggregate_metrics

Columns:

```text
id primary key
run_id
metric_name
metric_value
metric_type
```

#### comparisons

Columns:

```text
id primary key
base_run_id
candidate_run_id
verdict
deltas_json
created_at
```

### Requirements

- Storage interface should hide SQL details.
- CLI and API should use repository methods.
- Database URL configurable through env/config.
- Default local DB path:

```text
.ragguard/ragguard.sqlite
```

---

## 17. Artifacts

Each run should create an artifact directory:

```text
.ragguard/runs/{run_id}/
  config.yaml
  config.normalized.json
  dataset_hash.txt
  results.json
  aggregate_metrics.json
  retrieved_contexts.json
  prompts.jsonl
  report.html
```

Artifacts must be deterministic where possible.

Do not store API keys or secrets.

---

## 18. Reports

### 18.1 Run report

HTML report should include:

- Run metadata.
- Config summary.
- Aggregate metrics.
- Failure bucket distribution.
- Worst examples.
- Per-example table:
  - question
  - expected answer
  - generated answer
  - retrieved docs
  - metrics
  - failure bucket
  - latency
  - cost

### 18.2 Compare report

HTML report should include:

- Base run vs candidate run.
- Metric delta table.
- Verdict.
- Regressions.
- Improvements.
- Examples that flipped from pass to fail.
- Examples that flipped from fail to pass.
- Side-by-side answers.
- Side-by-side retrieved context.

Keep HTML simple and readable.

No need for complex JS.

---

## 19. Logging and Observability

Use structured logs.

Each run should log:

- run started
- config loaded
- docs loaded count
- chunks generated count
- embeddings completed
- eval example started
- eval example finished
- provider error
- run completed

Include:

```text
run_id
example_id
provider
latency_ms
status
```

Do not log secrets.

CLI should have:

```bash
--verbose
--quiet
```

API should include request IDs.

---

## 20. Error Handling

Create custom exceptions:

```python
class RagguardError(Exception): ...
class ConfigError(RagguardError): ...
class DatasetError(RagguardError): ...
class ProviderError(RagguardError): ...
class RetrievalError(RagguardError): ...
class StorageError(RagguardError): ...
class ReportError(RagguardError): ...
```

Rules:

- User errors should be readable.
- Internal errors should include debug details only in verbose mode.
- API should return structured JSON errors.
- Failed examples should not necessarily fail the whole run unless configured.
- If one example fails, store its error and continue.

Config option:

```yaml
run:
  continue_on_example_error: true
```

---

## 21. Security Requirements

Even though this is a local tool, treat it seriously.

- Never log API keys.
- Never persist secrets.
- Read secrets from environment variables.
- Validate file paths.
- Prevent path traversal in report generation.
- Do not execute arbitrary code from config.
- Limit file loading to configured docs directory.
- For API:
  - no open arbitrary file reads from user input
  - validate config paths
  - optional API key auth through env
- Prompt injection awareness:
  - docs may contain malicious text
  - prompt should clearly isolate context
  - report should HTML-escape all dynamic content

---

## 22. Testing Strategy

Tests are mandatory.

### 22.1 Unit tests

Cover:

- config validation
- dataset parsing
- document loading
- chunking
- fake embeddings
- vector search
- retrieval metrics
- answer metrics
- regression detection
- failure bucketing
- cost estimation
- storage repositories

### 22.2 Integration tests

Cover:

- run pipeline using fake providers
- persist run to SQLite
- load run back
- compare two runs
- generate report

### 22.3 End-to-end test

Test:

```bash
ragguard init --target tmp_project
cd tmp_project
ragguard run --config configs/baseline.yaml
ragguard run --config configs/experiment.yaml
ragguard compare --base baseline --candidate experiment
ragguard report --run baseline --out reports/baseline.html
```

No external API calls.

### 22.4 API tests

Use FastAPI TestClient.

Cover:

- `/health`
- create run
- get run
- list examples
- compare runs

### 22.5 CI

GitHub Actions should run:

```bash
ruff check .
ruff format --check .
mypy src
pytest
```

---

## 23. Fake Demo Data

Create sample docs that make the system visibly work.

### `docs_sample/refund_policy.md`

```md
# Refund Policy

Customers can request a refund within 30 days of purchase.

Refunds are processed back to the original payment method.

Digital goods are refundable only if they have not been downloaded.
```

### `docs_sample/password_reset.md`

```md
# Password Reset

Users can reset their password from the account settings page.

A password reset email is valid for 15 minutes.

If the reset link expires, the user must request a new one.
```

### `docs_sample/account_limits.md`

```md
# Account Limits

Free accounts can create up to 3 projects.

Pro accounts can create up to 100 projects.

Enterprise accounts have custom limits.
```

### `data/sample_eval.jsonl`

```jsonl
{"id":"q1","question":"How long do customers have to request a refund?","expected_answer":"Customers can request a refund within 30 days of purchase.","gold_doc_ids":["refund_policy"],"tags":["refunds"]}
{"id":"q2","question":"Where can users reset their password?","expected_answer":"Users can reset their password from the account settings page.","gold_doc_ids":["password_reset"],"tags":["passwords"]}
{"id":"q3","question":"How many projects can free accounts create?","expected_answer":"Free accounts can create up to 3 projects.","gold_doc_ids":["account_limits"],"tags":["limits"]}
```

Make sure the fake embedding/generator setup can pass these.

---

## 24. Cost Estimation

Implement simple configurable model pricing.

Config:

```yaml
pricing:
  generation:
    input_per_1m_tokens_usd: 0.15
    output_per_1m_tokens_usd: 0.60
  embedding:
    per_1m_tokens_usd: 0.02
```

Cost formula:

```text
input_cost = prompt_tokens / 1_000_000 * input_price
output_cost = completion_tokens / 1_000_000 * output_price
total = input_cost + output_cost + embedding_cost
```

For fake providers, cost can be zero.

---

## 25. Token Counting

Implement approximate token counting without external dependency:

```text
approx_tokens = ceil(len(text.split()) * 1.3)
```

Optional future extension:

- tiktoken provider

---

## 26. Production Modes

Support two modes:

### Local mode

Default.

- SQLite
- fake providers or real providers
- synchronous CLI
- local artifact storage

### Service mode

For API.

- FastAPI
- database URL from env
- optional Redis/Celery later
- Docker Compose

Environment variables:

```text
RAGGUARD_DATABASE_URL=sqlite:///.ragguard/ragguard.sqlite
RAGGUARD_ENV=development
RAGGUARD_LOG_LEVEL=INFO
OPENAI_API_KEY=
ANTHROPIC_API_KEY=
```

---

## 27. Docker

### Dockerfile

Should:

- use Python slim image
- install project
- expose API port
- default command runs API

### docker-compose.yml

Should include:

- ragguard-api
- optional postgres
- optional redis

Local command:

```bash
docker compose up --build
```

---

## 28. README Requirements

README must include:

1. What RAGGuard is.
2. Why it exists.
3. Installation.
4. Quickstart.
5. CLI examples.
6. Config explanation.
7. Dataset format.
8. Metrics explanation.
9. Provider explanation.
10. Running tests.
11. Running API.
12. Docker usage.
13. Architecture overview.
14. Future roadmap.

Include example output.

Make it polished.

---

## 29. Implementation Phases

Implement in phases. Do not skip tests.

### Phase 1: Project skeleton

- Create package.
- Add pyproject.
- Add CLI entrypoint.
- Add README stub.
- Add ruff/mypy/pytest config.
- Add CI.

Acceptance:

```bash
ragguard --help
pytest
ruff check .
```

### Phase 2: Config + dataset + document loading

- Pydantic config models.
- YAML loader.
- Dataset JSONL parser.
- Markdown/txt loader.
- Tests.

Acceptance:

```bash
ragguard validate --config configs/baseline.yaml
```

### Phase 3: Chunking + embeddings + vector search

- Recursive chunker.
- Fake hash embeddings.
- NumPy vector store.
- Retriever.
- Tests.

Acceptance:

- Query retrieves correct sample doc.

### Phase 4: Generation + pipeline runner

- Fake generator.
- Prompt builder.
- Run loop.
- Per-example results.
- Artifact writing.
- Tests.

Acceptance:

```bash
ragguard run --config configs/baseline.yaml
```

### Phase 5: Metrics + aggregation

- Retrieval metrics.
- Answer metrics.
- Latency/cost metrics.
- Aggregation.
- Tests.

Acceptance:

- Run summary shows metrics.

### Phase 6: Storage

- SQLite DB.
- Runs table.
- Examples table.
- Retrieved chunks table.
- Aggregate metrics table.
- Repository interface.
- Tests.

Acceptance:

```bash
ragguard list-runs
ragguard show --run baseline
```

### Phase 7: Compare + regression detection

- Compare two runs.
- Metric deltas.
- Verdict.
- Regression policy.
- Tests.

Acceptance:

```bash
ragguard compare --base baseline --candidate experiment
```

### Phase 8: Reports

- HTML run report.
- HTML comparison report.
- Tests that report file exists and contains expected sections.

Acceptance:

```bash
ragguard report --run baseline --out reports/baseline.html
```

### Phase 9: FastAPI

- Health/version.
- Create/list/get runs.
- Compare endpoint.
- Report endpoint.
- API tests.

Acceptance:

```bash
uvicorn ragguard.api:app --reload
```

### Phase 10: Real provider support

- OpenAI-compatible embeddings.
- OpenAI-compatible generator.
- Optional LLM judge.
- No external calls in CI.
- Good errors if env missing.

---

## 30. Concrete Acceptance Criteria

The project is done when all of this works:

```bash
pip install -e ".[dev]"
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
pytest
ruff check .
mypy src
```

Also:

```bash
uvicorn ragguard.api:app --reload
curl http://localhost:8000/health
```

should work.

---

## 31. What Not To Do

Do not:

- Build a toy script.
- Hardcode the sample dataset.
- Make real API calls in tests.
- Store API keys.
- Mix provider logic into pipeline logic.
- Mix DB logic into CLI commands.
- Make metrics depend on global state.
- Skip type hints.
- Skip tests.
- Create one giant file.
- Ignore failed examples.
- Let one provider failure crash the whole run unless configured.
- Use vague placeholder code.
- Leave TODOs for core functionality.
- Depend on a GPU.
- Require OpenAI/Anthropic keys for the demo.

---

## 32. Expected User Experience

After installation, the user should be able to run:

```bash
ragguard init
ragguard run --config configs/baseline.yaml
```

and see:

```text
RAGGuard run started
Loaded 4 documents
Generated 9 chunks
Loaded 3 eval examples
Built vector index
Running evals...

[1/3] q1 passed
[2/3] q2 passed
[3/3] q3 passed

Run succeeded: baseline_20260506_ab12cd

Aggregate metrics:
retrieval_recall_at_5: 1.00
retrieval_precision_at_5: 0.33
mrr: 1.00
answer_contains_expected: 1.00
faithfulness_heuristic: 0.94
latency_p95_ms: 42
estimated_cost_usd: 0.00

Artifacts:
.ragguard/runs/baseline_20260506_ab12cd/
```

---

## 33. Important Design Constraint

The system should be extensible enough that later someone can add:

- BM25 retriever
- hybrid retrieval
- reranker
- Anthropic provider
- OpenAI provider
- local Ollama provider
- prompt versioning
- LangChain adapter
- LlamaIndex adapter
- GitHub Actions PR regression check
- dashboard

But the current implementation should remain simple and understandable.

Use interfaces, not premature complexity.

---

## 34. Final Deliverable

Deliver a complete repository implementing RAGGuard.

The final answer should include:

1. Summary of what was built.
2. How to install.
3. How to run demo.
4. How to run tests.
5. Any limitations.
6. Suggested next features.

Do not stop after creating skeleton files. Implement the complete working MVP with production-quality structure.

---

## 35. Extra Agent Instruction: Quality Bar

Before finishing, audit the codebase against this checklist:

```text
[ ] CLI works
[ ] API works
[ ] Config validation works
[ ] Sample demo works without external API keys
[ ] Tests pass
[ ] Lint passes
[ ] Type check passes or documented exceptions are minimal
[ ] No secrets are logged
[ ] No external calls in tests
[ ] Storage layer is not mixed into business logic
[ ] Providers are behind interfaces
[ ] Metrics are tested
[ ] Reports are generated
[ ] README is clear
[ ] Dockerfile exists
[ ] CI exists
```

If any item fails, fix it before finalizing.

---

## 36. Suggested Stretch Goal After MVP

After the MVP works, add:

```bash
ragguard ci --base baseline --candidate experiment
```

This command should exit with nonzero status if regressions violate thresholds.

That makes the project immediately useful in GitHub Actions:

```yaml
- name: Run RAGGuard regression check
  run: |
    ragguard run --config configs/current.yaml --name pr_candidate
    ragguard compare --base main_baseline --candidate pr_candidate --fail-on-regression
```

This is one of the highest-signal parts of the project because it turns LLM evals into actual CI/CD infrastructure.

---

## 37. Implementation Guidance for the Coding Agent

Implement this in phases. After each phase, run tests and fix failures before continuing.

Prefer a complete working local version over adding optional providers too early.

The highest-value MVP is:

```text
CLI + config + fake providers + local RAG + metrics + compare + HTML report + tests
```

Then add:

```text
FastAPI + real OpenAI-compatible providers + Docker
```

Make the system demoable, testable, and genuinely useful as ML infrastructure.
