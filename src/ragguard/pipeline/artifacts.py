import json
import shutil
from pathlib import Path

import yaml

from ragguard.config.loader import config_to_jsonable
from ragguard.config.models import RagguardConfig
from ragguard.schemas.documents import Document
from ragguard.schemas.runs import ExampleResult
from ragguard.utils.files import normalize_text
from ragguard.utils.hashing import sha256_text

STARTER_FILES = {
    "docs_sample/refund_policy.md": """# Refund Policy

Customers can request a refund within 30 days of purchase.

Refunds are processed back to the original payment method.

Digital goods are refundable only if they have not been downloaded.
""",
    "docs_sample/password_reset.md": """# Password Reset

Users can reset their password from the account settings page.

A password reset email is valid for 15 minutes.

If the reset link expires, the user must request a new one.
""",
    "docs_sample/account_limits.md": """# Account Limits

Free accounts can create up to 3 projects.

Pro accounts can create up to 100 projects.

Enterprise accounts have custom limits.
""",
    "docs_sample/shipping_policy.md": """# Shipping Policy

Standard shipping takes 5 to 7 business days.

Expedited shipping takes 2 to 3 business days.

International shipping availability depends on the destination country.
""",
    "data/sample_eval.jsonl": "\n".join(
        [
            '{"id":"q1","question":"How long do customers have to request a refund?",'
            '"expected_answer":"Customers can request a refund within 30 days of purchase.",'
            '"gold_doc_ids":["refund_policy"],"tags":["refunds"]}',
            '{"id":"q2","question":"Where can users reset their password?",'
            '"expected_answer":"Users can reset their password from the account settings page.",'
            '"gold_doc_ids":["password_reset"],"tags":["passwords"]}',
            '{"id":"q3","question":"How many projects can free accounts create?",'
            '"expected_answer":"Free accounts can create up to 3 projects.",'
            '"gold_doc_ids":["account_limits"],"tags":["limits"]}',
            '{"id":"q4","question":"How long does expedited shipping take?",'
            '"expected_answer":"Expedited shipping takes 2 to 3 business days.",'
            '"gold_doc_ids":["shipping_policy"],"tags":["shipping"]}',
        ]
    )
    + "\n",
}


def load_documents(path: Path, include: list[str], exclude: list[str]) -> list[Document]:
    files: list[Path] = []
    for pattern in include:
        files.extend(path.rglob(pattern))
    excluded = {item for pattern in exclude for item in path.rglob(pattern)}
    documents: list[Document] = []
    for file_path in sorted(set(files)):
        if (
            file_path in excluded
            or not file_path.is_file()
            or file_path.suffix.lower() not in {".md", ".txt"}
        ):
            continue
        rel = file_path.relative_to(path)
        text = normalize_text(file_path.read_text(encoding="utf-8"))
        title = _extract_title(text)
        doc_id = file_path.stem
        documents.append(
            Document(
                id=doc_id,
                path=str(rel),
                title=title,
                text=text,
                metadata={"sha256_relative_path": sha256_text(str(rel))},
            )
        )
    return documents


def write_run_artifacts(
    artifact_dir: Path,
    config: RagguardConfig,
    dataset_hash: str,
    results: list[ExampleResult],
    aggregate_metrics: dict[str, float],
    prompts: list[dict[str, str]],
) -> None:
    artifact_dir.mkdir(parents=True, exist_ok=True)
    (artifact_dir / "config.yaml").write_text(
        yaml.safe_dump(config_to_jsonable(config), sort_keys=True), encoding="utf-8"
    )
    (artifact_dir / "config.normalized.json").write_text(
        json.dumps(config_to_jsonable(config), indent=2, sort_keys=True),
        encoding="utf-8",
    )
    (artifact_dir / "dataset_hash.txt").write_text(dataset_hash, encoding="utf-8")
    (artifact_dir / "results.json").write_text(
        json.dumps(
            [result.model_dump(mode="json") for result in results], indent=2, sort_keys=True
        ),
        encoding="utf-8",
    )
    (artifact_dir / "aggregate_metrics.json").write_text(
        json.dumps(aggregate_metrics, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    (artifact_dir / "retrieved_contexts.json").write_text(
        json.dumps(
            {
                result.example_id: [
                    chunk.model_dump(mode="json") for chunk in result.retrieved_chunks
                ]
                for result in results
            },
            indent=2,
            sort_keys=True,
        ),
        encoding="utf-8",
    )
    with (artifact_dir / "prompts.jsonl").open("w", encoding="utf-8") as handle:
        for prompt in prompts:
            handle.write(json.dumps(prompt, sort_keys=True) + "\n")


def copy_starter_project(target: Path, force: bool = False) -> list[Path]:
    source_root = Path(__file__).resolve().parents[3]
    created: list[Path] = []
    for relative in [
        "configs/baseline.yaml",
        "configs/experiment.yaml",
        "data/sample_eval.jsonl",
        "docs_sample/refund_policy.md",
        "docs_sample/password_reset.md",
        "docs_sample/account_limits.md",
        "docs_sample/shipping_policy.md",
    ]:
        dst = target / relative
        if dst.exists() and not force:
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        src = source_root / relative
        if src.exists():
            shutil.copyfile(src, dst)
        else:
            dst.write_text(_starter_text(relative), encoding="utf-8")
        created.append(dst)
    for directory in ["reports", ".ragguard"]:
        path = target / directory
        path.mkdir(parents=True, exist_ok=True)
        created.append(path)
    return created


def _starter_text(relative: str) -> str:
    if relative in STARTER_FILES:
        return STARTER_FILES[relative]
    if relative == "configs/baseline.yaml":
        return _config_text("baseline", 700, 100)
    if relative == "configs/experiment.yaml":
        return _config_text("experiment", 450, 50)
    raise FileNotFoundError(relative)


def _config_text(name: str, chunk_size: int, chunk_overlap: int) -> str:
    return f"""name: {name}

dataset:
  path: data/sample_eval.jsonl

documents:
  path: docs_sample
  include: ["*.md", "*.txt"]
  exclude: [".DS_Store"]

chunking:
  strategy: recursive_text
  chunk_size: {chunk_size}
  chunk_overlap: {chunk_overlap}

embedding:
  provider: fake
  model: fake-hash-embedding
  dimensions: 256

vector_store:
  provider: numpy
  persist_path: .ragguard/indexes/{name}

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
  retrieval: [recall_at_k, precision_at_k, mrr]
  answer: [exact_match, contains_expected_answer, faithfulness_heuristic]
  system: [latency, token_count, estimated_cost]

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

pricing:
  generation:
    input_per_1m_tokens_usd: 0.15
    output_per_1m_tokens_usd: 0.60
  embedding:
    per_1m_tokens_usd: 0.02

run:
  continue_on_example_error: true

output:
  artifacts_dir: .ragguard/runs
  save_retrieved_contexts: true
  save_prompts: true
"""


def _extract_title(text: str) -> str | None:
    for line in text.splitlines():
        if line.startswith("#"):
            return line.lstrip("#").strip()
    return None
