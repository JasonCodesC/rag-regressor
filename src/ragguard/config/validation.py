from pathlib import Path

from ragguard.config.models import RagguardConfig
from ragguard.exceptions import ConfigError
from ragguard.pipeline.artifacts import load_documents
from ragguard.schemas.dataset import load_eval_dataset


def validate_project_config(config: RagguardConfig, project_root: Path = Path(".")) -> list[str]:
    errors: list[str] = []
    dataset_path = project_root / config.dataset.path
    docs_path = project_root / config.documents.path
    if not dataset_path.exists():
        errors.append(f"Dataset file does not exist: {dataset_path}")
    if not docs_path.exists() or not docs_path.is_dir():
        errors.append(f"Documents directory does not exist: {docs_path}")
    if config.embedding.provider not in {"fake", "openai"}:
        errors.append(f"Unknown embedding provider: {config.embedding.provider}")
    if config.generator.provider not in {"fake", "openai_compatible"}:
        errors.append(f"Unknown generator provider: {config.generator.provider}")
    if errors:
        raise ConfigError("; ".join(errors))
    try:
        examples = load_eval_dataset(dataset_path)
    except Exception as exc:
        raise ConfigError(f"Dataset validation failed: {exc}") from exc
    if not examples:
        raise ConfigError("Dataset contains no examples")
    docs = load_documents(docs_path, config.documents.include, config.documents.exclude)
    if not docs:
        raise ConfigError("No documents found for configured include/exclude patterns")
    return [
        f"Config valid: {config.name}",
        f"Loaded {len(examples)} eval examples",
        f"Found {len(docs)} documents",
    ]
