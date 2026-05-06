from pathlib import Path

from ragguard.config.loader import load_config
from ragguard.config.validation import validate_project_config
from ragguard.schemas.dataset import load_eval_dataset


def test_baseline_config_and_dataset_validate() -> None:
    config = load_config(Path("configs/baseline.yaml"))
    messages = validate_project_config(config)
    examples = load_eval_dataset("data/sample_eval.jsonl")

    assert config.name == "baseline"
    assert len(examples) == 4
    assert "Found 4 documents" in messages
