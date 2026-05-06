from pathlib import Path
from typing import Any

import yaml
from pydantic import ValidationError

from ragguard.config.models import RagguardConfig
from ragguard.exceptions import ConfigError


def load_config(path: str | Path) -> RagguardConfig:
    config_path = Path(path)
    if not config_path.exists():
        raise ConfigError(f"Config file not found: {config_path}")
    try:
        raw = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise ConfigError(f"Invalid YAML in {config_path}: {exc}") from exc
    if not isinstance(raw, dict):
        raise ConfigError("Config must be a YAML mapping")
    try:
        return RagguardConfig.model_validate(raw)
    except ValidationError as exc:
        raise ConfigError(str(exc)) from exc


def config_to_jsonable(config: RagguardConfig) -> dict[str, Any]:
    return config.model_dump(mode="json")
