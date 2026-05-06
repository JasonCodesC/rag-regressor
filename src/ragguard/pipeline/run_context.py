from pathlib import Path

from pydantic import BaseModel

from ragguard.config.models import RagguardConfig


class RunContext(BaseModel):
    config: RagguardConfig
    project_root: Path
    run_id: str
    artifact_dir: Path
