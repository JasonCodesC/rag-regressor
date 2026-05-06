from pathlib import Path

from ragguard.config.loader import load_config
from ragguard.pipeline.runner import run_pipeline
from ragguard.storage.db import create_db_engine, create_session_factory
from ragguard.storage.migrations import init_db
from ragguard.storage.repositories import RagguardRepository


def test_pipeline_persists_and_writes_report(tmp_path: Path) -> None:
    db_url = f"sqlite:///{tmp_path / 'ragguard.sqlite'}"
    output = run_pipeline(load_config("configs/baseline.yaml"), database_url=db_url)

    engine = create_db_engine(db_url)
    init_db(engine)
    with create_session_factory(engine)() as session:
        repo = RagguardRepository(session)
        run = repo.find_run(output.run.id)
        metrics = repo.get_aggregate_metrics(output.run.id)
        examples = repo.get_examples(output.run.id)

    assert run is not None
    assert metrics["recall_at_k"] >= 0.75
    assert len(examples) == 4
    assert (output.artifact_dir / "report.html").exists()
