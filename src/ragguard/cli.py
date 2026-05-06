import json
from pathlib import Path
from typing import Annotated

import typer

from ragguard.config.loader import load_config
from ragguard.config.models import RagguardConfig
from ragguard.config.validation import validate_project_config
from ragguard.exceptions import RagguardError
from ragguard.logging_config import configure_logging
from ragguard.metrics.regression import compare_metrics
from ragguard.pipeline.artifacts import copy_starter_project
from ragguard.pipeline.runner import run_pipeline
from ragguard.reports.html import render_compare_report, render_run_report
from ragguard.storage.db import create_db_engine, create_session_factory
from ragguard.storage.migrations import init_db
from ragguard.storage.repositories import RagguardRepository
from ragguard.version import __version__

app = typer.Typer(help="RAGGuard regression testing for RAG/LLM applications.")


def _repo() -> RagguardRepository:
    engine = create_db_engine()
    init_db(engine)
    return RagguardRepository(create_session_factory(engine)())


@app.callback()
def main(
    verbose: Annotated[bool, typer.Option("--verbose", help="Enable debug logs.")] = False,
    quiet: Annotated[bool, typer.Option("--quiet", help="Only show errors.")] = False,
) -> None:
    configure_logging(verbose=verbose, quiet=quiet)


@app.command()
def version() -> None:
    typer.echo(__version__)


@app.command()
def init(
    target: Annotated[Path, typer.Option("--target", help="Directory to initialize.")] = Path("."),
    force: Annotated[
        bool, typer.Option("--force", help="Overwrite existing starter files.")
    ] = False,
) -> None:
    created = copy_starter_project(target, force=force)
    typer.echo(f"Initialized RAGGuard project at {target}")
    typer.echo(f"Created or ensured {len(created)} paths")
    typer.echo("Next steps:")
    typer.echo("  ragguard validate --config configs/baseline.yaml")
    typer.echo("  ragguard run --config configs/baseline.yaml")


@app.command()
def validate(config: Annotated[Path, typer.Option("--config", exists=True)]) -> None:
    try:
        loaded = load_config(config)
        for line in validate_project_config(loaded, Path(".")):
            typer.echo(line)
    except RagguardError as exc:
        typer.echo(f"Validation failed: {exc}", err=True)
        raise typer.Exit(1) from exc


@app.command()
def run(
    config: Annotated[Path, typer.Option("--config", exists=True)],
    name: Annotated[str | None, typer.Option("--name")] = None,
    limit: Annotated[int | None, typer.Option("--limit", min=1)] = None,
    fail_on_threshold: Annotated[bool, typer.Option("--fail-on-threshold")] = False,
    output_json: Annotated[bool, typer.Option("--output-json")] = False,
) -> None:
    loaded = load_config(config)
    typer.echo("RAGGuard run started")
    output = run_pipeline(loaded, name=name, limit=limit)
    if output_json:
        typer.echo(
            json.dumps({"run_id": output.run.id, "metrics": output.aggregate_metrics}, indent=2)
        )
    else:
        typer.echo(f"Run succeeded: {output.run.id}")
        typer.echo("Aggregate metrics:")
        for metric, value in sorted(output.aggregate_metrics.items()):
            typer.echo(f"{metric}: {value:.4f}")
        typer.echo(f"Artifacts: {output.artifact_dir}")
    if fail_on_threshold and _threshold_failed(loaded, output.aggregate_metrics):
        raise typer.Exit(1)


@app.command("list-runs")
def list_runs() -> None:
    runs = _repo().list_runs()
    typer.echo(f"{'Run ID':30} {'Name':14} {'Status':10} Created")
    for run_item in runs:
        created = f"{run_item.started_at:%Y-%m-%d %H:%M}"
        typer.echo(f"{run_item.id[:30]:30} {run_item.name[:14]:14} {run_item.status:10} {created}")


@app.command()
def show(run: Annotated[str, typer.Option("--run")]) -> None:
    repo = _repo()
    run_item = repo.find_run(run)
    if not run_item:
        typer.echo(f"Run not found: {run}", err=True)
        raise typer.Exit(1)
    typer.echo(f"Run: {run_item.id}")
    typer.echo(f"Name: {run_item.name}")
    typer.echo(f"Status: {run_item.status}")
    typer.echo("Metrics:")
    for metric, value in sorted(repo.get_aggregate_metrics(run).items()):
        typer.echo(f"  {metric}: {value:.4f}")
    failed = [example for example in repo.get_examples(run) if example.failure_bucket != "passed"]
    if failed:
        typer.echo("Failed examples:")
        for example in failed[:20]:
            typer.echo(f"  {example.example_id}: {example.failure_bucket}")


@app.command()
def compare(
    base: Annotated[str, typer.Option("--base")],
    candidate: Annotated[str, typer.Option("--candidate")],
    as_json: Annotated[bool, typer.Option("--json")] = False,
    fail_on_regression: Annotated[bool, typer.Option("--fail-on-regression")] = False,
) -> None:
    repo = _repo()
    base_run = repo.find_run(base)
    candidate_run = repo.find_run(candidate)
    if not base_run or not candidate_run:
        typer.echo("Base or candidate run not found", err=True)
        raise typer.Exit(1)
    config = RagguardConfig.model_validate(repo.get_config_json(candidate_run.id))
    comparison = compare_metrics(
        base_run.id,
        candidate_run.id,
        repo.get_aggregate_metrics(base_run.id),
        repo.get_aggregate_metrics(candidate_run.id),
        config.thresholds,
        config.regression_policy,
    )
    repo.save_comparison(comparison)
    if as_json:
        typer.echo(comparison.model_dump_json(indent=2))
    else:
        typer.echo(f"Comparison: {base_run.name} -> {candidate_run.name}")
        for delta in comparison.deltas:
            typer.echo(
                f"{delta.metric}: {delta.base_value} -> {delta.candidate_value} ({delta.status})"
            )
        typer.echo(f"Verdict: {comparison.verdict.upper()}")
        if comparison.regressions:
            typer.echo("Regression warnings:")
            for delta in comparison.regressions:
                typer.echo(f"- {delta.metric}")
    if fail_on_regression and comparison.verdict == "fail":
        raise typer.Exit(1)


@app.command()
def report(
    run: Annotated[str | None, typer.Option("--run")] = None,
    base: Annotated[str | None, typer.Option("--base")] = None,
    candidate: Annotated[str | None, typer.Option("--candidate")] = None,
    out: Annotated[Path, typer.Option("--out")] = Path("reports/report.html"),
) -> None:
    repo = _repo()
    if run:
        run_item = repo.find_run(run)
        if not run_item:
            typer.echo(f"Run not found: {run}", err=True)
            raise typer.Exit(1)
        render_run_report(
            run_item,
            repo.get_config_json(run_item.id) or {},
            repo.get_aggregate_metrics(run_item.id),
            repo.get_examples(run_item.id),
            out,
        )
        typer.echo(f"Wrote {out}")
        return
    if base and candidate:
        base_run = repo.find_run(base)
        candidate_run = repo.find_run(candidate)
        if not base_run or not candidate_run:
            typer.echo("Base or candidate run not found", err=True)
            raise typer.Exit(1)
        config = RagguardConfig.model_validate(repo.get_config_json(candidate_run.id))
        comparison = compare_metrics(
            base_run.id,
            candidate_run.id,
            repo.get_aggregate_metrics(base_run.id),
            repo.get_aggregate_metrics(candidate_run.id),
            config.thresholds,
            config.regression_policy,
        )
        repo.save_comparison(comparison)
        render_compare_report(
            comparison, repo.get_examples(base_run.id), repo.get_examples(candidate_run.id), out
        )
        typer.echo(f"Wrote {out}")
        return
    typer.echo("Provide either --run or both --base and --candidate", err=True)
    raise typer.Exit(1)


@app.command()
def ci(
    base: Annotated[str, typer.Option("--base")],
    candidate: Annotated[str, typer.Option("--candidate")],
) -> None:
    compare(base=base, candidate=candidate, fail_on_regression=True)


def _threshold_failed(config: RagguardConfig, metrics: dict[str, float]) -> bool:
    return (
        metrics.get("recall_at_k", 1.0) < config.thresholds.retrieval_recall_at_5_min
        or metrics.get("contains_expected_answer", 1.0)
        < config.thresholds.answer_contains_expected_min
        or metrics.get("faithfulness_heuristic", 1.0) < config.thresholds.faithfulness_min
        or metrics.get("latency_p95_ms", 0.0) > config.thresholds.latency_p95_ms_max
        or metrics.get("estimated_cost_usd", 0.0) > config.thresholds.cost_usd_max
    )
