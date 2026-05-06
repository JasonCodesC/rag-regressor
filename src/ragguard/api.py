import logging
import os
import uuid
from collections.abc import Generator
from pathlib import Path
from typing import Annotated, Any

from fastapi import Depends, FastAPI, Header, HTTPException, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from ragguard.config.loader import load_config
from ragguard.config.models import RagguardConfig
from ragguard.metrics.regression import compare_metrics
from ragguard.pipeline.runner import run_pipeline
from ragguard.reports.html import render_compare_report, render_run_report
from ragguard.storage.db import create_db_engine, create_session_factory
from ragguard.storage.migrations import init_db
from ragguard.storage.repositories import RagguardRepository
from ragguard.version import __version__

logger = logging.getLogger(__name__)
API_DATABASE_URL = os.getenv(
    "RAGGUARD_DATABASE_URL",
    f"sqlite:///{Path('.ragguard/ragguard.sqlite').resolve()}",
)
engine = create_db_engine(API_DATABASE_URL)
init_db(engine)
SessionFactory = create_session_factory(engine)

app = FastAPI(title="RAGGuard API", version=__version__)
app.add_middleware(
    CORSMiddleware,
    allow_origins=[],
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


@app.middleware("http")
async def request_id_middleware(request: Request, call_next):  # type: ignore[no-untyped-def]
    request_id = request.headers.get("x-request-id", str(uuid.uuid4()))
    try:
        response = await call_next(request)
    except Exception:
        logger.exception("request failed", extra={"request_id": request_id})
        raise
    response.headers["x-request-id"] = request_id
    return response


def get_session() -> Generator[Session]:
    with SessionFactory() as session:
        yield session


def get_repo(session: Annotated[Session, Depends(get_session)]) -> RagguardRepository:
    return RagguardRepository(session)


class RunCreateRequest(BaseModel):
    config_path: str
    name: str | None = None
    limit: int | None = Field(default=None, ge=1)


class RunCreateResponse(BaseModel):
    run_id: str
    status: str


class CompareRequest(BaseModel):
    base_run_id: str
    candidate_run_id: str


@app.get("/health")
def health(x_request_id: Annotated[str | None, Header()] = None) -> dict[str, str | None]:
    return {"status": "ok", "request_id": x_request_id}


@app.get("/version")
def version() -> dict[str, str]:
    return {"version": __version__}


@app.post("/runs", response_model=RunCreateResponse, status_code=202)
def create_run(payload: RunCreateRequest) -> RunCreateResponse:
    config_path = Path(payload.config_path)
    if config_path.is_absolute() or ".." in config_path.parts:
        raise HTTPException(status_code=400, detail={"error": "invalid config path"})
    try:
        output = run_pipeline(
            load_config(config_path),
            name=payload.name,
            limit=payload.limit,
            database_url=API_DATABASE_URL,
        )
    except Exception as exc:
        raise HTTPException(status_code=400, detail={"error": str(exc)}) from exc
    return RunCreateResponse(run_id=output.run.id, status=output.run.status)


@app.get("/runs")
def list_runs(
    repo: Annotated[RagguardRepository, Depends(get_repo)],
    limit: int = 100,
    offset: int = 0,
) -> list[dict[str, Any]]:
    return [run.model_dump(mode="json") for run in repo.list_runs(limit=limit, offset=offset)]


@app.get("/runs/{run_id}")
def get_run(run_id: str, repo: Annotated[RagguardRepository, Depends(get_repo)]) -> dict[str, Any]:
    run = repo.find_run(run_id)
    if not run:
        raise HTTPException(status_code=404, detail={"error": "run not found"})
    return run.model_dump(mode="json")


@app.get("/runs/{run_id}/examples")
def get_examples(
    run_id: str,
    repo: Annotated[RagguardRepository, Depends(get_repo)],
    limit: int = 100,
    offset: int = 0,
) -> list[dict[str, Any]]:
    return [
        example.model_dump(mode="json")
        for example in repo.get_examples(run_id, limit=limit, offset=offset)
    ]


@app.get("/runs/{run_id}/metrics")
def get_metrics(
    run_id: str, repo: Annotated[RagguardRepository, Depends(get_repo)]
) -> dict[str, float]:
    metrics = repo.get_aggregate_metrics(run_id)
    if not metrics:
        raise HTTPException(status_code=404, detail={"error": "metrics not found"})
    return metrics


@app.post("/compare")
def create_comparison(
    payload: CompareRequest, repo: Annotated[RagguardRepository, Depends(get_repo)]
) -> dict[str, Any]:
    base = repo.find_run(payload.base_run_id)
    candidate = repo.find_run(payload.candidate_run_id)
    if not base or not candidate:
        raise HTTPException(status_code=404, detail={"error": "run not found"})
    config = RagguardConfig.model_validate(repo.get_config_json(candidate.id))
    comparison = compare_metrics(
        base.id,
        candidate.id,
        repo.get_aggregate_metrics(base.id),
        repo.get_aggregate_metrics(candidate.id),
        config.thresholds,
        config.regression_policy,
    )
    repo.save_comparison(comparison)
    return comparison.model_dump(mode="json")


@app.get("/compare/{comparison_id}")
def get_comparison(
    comparison_id: str, repo: Annotated[RagguardRepository, Depends(get_repo)]
) -> dict[str, Any]:
    comparison = repo.get_comparison(comparison_id)
    if not comparison:
        raise HTTPException(status_code=404, detail={"error": "comparison not found"})
    return comparison.model_dump(mode="json")


@app.get("/reports/run/{run_id}")
def get_run_report(run_id: str, repo: Annotated[RagguardRepository, Depends(get_repo)]) -> Response:
    run = repo.find_run(run_id)
    if not run:
        raise HTTPException(status_code=404, detail={"error": "run not found"})
    path = Path(".ragguard/api_reports") / f"{run.id}.html"
    render_run_report(
        run,
        repo.get_config_json(run.id) or {},
        repo.get_aggregate_metrics(run.id),
        repo.get_examples(run.id),
        path,
    )
    return Response(path.read_text(encoding="utf-8"), media_type="text/html")


@app.get("/reports/compare/{comparison_id}")
def get_compare_report(
    comparison_id: str, repo: Annotated[RagguardRepository, Depends(get_repo)]
) -> Response:
    comparison = repo.get_comparison(comparison_id)
    if not comparison:
        raise HTTPException(status_code=404, detail={"error": "comparison not found"})
    path = Path(".ragguard/api_reports") / f"{comparison.id}.html"
    render_compare_report(
        comparison,
        repo.get_examples(comparison.base_run_id),
        repo.get_examples(comparison.candidate_run_id),
        path,
    )
    return Response(path.read_text(encoding="utf-8"), media_type="text/html")
