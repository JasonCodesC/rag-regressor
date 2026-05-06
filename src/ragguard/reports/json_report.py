import json
from pathlib import Path

from ragguard.schemas.metrics import ComparisonResult
from ragguard.schemas.runs import ExampleResult, Run


def write_run_json(
    run: Run, metrics: dict[str, float], results: list[ExampleResult], out: Path
) -> Path:
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps(
            {
                "run": run.model_dump(mode="json"),
                "metrics": metrics,
                "results": [result.model_dump(mode="json") for result in results],
            },
            indent=2,
            sort_keys=True,
        ),
        encoding="utf-8",
    )
    return out


def write_compare_json(comparison: ComparisonResult, out: Path) -> Path:
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(comparison.model_dump_json(indent=2), encoding="utf-8")
    return out
