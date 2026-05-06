from collections import Counter
from pathlib import Path

from jinja2 import Environment, PackageLoader, select_autoescape

from ragguard.schemas.metrics import ComparisonResult
from ragguard.schemas.runs import ExampleResult, Run


def _env() -> Environment:
    return Environment(
        loader=PackageLoader("ragguard", "reports/templates"),
        autoescape=select_autoescape(["html", "xml"]),
    )


def render_run_report(
    run: Run,
    config_json: dict[str, object],
    aggregate_metrics: dict[str, float],
    results: list[ExampleResult],
    out: Path,
) -> Path:
    _ = config_json
    out.parent.mkdir(parents=True, exist_ok=True)
    buckets = Counter(result.failure_bucket or "unknown" for result in results)
    worst = [result for result in results if result.failure_bucket != "passed"][:10]
    if not worst:
        worst = results[:10]
    html = (
        _env()
        .get_template("run_report.html.j2")
        .render(
            run=run,
            aggregate_metrics=aggregate_metrics,
            results=results,
            buckets=buckets,
            worst_examples=worst,
        )
    )
    out.write_text(html, encoding="utf-8")
    return out


def render_compare_report(
    comparison: ComparisonResult,
    base_examples: list[ExampleResult],
    candidate_examples: list[ExampleResult],
    out: Path,
) -> Path:
    out.parent.mkdir(parents=True, exist_ok=True)
    base_by_id = {example.example_id: example for example in base_examples}
    candidate_by_id = {example.example_id: example for example in candidate_examples}
    rows = []
    for example_id in sorted(set(base_by_id) | set(candidate_by_id)):
        base = base_by_id.get(example_id)
        candidate = candidate_by_id.get(example_id)
        rows.append(
            {
                "id": example_id,
                "base": base.generated_answer if base else "",
                "candidate": candidate.generated_answer if candidate else "",
                "base_bucket": base.failure_bucket if base else "",
                "candidate_bucket": candidate.failure_bucket if candidate else "",
            }
        )
    html = (
        _env()
        .get_template("compare_report.html.j2")
        .render(comparison=comparison, example_rows=rows)
    )
    out.write_text(html, encoding="utf-8")
    return out
