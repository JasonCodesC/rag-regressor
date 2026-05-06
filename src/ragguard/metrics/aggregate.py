from statistics import mean, median

from ragguard.metrics.latency import percentile
from ragguard.schemas.runs import ExampleResult


def aggregate_results(results: list[ExampleResult]) -> dict[str, float]:
    values: dict[str, list[float]] = {}
    for result in results:
        for key, value in result.metrics.items():
            if isinstance(value, bool):
                values.setdefault(key, []).append(1.0 if value else 0.0)
            elif isinstance(value, int | float):
                values.setdefault(key, []).append(float(value))
    aggregates: dict[str, float] = {}
    for key, metric_values in values.items():
        if metric_values:
            aggregates[key] = mean(metric_values)
    latencies = [float(r.latency_ms) for r in results if r.error is None]
    if latencies:
        aggregates["latency_p50_ms"] = float(median(latencies))
        p95 = percentile(latencies, 0.95)
        if p95 is not None:
            aggregates["latency_p95_ms"] = float(p95)
    aggregates["estimated_cost_usd"] = sum(r.estimated_cost_usd or 0.0 for r in results)
    aggregates["errors_count"] = float(sum(1 for r in results if r.error))
    aggregates["success_rate"] = (
        0.0 if not results else sum(1 for r in results if not r.error) / len(results)
    )
    return aggregates
