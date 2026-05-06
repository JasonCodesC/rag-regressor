from ragguard.config.models import RegressionPolicyConfig, ThresholdsConfig
from ragguard.schemas.metrics import ComparisonResult, MetricDelta
from ragguard.utils.ids import make_comparison_id
from ragguard.utils.time import utc_now

LOWER_IS_BETTER = {"latency_p95_ms", "estimated_cost_usd", "errors_count"}


def compare_metrics(
    base_run_id: str,
    candidate_run_id: str,
    base: dict[str, float],
    candidate: dict[str, float],
    thresholds: ThresholdsConfig,
    policy: RegressionPolicyConfig,
) -> ComparisonResult:
    deltas: list[MetricDelta] = []
    for metric in sorted(set(base) | set(candidate)):
        base_value = base.get(metric)
        candidate_value = candidate.get(metric)
        if base_value is None or candidate_value is None:
            deltas.append(_delta(metric, base_value, candidate_value, None, None, "unknown"))
            continue
        absolute = candidate_value - base_value
        relative = None if base_value == 0 else absolute / abs(base_value)
        status = "unchanged"
        lower = metric in LOWER_IS_BETTER
        tolerance = _tolerance(metric, policy)
        if lower:
            if absolute > tolerance:
                status = "regressed"
            elif absolute < -tolerance:
                status = "improved"
        else:
            if absolute < -tolerance:
                status = "regressed"
            elif absolute > tolerance:
                status = "improved"
        deltas.append(_delta(metric, base_value, candidate_value, absolute, relative, status))
    regressions = [delta for delta in deltas if delta.status == "regressed"]
    improvements = [delta for delta in deltas if delta.status == "improved"]
    threshold_failures = _threshold_failures(candidate, thresholds)
    verdict = "fail" if regressions or threshold_failures else "pass"
    return ComparisonResult(
        id=make_comparison_id(base_run_id, candidate_run_id),
        base_run_id=base_run_id,
        candidate_run_id=candidate_run_id,
        verdict=verdict,
        deltas=deltas,
        regressions=regressions,
        improvements=improvements,
        created_at=utc_now(),
    )


def _delta(
    metric: str,
    base_value: float | None,
    candidate_value: float | None,
    absolute: float | None,
    relative: float | None,
    status: str,
) -> MetricDelta:
    direction = "lower_is_better" if metric in LOWER_IS_BETTER else "higher_is_better"
    return MetricDelta(
        metric=metric,
        base_value=base_value,
        candidate_value=candidate_value,
        absolute_delta=absolute,
        relative_delta=relative,
        direction=direction,
        status=status,  # type: ignore[arg-type]
    )


def _tolerance(metric: str, policy: RegressionPolicyConfig) -> float:
    if metric == "faithfulness_heuristic":
        return abs(policy.min_faithfulness_delta)
    if metric == "recall_at_k" or metric.startswith("retrieval_recall"):
        return abs(policy.min_recall_delta)
    return 1e-9


def _threshold_failures(candidate: dict[str, float], thresholds: ThresholdsConfig) -> list[str]:
    failures: list[str] = []
    if candidate.get("recall_at_k", 1.0) < thresholds.retrieval_recall_at_5_min:
        failures.append("retrieval_recall_at_5_min")
    if candidate.get("contains_expected_answer", 1.0) < thresholds.answer_contains_expected_min:
        failures.append("answer_contains_expected_min")
    if candidate.get("faithfulness_heuristic", 1.0) < thresholds.faithfulness_min:
        failures.append("faithfulness_min")
    if candidate.get("latency_p95_ms", 0.0) > thresholds.latency_p95_ms_max:
        failures.append("latency_p95_ms_max")
    if candidate.get("estimated_cost_usd", 0.0) > thresholds.cost_usd_max:
        failures.append("cost_usd_max")
    return failures
