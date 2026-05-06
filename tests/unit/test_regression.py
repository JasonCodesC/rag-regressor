from ragguard.config.models import RegressionPolicyConfig, ThresholdsConfig
from ragguard.metrics.regression import compare_metrics


def test_compare_detects_faithfulness_regression() -> None:
    comparison = compare_metrics(
        "base",
        "candidate",
        {"faithfulness_heuristic": 0.95, "estimated_cost_usd": 0.1},
        {"faithfulness_heuristic": 0.80, "estimated_cost_usd": 0.1},
        ThresholdsConfig(faithfulness_min=0.85),
        RegressionPolicyConfig(),
    )

    assert comparison.verdict == "fail"
    assert any(delta.metric == "faithfulness_heuristic" for delta in comparison.regressions)
