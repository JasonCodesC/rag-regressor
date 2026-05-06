from ragguard.metrics.answers import contains_expected_answer, exact_match, token_overlap_f1


def test_answer_metrics_normalize_text() -> None:
    expected = "Customers can request a refund within 30 days of purchase."
    generated = "customers can request a refund within 30 days of purchase"

    assert exact_match(expected, generated) is True
    assert contains_expected_answer(expected, generated) is True
    assert token_overlap_f1(expected, generated) == 1.0
