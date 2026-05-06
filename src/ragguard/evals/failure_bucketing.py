from ragguard.schemas.dataset import EvalExample
from ragguard.schemas.documents import RetrievedChunk


def classify_failure(
    example: EvalExample,
    retrieved: list[RetrievedChunk],
    generated_answer: str,
    metrics: dict[str, float | int | bool | str | None],
    error: str | None = None,
) -> str:
    if error:
        return "timeout_or_error"
    if not example.expected_answer and not example.gold_doc_ids and not example.gold_chunk_ids:
        return "ambiguous_eval"
    faithfulness = _numeric(metrics.get("faithfulness_heuristic"))
    if metrics.get("contains_expected_answer") is True and faithfulness >= 0.75:
        return "passed"
    gold_doc_ids = set(example.gold_doc_ids)
    gold_chunk_ids = set(example.gold_chunk_ids)
    retrieved_doc_ids = {chunk.doc_id for chunk in retrieved}
    retrieved_chunk_ids = {chunk.chunk_id for chunk in retrieved}
    if gold_doc_ids and not (gold_doc_ids & retrieved_doc_ids):
        return "retrieval_miss"
    if gold_chunk_ids and not (gold_chunk_ids & retrieved_chunk_ids):
        return "retrieval_miss"
    if "i don't know" in generated_answer.lower() and (gold_doc_ids & retrieved_doc_ids):
        return "model_refusal"
    if faithfulness < 0.65:
        return "hallucination"
    if metrics.get("contains_expected_answer") is False and (gold_doc_ids & retrieved_doc_ids):
        return "context_ignored"
    return "wrong_answer"


def _numeric(value: float | int | bool | str | None) -> float:
    if isinstance(value, bool) or value is None or isinstance(value, str):
        return 0.0
    return float(value)
