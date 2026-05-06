import re
import string
from collections import Counter

from ragguard.providers.judges import _meaningful_terms
from ragguard.schemas.documents import RetrievedChunk


def normalize_answer(text: str) -> str:
    table = str.maketrans("", "", string.punctuation)
    return re.sub(r"\s+", " ", text.lower().translate(table)).strip()


def exact_match(expected: str | None, generated: str) -> bool | None:
    if expected is None:
        return None
    return normalize_answer(expected) == normalize_answer(generated)


def contains_expected_answer(expected: str | None, generated: str) -> bool | None:
    if expected is None:
        return None
    expected_norm = normalize_answer(expected)
    generated_norm = normalize_answer(generated)
    return expected_norm in generated_norm or generated_norm in expected_norm


def token_overlap_f1(expected: str | None, generated: str) -> float | None:
    if expected is None:
        return None
    expected_tokens = normalize_answer(expected).split()
    generated_tokens = normalize_answer(generated).split()
    if not expected_tokens or not generated_tokens:
        return 0.0
    overlap = sum((Counter(expected_tokens) & Counter(generated_tokens)).values())
    if overlap == 0:
        return 0.0
    precision = overlap / len(generated_tokens)
    recall = overlap / len(expected_tokens)
    return 2 * precision * recall / (precision + recall)


def faithfulness_heuristic(generated: str, contexts: list[RetrievedChunk]) -> float:
    answer_terms = set(_meaningful_terms(generated))
    if not answer_terms:
        return 1.0
    context_terms = set(_meaningful_terms(" ".join(chunk.text for chunk in contexts)))
    return len(answer_terms & context_terms) / len(answer_terms)
