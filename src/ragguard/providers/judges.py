import re
from typing import Protocol

from pydantic import BaseModel

from ragguard.schemas.documents import RetrievedChunk

STOPWORDS = {
    "the",
    "a",
    "an",
    "and",
    "or",
    "to",
    "of",
    "in",
    "on",
    "for",
    "is",
    "are",
    "can",
    "with",
    "from",
    "their",
    "have",
    "has",
    "be",
    "if",
    "it",
    "that",
    "this",
    "within",
}


class JudgeRequest(BaseModel):
    question: str
    expected_answer: str | None
    generated_answer: str
    contexts: list[RetrievedChunk]


class JudgeResponse(BaseModel):
    faithfulness_score: float | None
    correctness_score: float | None
    hallucination: bool | None
    explanation: str | None


class JudgeProvider(Protocol):
    name: str

    def judge(self, request: JudgeRequest) -> JudgeResponse: ...


class HeuristicJudgeProvider:
    name = "heuristic"

    def judge(self, request: JudgeRequest) -> JudgeResponse:
        context_terms = set(_meaningful_terms(" ".join(chunk.text for chunk in request.contexts)))
        answer_terms = set(_meaningful_terms(request.generated_answer))
        faithfulness = (
            1.0 if not answer_terms else len(answer_terms & context_terms) / len(answer_terms)
        )
        correctness = None
        if request.expected_answer:
            expected_terms = set(_meaningful_terms(request.expected_answer))
            correctness = (
                1.0
                if not expected_terms
                else len(expected_terms & answer_terms) / len(expected_terms)
            )
        hallucination = bool(answer_terms and faithfulness < 0.65)
        return JudgeResponse(
            faithfulness_score=round(faithfulness, 4),
            correctness_score=round(correctness, 4) if correctness is not None else None,
            hallucination=hallucination,
            explanation="heuristic token support check",
        )


def _meaningful_terms(text: str) -> list[str]:
    return [t for t in re.findall(r"[a-z0-9]+", text.lower()) if len(t) > 2 and t not in STOPWORDS]


def build_judge_provider(provider: str) -> JudgeProvider:
    if provider == "heuristic":
        return HeuristicJudgeProvider()
    raise ValueError(f"Unknown judge provider: {provider}")
