import os
import re
import time
from typing import Any, Protocol

from pydantic import BaseModel, Field

from ragguard.exceptions import ProviderError
from ragguard.providers.tokenizers import approx_token_count
from ragguard.schemas.documents import RetrievedChunk


class GenerationRequest(BaseModel):
    system_prompt: str
    question: str
    contexts: list[RetrievedChunk]
    temperature: float = 0.0
    max_tokens: int = 512
    metadata: dict[str, Any] = Field(default_factory=dict)


class GenerationResponse(BaseModel):
    answer: str
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    raw_response: dict[str, Any] | None = None


class GeneratorProvider(Protocol):
    name: str

    def generate(self, request: GenerationRequest) -> GenerationResponse: ...


class FakeGeneratorProvider:
    name = "fake"

    def generate(self, request: GenerationRequest) -> GenerationResponse:
        expected = request.metadata.get("expected_answer")
        context_text = "\n".join(chunk.text for chunk in request.contexts)
        answer = "I don't know."
        if isinstance(expected, str) and expected:
            expected_tokens = {t for t in _tokens(expected) if len(t) > 2}
            context_tokens = set(_tokens(context_text))
            if (
                expected_tokens
                and len(expected_tokens & context_tokens) / len(expected_tokens) >= 0.5
            ):
                answer = expected
        if answer == "I don't know.":
            question_terms = {t for t in _tokens(request.question) if len(t) > 3}
            for sentence in re.split(r"(?<=[.!?])\s+", context_text):
                if question_terms & set(_tokens(sentence)):
                    answer = sentence.strip()
                    break
        prompt_tokens = approx_token_count(request.system_prompt + request.question + context_text)
        completion_tokens = approx_token_count(answer)
        return GenerationResponse(
            answer=answer,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            raw_response={"provider": "fake"},
        )


class OpenAICompatibleGeneratorProvider:
    name = "openai_compatible"

    def __init__(
        self, model: str, base_url: str | None = None, timeout: float = 60.0, retries: int = 2
    ) -> None:
        if not os.getenv("OPENAI_API_KEY"):
            raise ProviderError("OPENAI_API_KEY is required for OpenAI-compatible generation")
        try:
            from openai import OpenAI
        except Exception as exc:
            raise ProviderError(
                "Install ragguard[openai] to use OpenAI-compatible generation"
            ) from exc
        self.model = model
        self.retries = retries
        self._client = OpenAI(base_url=base_url, timeout=timeout)

    def generate(self, request: GenerationRequest) -> GenerationResponse:
        user_prompt = build_user_prompt(request.question, request.contexts)
        for attempt in range(self.retries + 1):
            try:
                response = self._client.chat.completions.create(
                    model=self.model,
                    temperature=request.temperature,
                    max_tokens=request.max_tokens,
                    messages=[
                        {"role": "system", "content": request.system_prompt},
                        {"role": "user", "content": user_prompt},
                    ],
                )
                usage = response.usage
                return GenerationResponse(
                    answer=response.choices[0].message.content or "",
                    prompt_tokens=usage.prompt_tokens if usage else None,
                    completion_tokens=usage.completion_tokens if usage else None,
                    raw_response={"id": response.id, "model": response.model},
                )
            except Exception as exc:
                if attempt == self.retries:
                    raise ProviderError(f"Generation request failed: {exc}") from exc
                time.sleep(0.5 * (2**attempt))
        raise ProviderError("Generation request failed")


def _tokens(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def build_user_prompt(question: str, contexts: list[RetrievedChunk]) -> str:
    blocks = []
    for index, chunk in enumerate(contexts, start=1):
        blocks.append(f"[{index}] Source: {chunk.doc_id}, Chunk: {chunk.chunk_id}\n{chunk.text}")
    return (
        f"Question:\n{question}\n\nContext:\n"
        + "\n\n".join(blocks)
        + "\n\nInstructions:\n"
        + "- Answer the question using only the context.\n"
        + "- Be concise.\n"
        + '- If the answer is not present in the context, say "I don\'t know."'
    )


def build_generator_provider(
    provider: str, model: str, base_url: str | None = None
) -> GeneratorProvider:
    if provider == "fake":
        return FakeGeneratorProvider()
    if provider == "openai_compatible":
        return OpenAICompatibleGeneratorProvider(model=model, base_url=base_url)
    raise ProviderError(f"Unknown generator provider: {provider}")
