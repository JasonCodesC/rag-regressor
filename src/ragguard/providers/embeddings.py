import hashlib
import math
import os
import time
from typing import Protocol

import numpy as np

from ragguard.exceptions import ProviderError


class EmbeddingProvider(Protocol):
    name: str
    dimensions: int

    def embed_texts(self, texts: list[str]) -> list[list[float]]: ...

    def embed_query(self, text: str) -> list[float]: ...


class FakeHashEmbeddingProvider:
    name = "fake"

    def __init__(self, dimensions: int = 256) -> None:
        self.dimensions = dimensions

    def _embed(self, text: str) -> list[float]:
        vector = np.zeros(self.dimensions, dtype=np.float64)
        for token in text.lower().replace("_", " ").split():
            clean = "".join(ch for ch in token if ch.isalnum())
            if not clean:
                continue
            digest = hashlib.sha256(clean.encode("utf-8")).digest()
            idx = int.from_bytes(digest[:4], "big") % self.dimensions
            sign = 1.0 if digest[4] % 2 == 0 else -1.0
            vector[idx] += sign
        norm = float(np.linalg.norm(vector))
        if norm == 0.0:
            return vector.tolist()
        return list((vector / norm).tolist())

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)


class OpenAIEmbeddingProvider:
    name = "openai"

    def __init__(
        self,
        model: str,
        dimensions: int,
        base_url: str | None = None,
        timeout: float = 30.0,
        retries: int = 2,
    ) -> None:
        self.model = model
        self.dimensions = dimensions
        self.base_url = base_url
        self.timeout = timeout
        self.retries = retries
        if not os.getenv("OPENAI_API_KEY"):
            raise ProviderError("OPENAI_API_KEY is required for OpenAI embeddings")
        try:
            from openai import OpenAI
        except Exception as exc:
            raise ProviderError("Install ragguard[openai] to use OpenAI embeddings") from exc
        self._client = OpenAI(base_url=base_url, timeout=timeout)

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        for attempt in range(self.retries + 1):
            try:
                response = self._client.embeddings.create(model=self.model, input=texts)
                return [list(item.embedding) for item in response.data]
            except Exception as exc:
                if attempt == self.retries:
                    raise ProviderError(f"OpenAI embedding request failed: {exc}") from exc
                time.sleep(0.5 * math.pow(2, attempt))
        raise ProviderError("OpenAI embedding request failed")

    def embed_query(self, text: str) -> list[float]:
        return self.embed_texts([text])[0]


def build_embedding_provider(
    provider: str, model: str, dimensions: int, base_url: str | None = None
) -> EmbeddingProvider:
    if provider == "fake":
        return FakeHashEmbeddingProvider(dimensions)
    if provider == "openai":
        return OpenAIEmbeddingProvider(model=model, dimensions=dimensions, base_url=base_url)
    raise ProviderError(f"Unknown embedding provider: {provider}")
