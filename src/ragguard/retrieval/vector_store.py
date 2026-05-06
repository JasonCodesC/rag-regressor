from pathlib import Path
from typing import Protocol

import numpy as np
from pydantic import BaseModel

from ragguard.schemas.documents import Chunk


class VectorSearchResult(BaseModel):
    chunk: Chunk
    score: float


class VectorStore(Protocol):
    def add(self, chunks: list[Chunk], vectors: list[list[float]]) -> None: ...

    def search(self, query_vector: list[float], top_k: int) -> list[VectorSearchResult]: ...


class NumpyVectorStore:
    def __init__(self, persist_path: str | Path | None = None) -> None:
        self.persist_path = Path(persist_path) if persist_path else None
        self._chunks: list[Chunk] = []
        self._vectors: np.ndarray = np.empty((0, 0), dtype=np.float64)

    def add(self, chunks: list[Chunk], vectors: list[list[float]]) -> None:
        self._chunks = chunks
        self._vectors = np.asarray(vectors, dtype=np.float64)
        if self.persist_path:
            self.persist()

    def search(self, query_vector: list[float], top_k: int) -> list[VectorSearchResult]:
        if not self._chunks:
            return []
        query = np.asarray(query_vector, dtype=np.float64)
        query_norm = np.linalg.norm(query)
        matrix_norms = np.linalg.norm(self._vectors, axis=1)
        denom = matrix_norms * query_norm
        scores = np.divide(
            self._vectors @ query,
            denom,
            out=np.zeros_like(matrix_norms),
            where=denom != 0,
        )
        indices = np.argsort(scores)[::-1][:top_k]
        return [
            VectorSearchResult(chunk=self._chunks[int(index)], score=float(scores[int(index)]))
            for index in indices
        ]

    def persist(self) -> None:
        if not self.persist_path:
            return
        self.persist_path.mkdir(parents=True, exist_ok=True)
        np.save(self.persist_path / "vectors.npy", self._vectors)
        (self.persist_path / "chunks.json").write_text(
            "[" + ",".join(chunk.model_dump_json() for chunk in self._chunks) + "]",
            encoding="utf-8",
        )
