from ragguard.providers.embeddings import EmbeddingProvider
from ragguard.schemas.documents import RetrievedChunk

from .vector_store import VectorStore


class Retriever:
    def __init__(
        self,
        embedding_provider: EmbeddingProvider,
        vector_store: VectorStore,
        score_threshold: float | None = None,
    ) -> None:
        self.embedding_provider = embedding_provider
        self.vector_store = vector_store
        self.score_threshold = score_threshold

    def retrieve(self, question: str, top_k: int) -> list[RetrievedChunk]:
        query_vector = self.embedding_provider.embed_query(question)
        results = self.vector_store.search(query_vector, top_k)
        chunks: list[RetrievedChunk] = []
        for rank, result in enumerate(results, start=1):
            if self.score_threshold is not None and result.score < self.score_threshold:
                continue
            chunks.append(
                RetrievedChunk(
                    chunk_id=result.chunk.id,
                    doc_id=result.chunk.doc_id,
                    rank=rank,
                    score=result.score,
                    text=result.chunk.text,
                    metadata=result.chunk.metadata,
                )
            )
        return chunks
