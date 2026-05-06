from ragguard.schemas.documents import RetrievedChunk


class NoOpReranker:
    provider = "none"

    def rerank(self, question: str, chunks: list[RetrievedChunk]) -> list[RetrievedChunk]:
        _ = question
        return chunks
