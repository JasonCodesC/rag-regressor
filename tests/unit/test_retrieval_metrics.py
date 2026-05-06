from pathlib import Path

from ragguard.pipeline.artifacts import load_documents
from ragguard.providers.embeddings import FakeHashEmbeddingProvider
from ragguard.retrieval.chunking import RecursiveTextChunker
from ragguard.retrieval.retriever import Retriever
from ragguard.retrieval.vector_store import NumpyVectorStore


def test_fake_retrieval_finds_refund_doc() -> None:
    documents = load_documents(Path("docs_sample"), ["*.md"], [])
    chunks = RecursiveTextChunker(chunk_size=700, chunk_overlap=100).chunk(documents)
    embeddings = FakeHashEmbeddingProvider(dimensions=128)
    store = NumpyVectorStore()
    store.add(chunks, embeddings.embed_texts([chunk.text for chunk in chunks]))
    retrieved = Retriever(embeddings, store).retrieve(
        "How long do customers have to request a refund?",
        top_k=5,
    )

    assert retrieved
    assert any(chunk.doc_id == "refund_policy" for chunk in retrieved)
