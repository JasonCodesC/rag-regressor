import re
from typing import Protocol

from ragguard.schemas.documents import Chunk, Document
from ragguard.utils.hashing import short_hash


class Chunker(Protocol):
    def chunk(self, documents: list[Document]) -> list[Chunk]: ...


class RecursiveTextChunker:
    def __init__(self, chunk_size: int, chunk_overlap: int) -> None:
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def chunk(self, documents: list[Document]) -> list[Chunk]:
        chunks: list[Chunk] = []
        for document in documents:
            spans = self._split_text(document.text)
            for start, end in spans:
                text = document.text[start:end].strip()
                if not text:
                    continue
                chunk_id = short_hash(f"{document.id}:{start}:{end}:{text}", 16)
                chunks.append(
                    Chunk(
                        id=chunk_id,
                        doc_id=document.id,
                        text=text,
                        start_char=start,
                        end_char=end,
                        metadata={"path": document.path, "title": document.title},
                    )
                )
        return chunks

    def _split_text(self, text: str) -> list[tuple[int, int]]:
        if len(text) <= self.chunk_size:
            return [(0, len(text))]
        boundaries = sorted(
            {
                0,
                len(text),
                *[m.start() for m in re.finditer(r"\n#{1,6}\s+", text)],
                *[m.end() for m in re.finditer(r"\n\s*\n", text)],
                *[m.end() for m in re.finditer(r"(?<=[.!?])\s+", text)],
            }
        )
        spans: list[tuple[int, int]] = []
        start = 0
        while start < len(text):
            max_end = min(len(text), start + self.chunk_size)
            candidates = [b for b in boundaries if start < b <= max_end]
            end = candidates[-1] if candidates else max_end
            if end <= start:
                end = max_end
            spans.append((start, end))
            if end == len(text):
                break
            start = max(0, end - self.chunk_overlap)
        return spans
