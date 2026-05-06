from typing import Any

from pydantic import BaseModel, Field


class Document(BaseModel):
    id: str
    path: str
    title: str | None = None
    text: str
    metadata: dict[str, Any] = Field(default_factory=dict)


class Chunk(BaseModel):
    id: str
    doc_id: str
    text: str
    start_char: int
    end_char: int
    metadata: dict[str, Any] = Field(default_factory=dict)


class RetrievedChunk(BaseModel):
    chunk_id: str
    doc_id: str
    rank: int
    score: float
    text: str
    metadata: dict[str, Any] = Field(default_factory=dict)
