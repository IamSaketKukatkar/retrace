from __future__ import annotations

from ..chunking import Chunk
from .base import ScoredChunk, ranked
from .embeddings import Embedder


class DenseRetriever:
    """Cosine similarity over a numpy matrix. Small corpora do not need a vector database."""

    name = "dense"

    def __init__(self, chunks: list[Chunk], embedder: Embedder) -> None:
        self.chunks = chunks
        self.embedder = embedder
        self.matrix = embedder.fit([c.index_text for c in chunks])

    def scores(self, query: str):
        return self.matrix @ self.embedder.embed_query(query)

    def search(self, query: str, depth: int) -> list[ScoredChunk]:
        return ranked(self.chunks, self.scores(query), depth)
