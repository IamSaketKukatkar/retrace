from __future__ import annotations

from .base import Retriever, ScoredChunk


class HybridRetriever:
    """Reciprocal rank fusion: score(d) = sum over retrievers of 1 / (rrf_k + rank(d))."""

    name = "hybrid"

    def __init__(self, retrievers: list[Retriever], rrf_k: int = 60, pool: int = 100) -> None:
        self.retrievers = retrievers
        self.rrf_k = rrf_k
        self.pool = pool

    def search(self, query: str, depth: int) -> list[ScoredChunk]:
        fused: dict[str, float] = {}
        by_id = {}
        for retriever in self.retrievers:
            for hit in retriever.search(query, max(depth, self.pool)):
                by_id[hit.chunk.id] = hit.chunk
                fused[hit.chunk.id] = fused.get(hit.chunk.id, 0.0) + 1.0 / (self.rrf_k + hit.rank)
        order = sorted(fused, key=lambda cid: (-fused[cid], by_id[cid].doc_id, by_id[cid].index))
        return [
            ScoredChunk(by_id[cid], fused[cid], r, r, fused[cid])
            for r, cid in enumerate(order[:depth], start=1)
        ]
