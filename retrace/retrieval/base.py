from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from ..chunking import Chunk


@dataclass
class ScoredChunk:
    chunk: Chunk
    score: float
    rank: int = 0
    retrieval_rank: int = 0
    retrieval_score: float = 0.0


class Retriever(Protocol):
    name: str

    def search(self, query: str, depth: int) -> list[ScoredChunk]: ...


def ranked(chunks: list[Chunk], scores, depth: int) -> list[ScoredChunk]:
    """Sort by score (desc), ties broken by chunk order so results are deterministic."""
    order = sorted(range(len(chunks)), key=lambda i: (-float(scores[i]), i))[:depth]
    out = []
    for rank, i in enumerate(order, start=1):
        s = float(scores[i])
        out.append(ScoredChunk(chunks[i], s, rank, rank, s))
    return out
