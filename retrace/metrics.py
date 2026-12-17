"""Retrieval metrics with binary relevance (a chunk is relevant if it holds the evidence)."""

from __future__ import annotations

import math


def recall_at_k(ranks: list[int], k: int) -> float:
    """1 if any relevant chunk is ranked within k. `ranks` are 1-based ranks of relevant chunks."""
    return float(any(r <= k for r in ranks))


def reciprocal_rank(ranks: list[int]) -> float:
    return 1.0 / min(ranks) if ranks else 0.0


def ndcg_at_k(ranks: list[int], n_relevant: int, k: int) -> float:
    if n_relevant == 0:
        return 0.0
    dcg = sum(1.0 / math.log2(r + 1) for r in ranks if r <= k)
    idcg = sum(1.0 / math.log2(i + 1) for i in range(1, min(n_relevant, k) + 1))
    return dcg / idcg


def mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0
