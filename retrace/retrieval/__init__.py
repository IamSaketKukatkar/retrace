"""Retrievers: BM25 (from scratch), dense embeddings, and hybrid reciprocal rank fusion."""

from .base import Retriever, ScoredChunk
from .factory import build_retriever

__all__ = ["Retriever", "ScoredChunk", "build_retriever"]
