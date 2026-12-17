from __future__ import annotations

from ..chunking import Chunk
from ..config import RetrievalConfig
from .base import Retriever
from .bm25 import BM25Retriever
from .dense import DenseRetriever
from .embeddings import Embedder, FastEmbedEmbedder, LsaEmbedder, OpenAICompatibleEmbedder
from .hybrid import HybridRetriever


def build_embedder(cfg: RetrievalConfig) -> Embedder:
    if cfg.dense_backend == "openai":
        return OpenAICompatibleEmbedder()
    if cfg.dense_backend == "fastembed":
        return FastEmbedEmbedder()
    return LsaEmbedder(cfg.lsa_dims)


def build_retriever(chunks: list[Chunk], cfg: RetrievalConfig) -> Retriever:
    if cfg.method == "bm25":
        return BM25Retriever(chunks, cfg.bm25_k1, cfg.bm25_b)
    dense = DenseRetriever(chunks, build_embedder(cfg))
    if cfg.method == "dense":
        return dense
    return HybridRetriever([BM25Retriever(chunks, cfg.bm25_k1, cfg.bm25_b), dense], cfg.rrf_k)
