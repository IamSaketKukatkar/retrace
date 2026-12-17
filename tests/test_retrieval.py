import numpy as np

from retrace.chunking import chunk_documents
from retrace.config import ChunkingConfig, RetrievalConfig
from retrace.retrieval import build_retriever
from retrace.retrieval.bm25 import BM25Retriever
from retrace.retrieval.hybrid import HybridRetriever


def _chunks(tiny_docs):
    return chunk_documents(tiny_docs, ChunkingConfig(strategy="recursive", size=12))


def test_bm25_prefers_exact_terms(tiny_docs):
    chunks = _chunks(tiny_docs)
    hits = BM25Retriever(chunks).search("international per diem", 3)
    assert "international per diem" in hits[0].chunk.text
    assert [h.rank for h in hits] == [1, 2, 3]
    assert hits[0].score > hits[1].score


def test_bm25_unknown_terms_score_zero(tiny_docs):
    bm = BM25Retriever(_chunks(tiny_docs))
    assert not np.any(bm.scores("zzzz qqqq"))


def test_bm25_idf_is_higher_for_rare_terms(tiny_docs):
    bm = BM25Retriever(_chunks(tiny_docs))
    assert bm.idf["international"] > bm.idf["day"]


def test_dense_lsa_is_deterministic(tiny_docs):
    chunks = _chunks(tiny_docs)
    cfg = RetrievalConfig(method="dense", lsa_dims=4)
    a = [h.chunk.id for h in build_retriever(chunks, cfg).search("sick days", 5)]
    b = [h.chunk.id for h in build_retriever(chunks, cfg).search("sick days", 5)]
    assert a == b


class _Fixed:
    def __init__(self, chunks, order):
        self.chunks, self.order = chunks, order

    def search(self, query, depth):
        from retrace.retrieval.base import ScoredChunk

        return [
            ScoredChunk(self.chunks[i], 1.0, r, r, 1.0)
            for r, i in enumerate(self.order[:depth], start=1)
        ]


def test_hybrid_reciprocal_rank_fusion(tiny_docs):
    chunks = _chunks(tiny_docs)
    a = _Fixed(chunks, [0, 1, 2])
    b = _Fixed(chunks, [2, 1, 0])
    hits = HybridRetriever([a, b], rrf_k=60).search("q", 3)
    # chunk 1 is rank 2 in both lists: 2 / 62 beats 1/61 + 1/63 only marginally less; check math
    scores = {h.chunk.id: h.score for h in hits}
    assert abs(scores[chunks[1].id] - 2 / 62) < 1e-12
    assert abs(scores[chunks[0].id] - (1 / 61 + 1 / 63)) < 1e-12
    assert hits[0].chunk.id in (chunks[0].id, chunks[2].id)
