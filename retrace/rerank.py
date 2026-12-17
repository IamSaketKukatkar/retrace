"""Re-rankers reorder the retrieval candidates before the top-k cutoff."""

from __future__ import annotations

import itertools
import re

from .config import RerankConfig
from .lexicon import Lexicon
from .llm import LLMClient
from .retrieval.base import ScoredChunk
from .text import split_sentences, tokenize


def _bigrams(tokens: list[str]) -> set[tuple[str, str]]:
    return set(itertools.pairwise(tokens))


class OverlapReranker:
    """Offline cross-scorer: looks at query and chunk together, like a cross-encoder would.

    score = 0.45 * coverage of the query by the chunk
          + 0.40 * best single-sentence coverage (rewards a focused answer sentence)
          + 0.15 * share of query bigrams found in order
    """

    name = "overlap"

    def __init__(self, lexicon: Lexicon) -> None:
        self.lex = lexicon

    def score(self, query: str, text: str) -> float:
        q_tokens = tokenize(query)
        q = set(q_tokens)
        if not q:
            return 0.0
        coverage = self.lex.overlap(q, set(tokenize(text)))
        best = max(
            (self.lex.overlap(q, set(tokenize(s.text))) for s in split_sentences(text)),
            default=0.0,
        )
        q_bi = _bigrams(q_tokens)
        bigram = len(q_bi & _bigrams(tokenize(text))) / len(q_bi) if q_bi else 0.0
        return 0.45 * coverage + 0.40 * best + 0.15 * bigram

    def rerank(self, query: str, hits: list[ScoredChunk]) -> list[ScoredChunk]:
        scored = [(self.score(query, h.chunk.index_text), h) for h in hits]
        scored.sort(key=lambda x: (-x[0], x[1].retrieval_rank))
        out = []
        for rank, (s, h) in enumerate(scored, start=1):
            out.append(ScoredChunk(h.chunk, s, rank, h.retrieval_rank, h.retrieval_score))
        return out


class LLMReranker:
    """Pointwise relevance grading (0-10) by an optional OpenAI-compatible LLM."""

    name = "llm"

    def __init__(self, client: LLMClient, top_n: int = 20) -> None:
        self.client = client
        self.top_n = top_n

    def rerank(self, query: str, hits: list[ScoredChunk]) -> list[ScoredChunk]:
        head, tail = hits[: self.top_n], hits[self.top_n :]
        graded = []
        for h in head:
            reply = self.client.chat(
                "You grade passage relevance. Reply with a single integer from 0 to 10.",
                f"Question: {query}\n\nPassage:\n{h.chunk.text}\n\nRelevance (0-10):",
                max_tokens=4,
            )
            m = re.search(r"\d+", reply)
            graded.append((float(m.group()) if m else 0.0, h))
        graded.sort(key=lambda x: (-x[0], x[1].retrieval_rank))
        ordered = [(s, h) for s, h in graded] + [(-1.0, h) for h in tail]
        return [
            ScoredChunk(h.chunk, s, r, h.retrieval_rank, h.retrieval_score)
            for r, (s, h) in enumerate(ordered, start=1)
        ]


def build_reranker(cfg: RerankConfig, lexicon: Lexicon):
    if cfg.method == "overlap":
        return OverlapReranker(lexicon)
    if cfg.method == "llm":
        return LLMReranker(LLMClient.from_env())
    return None
