"""Corpus statistics shared by the offline re-ranker, the extractive answerer and scoring."""

from __future__ import annotations

import math
from collections import Counter

from .chunking import Chunk
from .text import tokenize


class Lexicon:
    def __init__(self, chunks: list[Chunk]) -> None:
        df: Counter[str] = Counter()
        for c in chunks:
            df.update(set(tokenize(c.index_text)))
        self.n = max(1, len(chunks))
        self.idf = {t: math.log(1 + self.n / (1 + d)) for t, d in df.items()}
        self.default_idf = math.log(1 + self.n)

    def weight(self, term: str) -> float:
        return self.idf.get(term, self.default_idf)

    def overlap(self, query_terms: set[str], text_terms: set[str]) -> float:
        """IDF-weighted share of the query that the text covers, in [0, 1]."""
        total = sum(self.weight(t) for t in query_terms)
        if total == 0:
            return 0.0
        return sum(self.weight(t) for t in query_terms & text_terms) / total
