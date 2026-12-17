"""Locating the evidence for an eval question inside the corpus, and mapping it onto chunks."""

from __future__ import annotations

import re

from .chunking import Chunk
from .documents import Document, EvalItem
from .models import Evidence
from .scoring import contains_answer
from .text import split_sentences, tokenize


def _phrase_pattern(text: str) -> re.Pattern[str]:
    words = [re.escape(w.strip("*_`")) for w in text.split() if w.strip("*_`")]
    return re.compile(r"[\s*_`]+".join(words), re.I)


def locate_evidence(item: EvalItem, docs: list[Document]) -> Evidence | None:
    """Find the gold passage verbatim (whitespace-insensitive); otherwise find the sentence
    that contains the expected answer and best matches the question."""
    if item.gold_passage:
        pattern = _phrase_pattern(item.gold_passage)
        for doc in docs:
            if item.gold_doc and doc.id != item.gold_doc:
                continue
            m = pattern.search(doc.text)
            if m:
                return Evidence(
                    doc_id=doc.id,
                    start=m.start(),
                    end=m.end(),
                    text=doc.text[m.start() : m.end()],
                    source="gold_passage",
                )
    q = set(tokenize(item.question))
    best: tuple[float, Document, int, int] | None = None
    for doc in docs:
        for sent in split_sentences(doc.text):
            if not contains_answer(sent.text, item.expected_answer):
                continue
            overlap = len(q & set(tokenize(sent.text)))
            if best is None or overlap > best[0]:
                best = (overlap, doc, sent.start, sent.end)
    if best is None:
        return None
    _, doc, s, e = best
    return Evidence(doc_id=doc.id, start=s, end=e, text=doc.text[s:e], source="answer_search")


def coverage(chunk: Chunk, ev: Evidence) -> float:
    """Fraction of the evidence span that falls inside the chunk."""
    if chunk.doc_id != ev.doc_id:
        return 0.0
    inter = min(chunk.end, ev.end) - max(chunk.start, ev.start)
    return max(0.0, inter) / max(1, ev.end - ev.start)


def map_evidence(chunks: list[Chunk], ev: Evidence) -> tuple[list[str], list[dict]]:
    """Return (chunks that hold all of the evidence, chunks that hold only part of it)."""
    full, partial = [], []
    for c in chunks:
        cov = coverage(c, ev)
        if cov >= 0.999:
            full.append(c.id)
        elif cov > 0:
            partial.append(
                {
                    "chunk_id": c.id,
                    "coverage": round(cov, 3),
                    "boundary": c.end if c.start <= ev.start else c.start,
                }
            )
    return full, partial
