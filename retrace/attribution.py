"""Stage attribution: for a failed question, find the earliest stage that broke.

The checks run in pipeline order, so each verdict is the *first* point where the gold
evidence was lost:

    eval        expected answer is not in the corpus (or not in its own gold passage)
    chunking    no single chunk contains the whole evidence span
    retrieval   no chunk holding the evidence is among the retrieval candidates
    ranking     the evidence was retrieved, but ranked below the top-k cutoff
    generation  the evidence was in the context, yet the answer is wrong
"""

from __future__ import annotations

from typing import Any

from .documents import EvalItem
from .models import Evidence, RetrievedChunk, Stage
from .scoring import Faithfulness, contains_answer


def attribute(
    *,
    item: EvalItem,
    correct: bool,
    evidence: Evidence | None,
    gold_ids: list[str],
    partial: list[dict],
    retrieved: list[RetrievedChunk],
    gold_rank: int | None,
    gold_full_rank: int | None,
    k: int,
    candidates: int,
    n_chunks: int,
    faith: Faithfulness,
    answer_sources: list[str],
) -> tuple[Stage, str, dict[str, Any]]:
    if correct:
        return "pass", "Answer matches the expected answer.", {}

    if evidence is None:
        return (
            "eval",
            (
                "The expected answer does not appear anywhere in the corpus, so no retriever "
                "could have found it. Check the eval item."
            ),
            {"check": "answer_not_in_corpus", "expected": item.expected_answer},
        )
    if evidence.source == "gold_passage" and not contains_answer(
        evidence.text, item.expected_answer
    ):
        return (
            "eval",
            (
                "The gold passage exists but does not contain the expected answer. The eval item "
                "is likely stale or mislabeled."
            ),
            {"check": "answer_not_in_gold_passage", "expected": item.expected_answer},
        )

    if not gold_ids:
        pieces = sorted(partial, key=lambda p: -p["coverage"])
        in_ctx = {r.chunk_id for r in retrieved if r.in_context}
        return (
            "chunking",
            (
                f"The evidence is split across {len(pieces)} chunks "
                f"(largest piece holds {pieces[0]['coverage']:.0%}); no single chunk carries the "
                "full answer."
            ),
            {
                "pieces": pieces,
                "pieces_in_context": [p["chunk_id"] for p in pieces if p["chunk_id"] in in_ctx],
                "evidence_words": len(evidence.text.split()),
            },
        )

    if gold_rank is None:
        top = retrieved[0] if retrieved else None
        return (
            "retrieval",
            (
                f"The gold chunk was not among the top {candidates} retrieval candidates"
                + (f" (it ranked {gold_full_rank} of {n_chunks})." if gold_full_rank else ".")
            ),
            {
                "gold_full_rank": gold_full_rank,
                "candidates": candidates,
                "top_chunk": top.chunk_id if top else None,
            },
        )

    if gold_rank > k:
        return (
            "ranking",
            (
                f"The gold chunk was retrieved at rank {gold_rank}, below the cutoff k={k}, so it "
                "never reached the generator."
            ),
            {"gold_rank": gold_rank, "k": k, "needed_k": gold_rank},
        )

    unsupported = [s.text for s in faith.spans if not s.supported]
    distracted = [s for s in answer_sources if s not in gold_ids]
    if unsupported:
        why = "The answer contains claims not supported by the context."
    elif distracted:
        why = (
            f"The gold chunk was in context at rank {gold_rank}, but the answer was drawn "
            f"from {distracted[0]} instead."
        )
    else:
        why = (
            f"The gold chunk was in context at rank {gold_rank}, but the answer does not "
            "state the expected fact."
        )
    return (
        "generation",
        why,
        {
            "gold_rank": gold_rank,
            "unsupported_spans": unsupported,
            "answer_sources": answer_sources,
            "faithfulness": faith.score,
        },
    )
