"""Turn a failure pattern into concrete, testable config changes."""

from __future__ import annotations

import math

from .config import RunConfig
from .models import QuestionResult, Suggestion


def _plural(n: int, word: str) -> str:
    return f"{n} {word}{'' if n == 1 else 's'}"


def suggest(cfg: RunConfig, questions: list[QuestionResult]) -> list[Suggestion]:
    failures = [q for q in questions if q.stage != "pass"]
    total = len(failures)
    if not total:
        return []
    by_stage: dict[str, list[QuestionResult]] = {}
    for q in failures:
        by_stage.setdefault(q.stage, []).append(q)
    out: list[Suggestion] = []
    lead = lambda n, stage: f"{n} of {total} failures are {stage}"  # noqa: E731

    ranking = by_stage.get("ranking", [])
    if ranking:
        needed = sorted(q.details.get("needed_k", 0) for q in ranking)
        target = min(needed[max(0, math.ceil(0.75 * len(needed)) - 1)], 10)
        covered = sum(1 for n in needed if n <= target)
        if cfg.rerank.method == "none":
            out.append(
                Suggestion(
                    stage="ranking",
                    impact=len(ranking) + 1,
                    title=f"{lead(len(ranking), 'ranking')}: enable the re-ranker",
                    detail=(
                        "The gold chunk was retrieved but sat below the cutoff (median rank "
                        f"{needed[len(needed) // 2]}). A re-ranker reads query and chunk together "
                        "and promotes focused passages."
                    ),
                    patch={"rerank": {"method": "overlap"}},
                )
            )
        if target > cfg.retrieval.k:
            out.append(
                Suggestion(
                    stage="ranking",
                    impact=covered,
                    title=f"Increase k from {cfg.retrieval.k} to {target}",
                    detail=(
                        f"k={target} would put the gold chunk in context for "
                        f"{covered} of {len(ranking)} ranking failures. Watch generation: more "
                        "context also means more distractors."
                    ),
                    patch={"retrieval": {"k": target}},
                )
            )

    retrieval = by_stage.get("retrieval", [])
    if retrieval:
        if cfg.retrieval.method != "hybrid":
            other = "BM25" if cfg.retrieval.method == "dense" else "dense"
            out.append(
                Suggestion(
                    stage="retrieval",
                    impact=len(retrieval) + 1,
                    title=f"{lead(len(retrieval), 'retrieval misses')}: try hybrid retrieval",
                    detail=(
                        f"{cfg.retrieval.method} alone never surfaced the gold chunk. Fusing it "
                        f"with {other} via reciprocal rank fusion recovers exact-term matches "
                        "(policy names, numbers) that one retriever misses."
                    ),
                    patch={"retrieval": {"method": "hybrid"}},
                )
            )
        else:
            out.append(
                Suggestion(
                    stage="retrieval",
                    impact=len(retrieval),
                    title=f"{lead(len(retrieval), 'retrieval misses')}: widen the candidate pool",
                    detail="Raise candidates so the re-ranker sees more chunks, or add query "
                    "expansion for vocabulary the corpus does not use.",
                    patch={"retrieval": {"candidates": min(cfg.retrieval.candidates * 2, 100)}},
                )
            )

    chunking = by_stage.get("chunking", [])
    if chunking:
        longest = max(q.details.get("evidence_words", 0) for q in chunking)
        if cfg.chunking.strategy != "recursive":
            out.append(
                Suggestion(
                    stage="chunking",
                    impact=len(chunking) + 1,
                    title=f"{lead(len(chunking), 'chunking')}: chunk by headings and paragraphs",
                    detail=(
                        f"{_plural(len(chunking), 'answer')} straddled a chunk boundary. "
                        "Recursive chunking keeps paragraphs whole and carries the section "
                        "heading into each chunk."
                    ),
                    patch={"chunking": {"strategy": "recursive"}},
                )
            )
        if cfg.chunking.strategy == "fixed":
            out.append(
                Suggestion(
                    stage="chunking",
                    impact=len(chunking),
                    title=f"Add {max(longest, 20)} words of chunk overlap",
                    detail=(
                        f"The longest split evidence is {longest} words; an overlap at least that "
                        "long guarantees one chunk holds it whole."
                    ),
                    patch={"chunking": {"overlap": min(max(longest, 20), cfg.chunking.size - 1)}},
                )
            )

    generation = by_stage.get("generation", [])
    if generation:
        unsupported = sum(1 for q in generation if q.details.get("unsupported_spans"))
        if unsupported:
            detail = (
                f"{unsupported} answers contain unsupported claims: tighten the prompt "
                "or lower temperature."
            )
        else:
            detail = (
                "The right chunk was in context but a neighbouring sentence won. Fewer, "
                "better-ranked chunks (re-ranker, lower k) reduce distractors."
            )
        patch: dict = (
            {"generation": {"max_sentences": 2}}
            if cfg.generation.method == "extractive" and cfg.generation.max_sentences == 1
            else {}
        )
        out.append(
            Suggestion(
                stage="generation",
                impact=len(generation),
                title=(
                    f"{lead(len(generation), 'generation')}: "
                    "the context was right, the answer was not"
                ),
                detail=detail,
                patch=patch,
            )
        )

    evals = by_stage.get("eval", [])
    if evals:
        ids = ", ".join(q.id for q in evals)
        out.append(
            Suggestion(
                stage="eval",
                impact=len(evals),
                title=f"{_plural(len(evals), 'eval item')} cannot pass with this corpus",
                detail=(
                    f"Fix or remove {ids}: the expected answer is not in the documents. No "
                    "pipeline change will help these."
                ),
            )
        )
    out.sort(key=lambda s: -s.impact)
    return out
