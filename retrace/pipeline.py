"""Run a config end to end: chunk, index, retrieve, re-rank, generate, score, attribute."""

from __future__ import annotations

import time
import uuid
from datetime import UTC, datetime
from pathlib import Path

from .attribution import attribute
from .chunking import chunk_documents
from .config import RunConfig
from .documents import SAMPLE_DIR, Document, EvalItem, load_corpus, load_eval_set
from .evidence import locate_evidence, map_evidence
from .generation import build_generator
from .lexicon import Lexicon
from .llm import LLMClient
from .metrics import mean, ndcg_at_k, recall_at_k, reciprocal_rank
from .models import FAILURE_STAGES, AnswerSpanModel, QuestionResult, RetrievedChunk, RunResult
from .rerank import build_reranker
from .retrieval import build_retriever
from .scoring import contains_answer, exact_match, faithfulness, llm_judge, token_f1
from .store import datasets_dir
from .suggestions import suggest


def resolve_corpus(name: str) -> Path:
    if name == "sample":
        return SAMPLE_DIR / "corpus"
    ds = datasets_dir() / name / "corpus"
    return ds if ds.exists() else Path(name)


def resolve_eval(name: str) -> Path:
    if name == "sample":
        return SAMPLE_DIR / "eval.jsonl"
    ds = datasets_dir() / name / "eval.jsonl"
    return ds if ds.exists() else Path(name)


def _ms(t0: float) -> float:
    return round((time.perf_counter() - t0) * 1000, 3)


def run_pipeline(
    cfg: RunConfig,
    docs: list[Document] | None = None,
    items: list[EvalItem] | None = None,
) -> RunResult:
    started = time.perf_counter()
    docs = docs if docs is not None else load_corpus(resolve_corpus(cfg.corpus))
    items = items if items is not None else load_eval_set(resolve_eval(cfg.eval_set))

    t0 = time.perf_counter()
    chunks = chunk_documents(docs, cfg.chunking)
    chunk_ms = _ms(t0)
    t0 = time.perf_counter()
    retriever = build_retriever(chunks, cfg.retrieval)
    lexicon = Lexicon(chunks)
    index_ms = _ms(t0)
    reranker = build_reranker(cfg.rerank, lexicon)
    generator = build_generator(cfg.generation, lexicon)
    judge = LLMClient.from_env() if cfg.scoring.judge == "llm" else None
    k, depth = cfg.retrieval.k, cfg.retrieval.candidates

    questions: list[QuestionResult] = []
    for item in items:
        evidence = locate_evidence(item, docs)
        gold_ids, partial = map_evidence(chunks, evidence) if evidence else ([], [])
        gold_set = set(gold_ids)
        partial_set = {p["chunk_id"] for p in partial}

        t0 = time.perf_counter()
        full = retriever.search(item.question, len(chunks))
        retrieve_ms = _ms(t0)
        gold_full_rank = next((h.rank for h in full if h.chunk.id in gold_set), None)
        hits = full[:depth]
        t0 = time.perf_counter()
        if reranker is not None:
            hits = reranker.rerank(item.question, hits)
        rerank_ms = _ms(t0) if reranker is not None else 0.0
        context = [h.chunk for h in hits[:k]]

        t0 = time.perf_counter()
        gen = generator.generate(item.question, context)
        generate_ms = _ms(t0)

        t0 = time.perf_counter()
        em = exact_match(gen.answer, item.expected_answer)
        f1 = token_f1(gen.answer, item.expected_answer)
        correct = (
            bool(em)
            or contains_answer(gen.answer, item.expected_answer)
            or (f1 >= cfg.scoring.f1_threshold)
        )
        judge_reason = None
        if judge is not None:
            correct, judge_reason = llm_judge(
                judge, item.question, item.expected_answer, gen.answer
            )
        faith = faithfulness(gen.answer, context, cfg.scoring.support_threshold)
        score_ms = _ms(t0)

        relevant = gold_set or partial_set
        rel_ranks = [h.rank for h in hits if h.chunk.id in relevant]
        gold_rank = next((h.rank for h in hits if h.chunk.id in gold_set), None)
        retrieved = [
            RetrievedChunk(
                chunk_id=h.chunk.id,
                doc_id=h.chunk.doc_id,
                rank=h.rank,
                retrieval_rank=h.retrieval_rank,
                score=round(h.score, 5),
                retrieval_score=round(h.retrieval_score, 5),
                start=h.chunk.start,
                end=h.chunk.end,
                text=h.chunk.text,
                heading=h.chunk.heading,
                in_context=h.rank <= k,
                relevance="gold"
                if h.chunk.id in gold_set
                else "partial"
                if h.chunk.id in partial_set
                else None,
            )
            for h in hits
        ]
        stage, reason, details = attribute(
            item=item,
            correct=correct,
            evidence=evidence,
            gold_ids=gold_ids,
            partial=partial,
            retrieved=retrieved,
            gold_rank=gold_rank,
            gold_full_rank=gold_full_rank,
            k=k,
            candidates=depth,
            n_chunks=len(chunks),
            faith=faith,
            answer_sources=gen.sources,
        )
        has_ev = evidence is not None and stage != "eval"
        questions.append(
            QuestionResult(
                id=item.id,
                question=item.question,
                expected_answer=item.expected_answer,
                gold_passage=item.gold_passage,
                tags=item.tags,
                answer=gen.answer,
                correct=correct,
                exact_match=em,
                f1=round(f1, 4),
                faithfulness=faith.score,
                answer_spans=[AnswerSpanModel(**vars(s)) for s in faith.spans],
                judge_reason=judge_reason,
                stage=stage,
                reason=reason,
                details=details,
                evidence=evidence,
                gold_chunk_ids=gold_ids,
                partial_chunks=partial,
                gold_rank=gold_rank,
                gold_full_rank=gold_full_rank,
                retrieved=retrieved,
                context_ids=[c.id for c in context],
                prompt=gen.prompt,
                timings={
                    "retrieve": retrieve_ms,
                    "rerank": rerank_ms,
                    "generate": generate_ms,
                    "score": score_ms,
                },
                recall_at_k=recall_at_k(rel_ranks, k) if has_ev else None,
                reciprocal_rank=reciprocal_rank(rel_ranks) if has_ev else None,
                ndcg=ndcg_at_k(rel_ranks, len(relevant), k) if has_ev else None,
            )
        )

    with_ev = [q for q in questions if q.recall_at_k is not None]
    metrics = {
        "accuracy": mean([float(q.correct) for q in questions]),
        "exact_match": mean([q.exact_match for q in questions]),
        "f1": mean([q.f1 for q in questions]),
        "faithfulness": mean([q.faithfulness for q in questions]),
        f"recall_at_{k}": mean([q.recall_at_k or 0.0 for q in with_ev]),
        "recall_at_k": mean([q.recall_at_k or 0.0 for q in with_ev]),
        "mrr": mean([q.reciprocal_rank or 0.0 for q in with_ev]),
        "ndcg_at_k": mean([q.ndcg or 0.0 for q in with_ev]),
        "k": float(k),
        "passed": float(sum(q.correct for q in questions)),
        "failed": float(sum(not q.correct for q in questions)),
    }
    metrics = {key: round(v, 4) for key, v in metrics.items()}
    stage_counts = {s: sum(1 for q in questions if q.stage == s) for s in ("pass", *FAILURE_STAGES)}
    words = [c.n_words for c in chunks]
    return RunResult(
        id=uuid.uuid4().hex[:8],
        name=cfg.name,
        created_at=datetime.now(UTC).isoformat(timespec="seconds"),
        config=cfg,
        duration_ms=_ms(started),
        corpus={
            "documents": len(docs),
            "chunks": len(chunks),
            "words": sum(len(d.text.split()) for d in docs),
            "avg_chunk_words": round(mean([float(w) for w in words]), 1),
            "chunk_ms": chunk_ms,
            "index_ms": index_ms,
            "doc_ids": [d.id for d in docs],
        },
        metrics=metrics,
        stage_counts=stage_counts,
        suggestions=suggest(cfg, questions),
        questions=questions,
    )
