"""Serializable result models shared by the pipeline, the store, the CLI and the API."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

from .config import RunConfig

Stage = Literal["pass", "chunking", "retrieval", "ranking", "generation", "eval"]
FAILURE_STAGES: tuple[Stage, ...] = ("chunking", "retrieval", "ranking", "generation", "eval")


class Evidence(BaseModel):
    doc_id: str
    start: int
    end: int
    text: str
    source: Literal["gold_passage", "answer_search"]


class RetrievedChunk(BaseModel):
    chunk_id: str
    doc_id: str
    rank: int
    retrieval_rank: int
    score: float
    retrieval_score: float
    start: int
    end: int
    text: str
    heading: str = ""
    in_context: bool
    relevance: Literal["gold", "partial"] | None = None


class AnswerSpanModel(BaseModel):
    text: str
    supported: bool
    support: float
    source: str | None = None


class QuestionResult(BaseModel):
    id: str
    question: str
    expected_answer: str
    gold_passage: str | None = None
    tags: list[str] = Field(default_factory=list)
    answer: str
    correct: bool
    exact_match: float
    f1: float
    faithfulness: float
    answer_spans: list[AnswerSpanModel] = Field(default_factory=list)
    judge_reason: str | None = None
    stage: Stage
    reason: str
    details: dict[str, Any] = Field(default_factory=dict)
    evidence: Evidence | None = None
    gold_chunk_ids: list[str] = Field(default_factory=list)
    partial_chunks: list[dict[str, Any]] = Field(default_factory=list)
    gold_rank: int | None = None
    gold_full_rank: int | None = None
    retrieved: list[RetrievedChunk] = Field(default_factory=list)
    context_ids: list[str] = Field(default_factory=list)
    prompt: str = ""
    timings: dict[str, float] = Field(default_factory=dict)
    recall_at_k: float | None = None
    reciprocal_rank: float | None = None
    ndcg: float | None = None


class Suggestion(BaseModel):
    stage: str
    title: str
    detail: str
    patch: dict[str, Any] = Field(default_factory=dict)
    impact: int = 0


class RunResult(BaseModel):
    id: str
    name: str
    created_at: str
    config: RunConfig
    duration_ms: float
    corpus: dict[str, Any]
    metrics: dict[str, float]
    stage_counts: dict[str, int]
    suggestions: list[Suggestion] = Field(default_factory=list)
    questions: list[QuestionResult] = Field(default_factory=list)

    def summary(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "created_at": self.created_at,
            "config_summary": self.config.summary(),
            "metrics": self.metrics,
            "stage_counts": self.stage_counts,
            "n_questions": len(self.questions),
        }
