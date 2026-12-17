"""Run configuration. Every knob that changes pipeline behaviour lives here."""

from __future__ import annotations

import tomllib
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, model_validator


class ChunkingConfig(BaseModel):
    strategy: Literal["fixed", "recursive", "sentence_window"] = "fixed"
    size: int = Field(120, ge=10, le=4000, description="Target chunk size in words.")
    overlap: int = Field(0, ge=0, description="Overlap in words (fixed) or sentences (window).")
    window: int = Field(3, ge=1, le=20, description="Sentences per chunk (sentence_window).")

    @model_validator(mode="after")
    def _check_overlap(self) -> ChunkingConfig:
        if self.strategy == "fixed" and self.overlap >= self.size:
            raise ValueError("chunking.overlap must be smaller than chunking.size")
        if self.strategy == "sentence_window" and self.overlap >= self.window:
            raise ValueError("chunking.overlap must be smaller than chunking.window")
        return self


class RetrievalConfig(BaseModel):
    method: Literal["bm25", "dense", "hybrid"] = "dense"
    k: int = Field(3, ge=1, le=50, description="Chunks sent to the generator.")
    candidates: int = Field(20, ge=1, le=500, description="Retrieval depth before cutoff.")
    dense_backend: Literal["lsa", "openai", "fastembed"] = "lsa"
    lsa_dims: int = Field(64, ge=2, le=1024)
    rrf_k: int = Field(60, ge=1)
    bm25_k1: float = 1.5
    bm25_b: float = 0.75

    @model_validator(mode="after")
    def _check_depth(self) -> RetrievalConfig:
        if self.candidates < self.k:
            self.candidates = self.k
        return self


class RerankConfig(BaseModel):
    method: Literal["none", "overlap", "llm"] = "none"


class GenerationConfig(BaseModel):
    method: Literal["extractive", "llm"] = "extractive"
    max_sentences: int = Field(1, ge=1, le=10)


class ScoringConfig(BaseModel):
    f1_threshold: float = Field(0.6, ge=0, le=1)
    support_threshold: float = Field(0.7, ge=0, le=1)
    judge: Literal["none", "llm"] = "none"


class RunConfig(BaseModel):
    name: str = "baseline"
    corpus: str = "sample"
    eval_set: str = "sample"
    chunking: ChunkingConfig = Field(default_factory=ChunkingConfig)
    retrieval: RetrievalConfig = Field(default_factory=RetrievalConfig)
    rerank: RerankConfig = Field(default_factory=RerankConfig)
    generation: GenerationConfig = Field(default_factory=GenerationConfig)
    scoring: ScoringConfig = Field(default_factory=ScoringConfig)

    def summary(self) -> str:
        c, r = self.chunking, self.retrieval
        size = f"{c.window} sent" if c.strategy == "sentence_window" else f"{c.size}w"
        parts = [f"{c.strategy} {size}/{c.overlap}", f"{r.method} k={r.k}"]
        if self.rerank.method != "none":
            parts.append(f"rerank:{self.rerank.method}")
        parts.append(self.generation.method)
        return " · ".join(parts)


def load_config(path: str | Path) -> RunConfig:
    with open(path, "rb") as fh:
        data = tomllib.load(fh)
    return RunConfig.model_validate(data)
