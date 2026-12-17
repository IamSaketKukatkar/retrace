"""Chunking strategies. Every chunk keeps character offsets into its source document,
which is what lets attribution prove that an answer was split across a boundary."""

from __future__ import annotations

import re
from dataclasses import dataclass

from .config import ChunkingConfig
from .documents import Document
from .text import Span, split_sentences

_WORD_RE = re.compile(r"\S+")
_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+)$", re.MULTILINE)


@dataclass(frozen=True)
class Chunk:
    id: str
    doc_id: str
    index: int
    start: int
    end: int
    text: str
    heading: str = ""

    @property
    def index_text(self) -> str:
        """Text used for indexing: the heading path gives short chunks their topic."""
        return f"{self.heading}\n{self.text}" if self.heading else self.text

    @property
    def n_words(self) -> int:
        return len(self.text.split())


def chunk_documents(docs: list[Document], cfg: ChunkingConfig) -> list[Chunk]:
    chunks: list[Chunk] = []
    for doc in docs:
        if cfg.strategy == "fixed":
            spans = _fixed(doc.text, cfg.size, cfg.overlap)
            headings = [""] * len(spans)
        elif cfg.strategy == "recursive":
            spans, headings = _recursive(doc.text, cfg.size)
        else:
            spans = _sentence_window(doc.text, cfg.window, cfg.overlap)
            headings = [""] * len(spans)
        for i, (span, heading) in enumerate(zip(spans, headings, strict=True)):
            chunks.append(
                Chunk(
                    id=f"{doc.id}#{i:03d}",
                    doc_id=doc.id,
                    index=i,
                    start=span.start,
                    end=span.end,
                    text=span.text,
                    heading=heading,
                )
            )
    return chunks


def _fixed(text: str, size: int, overlap: int) -> list[Span]:
    """Sliding window over whitespace words. Blind to structure, which is the point."""
    words = list(_WORD_RE.finditer(text))
    step = max(1, size - overlap)
    spans: list[Span] = []
    for i in range(0, len(words), step):
        window = words[i : i + size]
        start, end = window[0].start(), window[-1].end()
        spans.append(Span(text[start:end], start, end))
        if i + size >= len(words):
            break
    return spans


def _sections(text: str) -> list[tuple[str, int, int]]:
    """Split a document into (heading path, start, end) sections at Markdown headings."""
    marks = list(_HEADING_RE.finditer(text))
    sections: list[tuple[str, int, int]] = []
    stack: list[tuple[int, str]] = []
    if not marks or marks[0].start() > 0:
        sections.append(("", 0, marks[0].start() if marks else len(text)))
    for i, m in enumerate(marks):
        level, title = len(m.group(1)), m.group(2).strip()
        stack = [(lvl, t) for lvl, t in stack if lvl < level] + [(level, title)]
        end = marks[i + 1].start() if i + 1 < len(marks) else len(text)
        path = " > ".join(t for _, t in stack)
        sections.append((path, m.end(), end))
    return [(h, s, e) for h, s, e in sections if text[s:e].strip()]


def _recursive(text: str, size: int) -> tuple[list[Span], list[str]]:
    """Headings first, then paragraphs, then sentences: only split what does not fit."""
    spans: list[Span] = []
    headings: list[str] = []
    for heading, s_start, s_end in _sections(text):
        paragraphs = [
            Span(m.group(0), s_start + m.start(), s_start + m.end())
            for m in re.finditer(r"\S(?:.|\n(?![ \t]*\n))*", text[s_start:s_end])
        ]
        units: list[Span] = []
        for para in paragraphs:
            if len(para.text.split()) <= size:
                units.append(para)
            else:
                units.extend(
                    Span(s.text, para.start + s.start, para.start + s.end)
                    for s in split_sentences(para.text)
                )
        buf: list[Span] = []
        count = 0
        for unit in units:
            n = len(unit.text.split())
            if buf and count + n > size:
                spans.append(_merge(text, buf))
                headings.append(heading)
                buf, count = [], 0
            buf.append(unit)
            count += n
        if buf:
            spans.append(_merge(text, buf))
            headings.append(heading)
    return spans, headings


def _merge(text: str, units: list[Span]) -> Span:
    start, end = units[0].start, units[-1].end
    return Span(text[start:end], start, end)


def _sentence_window(text: str, window: int, overlap: int) -> list[Span]:
    sentences = [s for s in split_sentences(text) if not s.text.startswith("#")]
    step = max(1, window - overlap)
    spans: list[Span] = []
    for i in range(0, len(sentences), step):
        group = sentences[i : i + window]
        spans.append(_merge(text, group))
        if i + window >= len(sentences):
            break
    return spans
