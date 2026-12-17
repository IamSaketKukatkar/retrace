"""Text utilities shared by every stage: tokenizing, stemming, sentence splitting, normalizing."""

from __future__ import annotations

import re
import string
from dataclasses import dataclass

STOPWORDS = frozenset(
    """
    a about above after again against all am an and any are as at be because been before being
    below between both but by can could did do does doing down during each few for from further
    had has have having he her here hers herself him himself his how i if in into is it its
    itself just me more most my myself no nor not now of off on once only or other our ours
    ourselves out over own same she should so some such than that the their theirs them
    themselves then there these they this those through to too under until up very was we were
    what when where which while who whom why will with would you your yours yourself yourselves
    s t also may must per
    """.split()  # noqa: SIM905
)

_TOKEN_RE = re.compile(r"[a-z0-9]+(?:[.'][a-z0-9]+)*")
_WS_RE = re.compile(r"\s+")


def stem(token: str) -> str:
    """A deliberately small suffix stripper. Predictable beats clever for an eval tool."""
    if len(token) <= 3 or token.isdigit():
        return token
    for suffix, min_len in (("ies", 5), ("ing", 6), ("ed", 5), ("es", 5), ("s", 4)):
        if token.endswith(suffix) and len(token) >= min_len:
            if suffix == "s" and token.endswith(("ss", "us", "is")):
                return token
            if suffix == "ies":
                return token[:-3] + "y"
            if suffix == "es" and not token.endswith(("sses", "xes", "ches", "shes")):
                return token[:-1]
            return token[: -len(suffix)]
    return token


def tokenize(text: str, *, drop_stopwords: bool = True, stemmed: bool = True) -> list[str]:
    """Lowercase word tokens, optionally without stopwords and lightly stemmed."""
    tokens = _TOKEN_RE.findall(text.lower().replace("’", "'"))
    out: list[str] = []
    for tok in tokens:
        tok = tok.removesuffix("'s")
        if drop_stopwords and tok in STOPWORDS:
            continue
        out.append(stem(tok) if stemmed else tok)
    return out


_ARTICLES_RE = re.compile(r"\b(a|an|the)\b")
_PUNCT_TABLE = str.maketrans({c: " " for c in string.punctuation + "“”‘’–—"})


def normalize_answer(text: str) -> str:
    """SQuAD-style normalization: lowercase, strip punctuation and articles, collapse spaces."""
    text = text.lower()
    text = re.sub(r"(?<=\d),(?=\d{3})", "", text)  # 1,500 -> 1500
    text = text.translate(_PUNCT_TABLE)
    text = _ARTICLES_RE.sub(" ", text)
    return _WS_RE.sub(" ", text).strip()


def collapse_ws(text: str) -> str:
    return _WS_RE.sub(" ", text).strip()


@dataclass(frozen=True)
class Span:
    """A piece of text with character offsets into the string it came from."""

    text: str
    start: int
    end: int


_SENT_BOUNDARY = re.compile(r"(?<=[.!?])[\"')\]]*\s+(?=[A-Z0-9\"'(\[*-])")
_ABBREVIATIONS = ("e.g.", "i.e.", "etc.", "vs.", "approx.", "no.", "inc.", "dr.", "mr.", "ms.")


def split_sentences(text: str) -> list[Span]:
    """Split text into sentence spans, keeping character offsets.

    Headings, list items and blank-line-separated blocks are treated as hard breaks.
    """
    spans: list[Span] = []
    for block in re.finditer(r"[^\n]+(?:\n(?![ \t]*\n)(?![ \t]*(?:[-*+]|\d+\.|#)\s)[^\n]+)*", text):
        block_text = block.group(0)
        offset = block.start()
        cursor = 0
        for match in _SENT_BOUNDARY.finditer(block_text):
            candidate = block_text[cursor : match.start()]
            if candidate.lower().endswith(_ABBREVIATIONS):
                continue
            _append_span(spans, block_text, offset, cursor, match.start())
            cursor = match.end()
        _append_span(spans, block_text, offset, cursor, len(block_text))
    return spans


def _append_span(spans: list[Span], block: str, offset: int, start: int, end: int) -> None:
    piece = block[start:end]
    stripped = piece.strip()
    if not stripped:
        return
    lead = len(piece) - len(piece.lstrip())
    s = offset + start + lead
    spans.append(Span(stripped, s, s + len(stripped)))


def is_heading(line: str) -> bool:
    return line.lstrip().startswith("#")


def clean_markup(text: str) -> str:
    """Strip light markdown decoration for display and answer extraction."""
    text = re.sub(r"^\s*#+\s*", "", text)
    text = re.sub(r"^\s*(?:[-*+]|\d+\.)\s+", "", text)
    text = text.replace("**", "").replace("__", "").replace("`", "")
    return text.strip()
