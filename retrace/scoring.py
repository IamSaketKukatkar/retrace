"""Answer scoring: exact match, token F1, containment, and faithfulness to the context."""

from __future__ import annotations

import json
import re
from collections import Counter
from dataclasses import dataclass, field

from .chunking import Chunk
from .llm import LLMClient
from .text import normalize_answer, split_sentences, tokenize


def exact_match(prediction: str, expected: str) -> float:
    return float(normalize_answer(prediction) == normalize_answer(expected))


def token_f1(prediction: str, expected: str) -> float:
    pred = normalize_answer(prediction).split()
    gold = normalize_answer(expected).split()
    if not pred or not gold:
        return float(pred == gold)
    common = Counter(pred) & Counter(gold)
    same = sum(common.values())
    if same == 0:
        return 0.0
    precision, recall = same / len(pred), same / len(gold)
    return 2 * precision * recall / (precision + recall)


def contains_answer(text: str, expected: str) -> bool:
    """Normalized, word-boundary containment: '15 days' is in 'up to 15 days per year'."""
    gold = normalize_answer(expected)
    return bool(gold) and f" {gold} " in f" {normalize_answer(text)} "


@dataclass
class AnswerSpan:
    text: str
    supported: bool
    support: float
    source: str | None


@dataclass
class Faithfulness:
    score: float
    spans: list[AnswerSpan] = field(default_factory=list)


_REFUSAL = re.compile(r"(cannot|can't|could not|unable to) find|not (in|contain)", re.I)


def faithfulness(answer: str, context: list[Chunk], threshold: float = 0.7) -> Faithfulness:
    """Share of answer content tokens backed by a single context sentence.

    Each answer sentence is matched to the context sentence that covers the largest share of
    its content words; it counts as supported when that share reaches `threshold`.
    """
    sentences = [(c.id, set(tokenize(s.text))) for c in context for s in split_sentences(c.text)]
    spans: list[AnswerSpan] = []
    supported_tokens = total_tokens = 0
    for sent in split_sentences(answer) or []:
        toks = set(tokenize(sent.text))
        if not toks:
            spans.append(AnswerSpan(sent.text, True, 1.0, None))
            continue
        best, source = 0.0, None
        for cid, ctx in sentences:
            share = len(toks & ctx) / len(toks)
            if share > best:
                best, source = share, cid
        ok = best >= threshold or bool(_REFUSAL.search(sent.text))
        spans.append(AnswerSpan(sent.text, ok, round(best, 3), source))
        total_tokens += len(toks)
        supported_tokens += len(toks) if ok else 0
    score = supported_tokens / total_tokens if total_tokens else 1.0
    return Faithfulness(round(score, 3), spans)


def llm_judge(client: LLMClient, question: str, expected: str, answer: str) -> tuple[bool, str]:
    reply = client.chat(
        "You are a strict grader. Decide if the candidate answer states the same fact as the "
        'reference. Reply with JSON only: {"correct": true|false, "reason": "..."}',
        f"Question: {question}\nReference answer: {expected}\nCandidate answer: {answer}",
        max_tokens=120,
    )
    match = re.search(r"\{.*\}", reply, re.S)
    try:
        data = json.loads(match.group(0)) if match else {}
    except json.JSONDecodeError:
        data = {}
    return bool(data.get("correct", False)), str(data.get("reason", reply))[:400]
