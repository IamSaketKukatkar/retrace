"""Answer generation: an offline extractive answerer, or an optional LLM."""

from __future__ import annotations

import re
from dataclasses import dataclass

from .chunking import Chunk
from .config import GenerationConfig
from .lexicon import Lexicon
from .llm import LLMClient
from .text import clean_markup, split_sentences, tokenize

# Questions that ask for a quantity, a duration or a deadline: prefer sentences with a number.
_QUANTITY_Q = re.compile(
    r"\b(how (many|much|long|often|soon|fast|quickly|large|big)|when|within what|limit|maximum|"
    r"minimum|rate|stipend|allowance|budget|bonus|per diem|hours|price|cost|percent)\b",
    re.I,
)


@dataclass
class Generation:
    answer: str
    prompt: str
    sources: list[str]  # chunk ids the answer was drawn from (extractive) or given (llm)


def context_block(chunks: list[Chunk]) -> str:
    return "\n\n".join(f"[{i}] ({c.id})\n{c.text}" for i, c in enumerate(chunks, start=1))


class ExtractiveGenerator:
    """Picks the context sentence(s) that best cover the question.

    Deterministic and offline. Like a real generator it can be distracted: when the gold
    passage is in context but a neighbouring sentence matches the question better, it answers
    from the wrong sentence. That is a generation failure, and attribution will say so.
    """

    name = "extractive"

    def __init__(self, lexicon: Lexicon, max_sentences: int = 1) -> None:
        self.lex = lexicon
        self.max_sentences = max_sentences

    def generate(self, question: str, chunks: list[Chunk]) -> Generation:
        q = set(tokenize(question))
        numeric = bool(_QUANTITY_Q.search(question))
        candidates: list[tuple[float, int, str, str]] = []
        seen: set[str] = set()
        for ci, chunk in enumerate(chunks):
            prev: set[str] = set()
            for si, sent in enumerate(split_sentences(chunk.text)):
                if sent.text.lstrip().startswith("#"):
                    prev = set(tokenize(sent.text))
                    continue
                text = clean_markup(sent.text)
                terms = set(tokenize(text))
                local_context, prev = prev, terms
                if len(text.split()) < 4 or text in seen:
                    continue
                seen.add(text)
                # Mostly the sentence itself, partly its lead-in: "For most roles it is 4 weeks"
                # only answers a notice-period question because of the sentence before it.
                score = 0.75 * self.lex.overlap(q, terms) + 0.25 * self.lex.overlap(
                    q, terms | local_context
                )
                if numeric and re.search(r"\d", text):
                    score += 0.15
                candidates.append((score, ci * 1000 + si, text, chunk.id))
        candidates.sort(key=lambda x: (-x[0], x[1]))
        picked = candidates[: self.max_sentences]
        answer = " ".join(p[2] for p in picked) or "I could not find an answer in the context."
        prompt = f"Question: {question}\n\nContext:\n{context_block(chunks)}"
        return Generation(answer, prompt, list(dict.fromkeys(p[3] for p in picked)))


SYSTEM_PROMPT = (
    "Answer the question using only the numbered context passages. Be concise: one or two "
    "sentences. If the context does not contain the answer, say you cannot find it."
)


class LLMGenerator:
    name = "llm"

    def __init__(self, client: LLMClient) -> None:
        self.client = client

    def generate(self, question: str, chunks: list[Chunk]) -> Generation:
        prompt = f"Context:\n{context_block(chunks)}\n\nQuestion: {question}\nAnswer:"
        answer = self.client.chat(SYSTEM_PROMPT, prompt)
        return Generation(answer, f"{SYSTEM_PROMPT}\n\n{prompt}", [c.id for c in chunks])


def build_generator(cfg: GenerationConfig, lexicon: Lexicon):
    if cfg.method == "llm":
        return LLMGenerator(LLMClient.from_env())
    return ExtractiveGenerator(lexicon, cfg.max_sentences)
