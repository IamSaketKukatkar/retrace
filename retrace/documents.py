"""Loading a document collection (Markdown, text, PDF, DOCX) and an eval set."""

from __future__ import annotations

import io
import json
import re
from dataclasses import dataclass
from pathlib import Path

from pydantic import BaseModel, Field

SUPPORTED_SUFFIXES = (".md", ".markdown", ".txt", ".pdf", ".docx")
SAMPLE_DIR = Path(__file__).parent / "data" / "sample"


@dataclass(frozen=True)
class Document:
    id: str
    title: str
    text: str


class EvalItem(BaseModel):
    """One eval question. `gold_passage` is optional but makes attribution far more precise."""

    id: str
    question: str
    expected_answer: str
    gold_passage: str | None = None
    gold_doc: str | None = None
    tags: list[str] = Field(default_factory=list)


def _title_from(text: str, fallback: str) -> str:
    for line in text.splitlines():
        if line.startswith("# "):
            return line[2:].strip()
        if line.strip():
            break
    return fallback


def parse_bytes(name: str, data: bytes) -> Document:
    """Parse a single uploaded file into a Document."""
    suffix = Path(name).suffix.lower()
    doc_id = Path(name).stem
    if suffix in (".md", ".markdown", ".txt"):
        text = data.decode("utf-8", errors="replace")
    elif suffix == ".pdf":
        from pypdf import PdfReader

        reader = PdfReader(io.BytesIO(data))
        text = "\n\n".join((page.extract_text() or "").strip() for page in reader.pages)
    elif suffix == ".docx":
        import docx

        document = docx.Document(io.BytesIO(data))
        parts: list[str] = []
        for para in document.paragraphs:
            style = (para.style.name or "").lower() if para.style is not None else ""
            content = para.text.strip()
            if not content:
                continue
            if style.startswith("heading"):
                level = re.sub(r"\D", "", style) or "2"
                parts.append("#" * min(int(level), 6) + " " + content)
            else:
                parts.append(content)
        text = "\n\n".join(parts)
    else:
        raise ValueError(f"Unsupported file type: {name}")
    text = text.replace("\r\n", "\n").strip() + "\n"
    return Document(id=doc_id, title=_title_from(text, doc_id.replace("-", " ").title()), text=text)


def load_corpus(path: str | Path) -> list[Document]:
    """Load every supported file under `path` (sorted, so runs are deterministic)."""
    root = Path(path)
    if root.is_file():
        files = [root]
    else:
        files = sorted(p for p in root.rglob("*") if p.suffix.lower() in SUPPORTED_SUFFIXES)
    if not files:
        raise FileNotFoundError(f"No documents found under {root}")
    return [parse_bytes(p.name, p.read_bytes()) for p in files]


def load_eval_set(path: str | Path) -> list[EvalItem]:
    """Load an eval set from JSONL (one object per line) or a JSON array."""
    raw = Path(path).read_text(encoding="utf-8")
    return parse_eval_text(raw)


def parse_eval_text(raw: str) -> list[EvalItem]:
    raw = raw.strip()
    if raw.startswith("["):
        rows = json.loads(raw)
    else:
        rows = [json.loads(line) for line in raw.splitlines() if line.strip()]
    items: list[EvalItem] = []
    for i, row in enumerate(rows):
        row.setdefault("id", f"q{i + 1:02d}")
        if "answer" in row and "expected_answer" not in row:
            row["expected_answer"] = row.pop("answer")
        items.append(EvalItem.model_validate(row))
    return items
