import io
import json

import pytest

from retrace.documents import load_corpus, parse_bytes, parse_eval_text


def test_parse_markdown_and_title():
    doc = parse_bytes("leave-policy.md", b"# Leave Policy\n\nYou get 20 days.\n")
    assert doc.id == "leave-policy" and doc.title == "Leave Policy"


def test_parse_docx_keeps_headings():
    import docx

    d = docx.Document()
    d.add_heading("Security", level=1)
    d.add_paragraph("Passphrases must be at least 14 characters.")
    buf = io.BytesIO()
    d.save(buf)
    doc = parse_bytes("security.docx", buf.getvalue())
    assert doc.text.startswith("# Security")
    assert "14 characters" in doc.text


def test_unsupported_type():
    with pytest.raises(ValueError):
        parse_bytes("image.png", b"...")


def test_parse_eval_jsonl_and_json_array():
    rows = [
        {"question": "Q1?", "answer": "A1"},
        {"id": "x", "question": "Q2?", "expected_answer": "A2"},
    ]
    from_jsonl = parse_eval_text("\n".join(json.dumps(r) for r in rows))
    from_array = parse_eval_text(json.dumps(rows))
    assert [i.id for i in from_jsonl] == ["q01", "x"] == [i.id for i in from_array]
    assert from_jsonl[0].expected_answer == "A1"


def test_load_corpus_errors_on_empty_dir(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_corpus(tmp_path)
