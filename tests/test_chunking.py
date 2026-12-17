import pytest

from retrace.chunking import chunk_documents
from retrace.config import ChunkingConfig


def _check_offsets(chunks, docs):
    text = {d.id: d.text for d in docs}
    for c in chunks:
        assert text[c.doc_id][c.start : c.end] == c.text


def test_fixed_chunks_have_exact_offsets_and_size(tiny_docs):
    chunks = chunk_documents(tiny_docs, ChunkingConfig(strategy="fixed", size=10, overlap=0))
    _check_offsets(chunks, tiny_docs)
    assert all(c.n_words <= 10 for c in chunks)
    assert len(chunks) == -(-len(tiny_docs[0].text.split()) // 10)


def test_fixed_overlap_repeats_words(tiny_docs):
    chunks = chunk_documents(tiny_docs, ChunkingConfig(strategy="fixed", size=10, overlap=4))
    _check_offsets(chunks, tiny_docs)
    assert chunks[0].text.split()[-4:] == chunks[1].text.split()[:4]


def test_recursive_respects_headings(tiny_docs):
    chunks = chunk_documents(tiny_docs, ChunkingConfig(strategy="recursive", size=40))
    _check_offsets(chunks, tiny_docs)
    headings = [c.heading for c in chunks]
    assert "Leave > Sick time" in headings
    assert "Travel" in headings
    assert all("#" not in c.text for c in chunks)
    sick = next(c for c in chunks if c.heading == "Leave > Sick time")
    assert sick.index_text.startswith("Leave > Sick time\n")


def test_recursive_splits_long_paragraphs_by_sentence(tiny_docs):
    chunks = chunk_documents(tiny_docs, ChunkingConfig(strategy="recursive", size=10))
    _check_offsets(chunks, tiny_docs)
    assert any(c.text == "Sick time is separate." for c in chunks)


def test_sentence_window(tiny_docs):
    chunks = chunk_documents(
        tiny_docs, ChunkingConfig(strategy="sentence_window", window=2, overlap=1)
    )
    _check_offsets(chunks, tiny_docs)
    assert chunks[0].text.startswith("Employees receive 20 days")
    assert "Unused days expire" in chunks[1].text  # overlap of one sentence


def test_overlap_must_be_smaller_than_size():
    with pytest.raises(ValueError):
        ChunkingConfig(strategy="fixed", size=10, overlap=10)
