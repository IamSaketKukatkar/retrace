"""Each failure stage, produced end to end on a tiny corpus with a config built to break it."""

from retrace.config import RunConfig
from retrace.documents import Document, EvalItem
from retrace.pipeline import run_pipeline

FILLER = " ".join(f"Filler sentence number {i} about office plants and coffee." for i in range(30))
DOC = Document(
    id="policy",
    title="Policy",
    text=(
        "# Bonus\n\n"
        "The bonus target for managers is fifteen percent of base salary in the annual cycle.\n\n"
        "# Plants\n\n" + FILLER + "\n\n"
        "# Parking\n\n"
        "Visitors park in lot C. Employees park in lot B near the loading dock entrance.\n"
    ),
)


def _cfg(**over) -> RunConfig:
    cfg = RunConfig.model_validate(
        {
            "chunking": {"strategy": "recursive", "size": 60},
            "retrieval": {"method": "bm25", "k": 1, "candidates": 3},
        }
    )
    for section, values in over.items():
        setattr(cfg, section, getattr(cfg, section).model_copy(update=values))
    return cfg


def _run(items, **over):
    return {q.id: q for q in run_pipeline(_cfg(**over), [DOC], items).questions}


def test_pass():
    q = _run(
        [
            EvalItem(
                id="p",
                question="What is the bonus target for managers?",
                expected_answer="fifteen percent",
            )
        ]
    )["p"]
    assert q.stage == "pass" and q.correct


def test_eval_issue_when_answer_not_in_corpus():
    q = _run(
        [EvalItem(id="e", question="What is the dental deductible?", expected_answer="50 dollars")]
    )["e"]
    assert q.stage == "eval"
    assert q.details["check"] == "answer_not_in_corpus"


def test_eval_issue_when_gold_passage_contradicts_answer():
    q = _run(
        [
            EvalItem(
                id="e2",
                question="What is the bonus target for managers?",
                expected_answer="ten percent",
                gold_passage="The bonus target for managers is fifteen percent of base salary",
            )
        ]
    )["e2"]
    assert q.stage == "eval"
    assert q.details["check"] == "answer_not_in_gold_passage"


def test_chunking_failure_when_evidence_straddles_a_boundary():
    item = EvalItem(
        id="c",
        question="What is the bonus target for managers?",
        expected_answer="fifteen percent of base salary",
        gold_passage="The bonus target for managers is fifteen percent of base salary",
    )
    q = _run([item], chunking={"strategy": "fixed", "size": 8, "overlap": 0})["c"]
    assert q.stage == "chunking"
    assert len(q.details["pieces"]) == 2
    assert not q.gold_chunk_ids


def _attribute(**over):
    from retrace.attribution import attribute
    from retrace.models import Evidence
    from retrace.scoring import Faithfulness

    args = dict(
        item=EvalItem(id="x", question="q", expected_answer="lot C"),
        correct=False,
        evidence=Evidence(
            doc_id="policy", start=0, end=10, text="in lot C.", source="answer_search"
        ),
        gold_ids=["policy#001"],
        partial=[],
        retrieved=[],
        gold_rank=None,
        gold_full_rank=None,
        k=3,
        candidates=10,
        n_chunks=40,
        faith=Faithfulness(1.0),
        answer_sources=[],
    )
    args.update(over)
    return attribute(**args)


def test_retrieval_miss_when_gold_outside_candidates():
    stage, reason, details = _attribute(gold_rank=None, gold_full_rank=27)
    assert stage == "retrieval"
    assert "27 of 40" in reason
    assert details["gold_full_rank"] == 27


def test_ranking_failure_when_gold_is_below_k():
    stage, _, details = _attribute(gold_rank=6, gold_full_rank=6)
    assert stage == "ranking"
    assert details["needed_k"] == 6


def test_generation_distracted_by_other_chunk():
    stage, reason, details = _attribute(
        gold_rank=2, gold_full_rank=2, answer_sources=["policy#009"]
    )
    assert stage == "generation"
    assert "policy#009" in reason
    assert details["unsupported_spans"] == []


def test_generation_failure_when_gold_in_context():
    item = EvalItem(
        id="g",
        question="Where do visitors park, and where do employees park?",
        expected_answer="lot C",
        gold_passage="Visitors park in lot C.",
    )
    q = _run([item], retrieval={"method": "bm25", "k": 3, "candidates": 5})["g"]
    assert q.stage == "generation", q.reason
    assert q.gold_rank is not None and q.gold_rank <= 3
