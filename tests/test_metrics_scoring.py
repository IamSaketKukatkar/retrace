import math

from retrace.chunking import Chunk
from retrace.metrics import mean, ndcg_at_k, recall_at_k, reciprocal_rank
from retrace.scoring import contains_answer, exact_match, faithfulness, token_f1


def test_recall_and_mrr():
    assert recall_at_k([4], 3) == 0.0
    assert recall_at_k([2, 9], 3) == 1.0
    assert reciprocal_rank([4, 2]) == 0.5
    assert reciprocal_rank([]) == 0.0
    assert mean([]) == 0.0


def test_ndcg():
    assert ndcg_at_k([1], 1, 3) == 1.0
    assert math.isclose(ndcg_at_k([2], 1, 3), 1 / math.log2(3))
    assert ndcg_at_k([5], 1, 3) == 0.0
    assert ndcg_at_k([], 0, 3) == 0.0


def test_answer_scores():
    assert exact_match("The 15 days.", "15 days") == 1.0
    assert token_f1("up to 15 days", "15 days") == 2 * (0.5 * 1.0) / 1.5
    assert token_f1("nothing", "15 days") == 0.0
    assert contains_answer("You get up to 15 days per year.", "15 days")
    assert not contains_answer("You get 115 days.", "15 days")
    assert contains_answer("a limit of 5,000 US dollars", "5000 us dollars")


def _chunk(text):
    return Chunk(id="d#000", doc_id="d", index=0, start=0, end=len(text), text=text)


def test_faithfulness_flags_unsupported_sentences():
    ctx = [_chunk("Every employee receives 10 days of paid sick time per year.")]
    supported = faithfulness("Employees receive 10 days of paid sick time.", ctx)
    assert supported.score == 1.0 and supported.spans[0].supported
    mixed = faithfulness(
        "Employees receive 10 days of sick time. Unused days are paid out in cash.", ctx
    )
    assert [s.supported for s in mixed.spans] == [True, False]
    assert 0 < mixed.score < 1


def test_refusals_count_as_faithful():
    assert (
        faithfulness("I could not find an answer in the context.", [_chunk("Other text.")]).score
        == 1.0
    )
