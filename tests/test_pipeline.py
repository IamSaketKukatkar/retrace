"""The bundled demo is part of the product: pin its behaviour so regressions are loud."""

from retrace.compare import compare_runs
from retrace.config import RunConfig
from retrace.documents import SAMPLE_DIR, load_corpus, load_eval_set
from retrace.pipeline import run_pipeline
from retrace.suggestions import suggest


def test_sample_data_shape():
    docs = load_corpus(SAMPLE_DIR / "corpus")
    items = load_eval_set(SAMPLE_DIR / "eval.jsonl")
    assert len(docs) == 14
    assert sum(len(d.text.split()) for d in docs) > 10_000
    assert len(items) == 45
    assert len({i.id for i in items}) == len(items)


def test_default_config_shows_every_failure_stage(default_run):
    counts = default_run.stage_counts
    assert counts == {
        "pass": 26,
        "chunking": 4,
        "retrieval": 3,
        "ranking": 4,
        "generation": 6,
        "eval": 2,
    }
    assert default_run.metrics["accuracy"] == round(26 / 45, 4)


def test_tuned_config_improves_accuracy(default_run, tuned_run):
    assert tuned_run.metrics["accuracy"] > default_run.metrics["accuracy"] + 0.15
    assert tuned_run.stage_counts["chunking"] == 0
    assert tuned_run.stage_counts["ranking"] == 0
    diff = compare_runs(default_run, tuned_run)
    assert len(diff["fixed"]) >= 8
    assert {r["from"] for r in diff["fixed"]} >= {"chunking", "ranking", "generation", "retrieval"}


def test_runs_are_deterministic(default_cfg, default_run):
    again = run_pipeline(default_cfg)
    assert again.metrics == default_run.metrics
    assert [q.stage for q in again.questions] == [q.stage for q in default_run.questions]
    assert [q.answer for q in again.questions] == [q.answer for q in default_run.questions]


def test_failures_carry_evidence(default_run):
    for q in default_run.questions:
        if q.stage == "eval":
            continue
        assert q.evidence is not None
        assert q.retrieved, q.id
        assert q.context_ids == [r.chunk_id for r in q.retrieved if r.in_context]
        if q.stage == "chunking":
            assert not q.gold_chunk_ids and len(q.partial_chunks) >= 2
        if q.stage == "ranking":
            assert q.gold_rank > default_run.config.retrieval.k
        if q.stage == "generation":
            assert q.gold_rank <= default_run.config.retrieval.k


def test_metrics_are_bounded(default_run):
    for key in ("accuracy", "recall_at_k", "mrr", "ndcg_at_k", "f1", "faithfulness"):
        assert 0.0 <= default_run.metrics[key] <= 1.0


def test_suggestions_target_the_failure_pattern(default_run, default_cfg):
    sugg = suggest(default_cfg, default_run.questions)
    stages = {s.stage for s in sugg}
    assert {"chunking", "retrieval", "ranking", "generation", "eval"} <= stages
    rerank = next(s for s in sugg if s.patch == {"rerank": {"method": "overlap"}})
    assert rerank.title.startswith("4 of 19 failures are ranking")
    assert sugg == sorted(sugg, key=lambda s: -s.impact)


def test_applying_a_suggestion_helps(default_cfg, default_run):
    cfg = RunConfig.model_validate({**default_cfg.model_dump(), "rerank": {"method": "overlap"}})
    run = run_pipeline(cfg)
    assert run.stage_counts["ranking"] < default_run.stage_counts["ranking"]


def test_every_strategy_and_retriever_runs(tiny_docs, tiny_items):
    for strategy in ("fixed", "recursive", "sentence_window"):
        for method in ("bm25", "dense", "hybrid"):
            cfg = RunConfig.model_validate(
                {
                    "chunking": {"strategy": strategy, "size": 20},
                    "retrieval": {"method": method, "k": 2, "lsa_dims": 4},
                    "rerank": {"method": "overlap"},
                    "generation": {"max_sentences": 2},
                }
            )
            run = run_pipeline(cfg, tiny_docs, tiny_items)
            assert len(run.questions) == 3
            assert run.questions[2].stage == "eval"
