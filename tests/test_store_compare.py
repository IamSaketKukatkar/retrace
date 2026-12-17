from retrace.compare import compare_runs
from retrace.store import RunStore


def test_store_roundtrip(tmp_path, default_run, tuned_run):
    store = RunStore(tmp_path / "runs.sqlite3")
    store.save(default_run)
    store.save(tuned_run)
    assert [r["id"] for r in store.list()] == [tuned_run.id, default_run.id]
    assert store.resolve("latest") == tuned_run.id
    assert store.resolve("previous") == default_run.id
    assert store.resolve(default_run.id[:5]) == default_run.id
    assert store.resolve("baseline") == default_run.id
    got = store.get(default_run.id)
    assert got.metrics == default_run.metrics
    assert [q.stage for q in got.questions] == [q.stage for q in default_run.questions]
    q = store.question(default_run.id, "q21")
    assert q is not None and q.stage == default_run.questions[20].stage
    assert store.delete(default_run.id)
    assert store.get(default_run.id) is None
    assert store.question(default_run.id, "q21") is None


def test_store_is_queryable_with_sql(tmp_path, default_run):
    import sqlite3

    store = RunStore(tmp_path / "runs.sqlite3")
    store.save(default_run)
    con = sqlite3.connect(store.path)
    rows = dict(
        con.execute(
            "SELECT stage, COUNT(*) FROM question_results WHERE run_id = ? GROUP BY stage",
            (default_run.id,),
        ).fetchall()
    )
    assert rows == {k: v for k, v in default_run.stage_counts.items() if v}


def test_compare_reports_fixed_and_broke(default_run, tuned_run):
    forward = compare_runs(default_run, tuned_run)
    backward = compare_runs(tuned_run, default_run)
    assert [r["id"] for r in forward["fixed"]] == [r["id"] for r in backward["broke"]]
    acc = next(m for m in forward["metrics"] if m["key"] == "accuracy")
    assert acc["delta"] > 0
    keys = {d["key"] for d in forward["config_diff"]}
    assert {"chunking.strategy", "retrieval.method", "rerank.method", "retrieval.k"} <= keys
    stages = {s["stage"]: s for s in forward["stages"]}
    assert stages["chunking"]["delta"] == -default_run.stage_counts["chunking"]
