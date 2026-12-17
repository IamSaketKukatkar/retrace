"""Compare two runs: metric deltas, per-stage deltas, and what got fixed or broke."""

from __future__ import annotations

from typing import Any

from .models import FAILURE_STAGES, RunResult

METRIC_KEYS = ("accuracy", "recall_at_k", "mrr", "ndcg_at_k", "f1", "faithfulness")


def _config_diff(a: dict, b: dict, prefix: str = "") -> list[dict[str, Any]]:
    out = []
    for key in sorted(set(a) | set(b)):
        va, vb = a.get(key), b.get(key)
        path = f"{prefix}{key}"
        if isinstance(va, dict) and isinstance(vb, dict):
            out.extend(_config_diff(va, vb, f"{path}."))
        elif va != vb and key != "name":
            out.append({"key": path, "a": va, "b": vb})
    return out


def compare_runs(a: RunResult, b: RunResult) -> dict[str, Any]:
    qa = {q.id: q for q in a.questions}
    qb = {q.id: q for q in b.questions}
    fixed, broke, moved, still = [], [], [], []
    for qid in qa.keys() & qb.keys():
        x, y = qa[qid], qb[qid]
        row = {
            "id": qid,
            "question": x.question,
            "from": x.stage,
            "to": y.stage,
            "rank_a": x.gold_rank,
            "rank_b": y.gold_rank,
        }
        if not x.correct and y.correct:
            fixed.append(row)
        elif x.correct and not y.correct:
            broke.append(row)
        elif not x.correct and x.stage != y.stage:
            moved.append(row)
        elif not x.correct:
            still.append(row)
    order = {qid: i for i, qid in enumerate(qa)}
    for rows in (fixed, broke, moved, still):
        rows.sort(key=lambda r: order.get(r["id"], 0))
    return {
        "a": a.summary(),
        "b": b.summary(),
        "metrics": [
            {
                "key": k,
                "a": a.metrics.get(k, 0.0),
                "b": b.metrics.get(k, 0.0),
                "delta": round(b.metrics.get(k, 0.0) - a.metrics.get(k, 0.0), 4),
            }
            for k in METRIC_KEYS
        ],
        "stages": [
            {
                "stage": s,
                "a": a.stage_counts.get(s, 0),
                "b": b.stage_counts.get(s, 0),
                "delta": b.stage_counts.get(s, 0) - a.stage_counts.get(s, 0),
            }
            for s in FAILURE_STAGES
        ],
        "config_diff": _config_diff(a.config.model_dump(), b.config.model_dump()),
        "fixed": fixed,
        "broke": broke,
        "moved": moved,
        "still_failing": still,
    }
