"""SQLite run store. Runs are immutable; questions are stored one row each so they can be
queried directly (`SELECT stage, COUNT(*) FROM question_results GROUP BY stage`)."""

from __future__ import annotations

import json
import os
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from .models import QuestionResult, RunResult

SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
    id          TEXT PRIMARY KEY,
    name        TEXT NOT NULL,
    created_at  TEXT NOT NULL,
    config_json TEXT NOT NULL,
    run_json    TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS question_results (
    run_id      TEXT NOT NULL REFERENCES runs(id) ON DELETE CASCADE,
    question_id TEXT NOT NULL,
    stage       TEXT NOT NULL,
    correct     INTEGER NOT NULL,
    gold_rank   INTEGER,
    result_json TEXT NOT NULL,
    PRIMARY KEY (run_id, question_id)
);
CREATE INDEX IF NOT EXISTS idx_qr_stage ON question_results(run_id, stage);
"""


def home() -> Path:
    path = Path(os.environ.get("RETRACE_HOME", ".retrace")).expanduser()
    path.mkdir(parents=True, exist_ok=True)
    return path


def datasets_dir() -> Path:
    path = home() / "datasets"
    path.mkdir(parents=True, exist_ok=True)
    return path


class RunStore:
    def __init__(self, path: str | Path | None = None) -> None:
        self.path = Path(path) if path else home() / "retrace.sqlite3"
        with self._conn() as conn:
            conn.executescript(SCHEMA)

    @contextmanager
    def _conn(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.path)
        conn.execute("PRAGMA foreign_keys = ON")
        try:
            yield conn
            conn.commit()
        finally:
            conn.close()

    def save(self, run: RunResult) -> None:
        body = run.model_dump(mode="json")
        questions = body.pop("questions")
        with self._conn() as conn:
            conn.execute(
                "INSERT INTO runs (id, name, created_at, config_json, run_json) VALUES (?,?,?,?,?)",
                (run.id, run.name, run.created_at, json.dumps(body["config"]), json.dumps(body)),
            )
            conn.executemany(
                "INSERT INTO question_results VALUES (?,?,?,?,?,?)",
                [
                    (run.id, q["id"], q["stage"], int(q["correct"]), q["gold_rank"], json.dumps(q))
                    for q in questions
                ],
            )

    def list(self) -> list[dict]:
        with self._conn() as conn:
            rows = conn.execute("SELECT run_json FROM runs ORDER BY created_at DESC, rowid DESC")
            out = []
            for (raw,) in rows:
                body = json.loads(raw)
                run = RunResult.model_validate({**body, "questions": []})
                summary = run.summary()
                summary["n_questions"] = int(body["metrics"]["passed"] + body["metrics"]["failed"])
                out.append(summary)
            return out

    def resolve(self, ref: str) -> str | None:
        """Accept a full id, an id prefix, a run name, or 'latest' / 'previous'."""
        with self._conn() as conn:
            ids = [
                r[0]
                for r in conn.execute("SELECT id FROM runs ORDER BY created_at DESC, rowid DESC")
            ]
            if ref in ("latest", "previous"):
                idx = 0 if ref == "latest" else 1
                return ids[idx] if len(ids) > idx else None
            if ref in ids:
                return ref
            prefixed = [i for i in ids if i.startswith(ref)]
            if len(prefixed) == 1:
                return prefixed[0]
            named = conn.execute(
                "SELECT id FROM runs WHERE name = ? ORDER BY created_at DESC, rowid DESC LIMIT 1",
                (ref,),
            ).fetchone()
            return named[0] if named else None

    def get(self, ref: str) -> RunResult | None:
        run_id = self.resolve(ref)
        if run_id is None:
            return None
        with self._conn() as conn:
            (raw,) = conn.execute("SELECT run_json FROM runs WHERE id = ?", (run_id,)).fetchone()
            rows = conn.execute(
                "SELECT result_json FROM question_results WHERE run_id = ? ORDER BY rowid",
                (run_id,),
            ).fetchall()
        body = json.loads(raw)
        body["questions"] = [json.loads(r[0]) for r in rows]
        return RunResult.model_validate(body)

    def question(self, run_ref: str, qid: str) -> QuestionResult | None:
        run_id = self.resolve(run_ref)
        with self._conn() as conn:
            row = conn.execute(
                "SELECT result_json FROM question_results WHERE run_id = ? AND question_id = ?",
                (run_id, qid),
            ).fetchone()
        return QuestionResult.model_validate_json(row[0]) if row else None

    def delete(self, ref: str) -> bool:
        run_id = self.resolve(ref)
        if run_id is None:
            return False
        with self._conn() as conn:
            conn.execute("DELETE FROM runs WHERE id = ?", (run_id,))
        return True
