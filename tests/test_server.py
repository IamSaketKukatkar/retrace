import io
import json
import re

import pytest
from fastapi.testclient import TestClient

from retrace.server import create_app
from retrace.store import RunStore


@pytest.fixture
def client(tmp_path):
    app = create_app(RunStore(tmp_path / "runs.sqlite3"), seed=False)
    with TestClient(app) as c:
        yield c


def test_index_has_strict_csp_with_script_hash(client):
    res = client.get("/")
    assert res.status_code == 200
    csp = res.headers["content-security-policy"]
    assert "script-src 'self' 'sha256-" in csp
    assert "unsafe-eval" not in csp
    assert "<script>" in res.text and 'id="theme-toggle"' in res.text


def test_static_assets(client):
    assert client.get("/static/app.js").status_code == 200
    assert client.get("/static/app.css").status_code == 200
    assert client.get("/favicon.svg").status_code == 200


def test_run_lifecycle(client):
    assert client.get("/api/runs").json() == []
    meta = client.get("/api/meta").json()
    cfg = meta["presets"]["default"]
    created = client.post("/api/runs", json=cfg)
    assert created.status_code == 201
    run_id = created.json()["id"]
    run = client.get(f"/api/runs/{run_id}").json()
    assert run["stage_counts"]["chunking"] == 4
    assert "text" not in run["questions"][0]["retrieved"][0]
    detail = client.get(f"/api/runs/{run_id}/questions/q21").json()
    assert detail["question"]["retrieved"][0]["text"]
    assert detail["prev"] == "q20" and detail["next"] == "q22"
    tuned = client.post("/api/runs", json=meta["presets"]["tuned"]).json()
    diff = client.get(f"/api/compare?a={run_id}&b={tuned['id']}").json()
    assert diff["fixed"]
    assert client.delete(f"/api/runs/{run_id}").status_code == 204
    assert client.get(f"/api/runs/{run_id}").status_code == 404


def test_invalid_config_is_422(client):
    res = client.post(
        "/api/runs", json={"chunking": {"strategy": "fixed", "size": 10, "overlap": 50}}
    )
    assert res.status_code == 422


def test_unconfigured_llm_is_a_clear_400(client):
    res = client.post("/api/runs", json={"generation": {"method": "llm"}})
    assert res.status_code == 400
    assert "RETRACE_LLM_BASE_URL" in res.json()["detail"]


def test_dataset_upload_and_run(client):
    files = [
        (
            "documents",
            ("leave.md", b"# Leave\n\nEmployees get 20 days of paid time off.\n", "text/markdown"),
        ),
        ("documents", ("travel.txt", b"The per diem is 65 dollars per day.\n", "text/plain")),
        (
            "eval_file",
            (
                "eval.jsonl",
                io.BytesIO(
                    json.dumps(
                        {"question": "What is the per diem?", "expected_answer": "65 dollars"}
                    ).encode()
                ),
                "application/json",
            ),
        ),
    ]
    res = client.post("/api/datasets", data={"name": "mini"}, files=files)
    assert res.status_code == 201, res.text
    assert res.json()["questions"] == 1
    names = [d["name"] for d in client.get("/api/datasets").json()]
    assert names == ["sample", "mini"]
    doc = client.get("/api/datasets/mini/documents/leave").json()
    assert "20 days" in doc["text"]
    run = client.post(
        "/api/runs",
        json={"corpus": "mini", "eval_set": "mini", "retrieval": {"method": "bm25", "k": 1}},
    )
    assert run.status_code == 201
    assert run.json()["metrics"]["accuracy"] == 1.0


def test_dataset_name_is_validated(client):
    files = [
        ("documents", ("a.md", b"x", "text/markdown")),
        ("eval_file", ("e.jsonl", b'{"question":"q","expected_answer":"a"}', "application/json")),
    ]
    assert client.post("/api/datasets", data={"name": "../evil"}, files=files).status_code == 400


def test_meta_never_leaks_secret_values(client, monkeypatch):
    monkeypatch.setenv("RETRACE_LLM_API_KEY", "sk-test-secret")
    body = client.get("/api/meta").text
    assert "sk-test-secret" not in body
    assert re.search(r'"RETRACE_LLM_API_KEY":\s*true', body)
