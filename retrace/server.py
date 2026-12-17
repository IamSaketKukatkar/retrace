"""FastAPI app: JSON API plus the static single-page UI."""

from __future__ import annotations

import base64
import hashlib
import json
import os
import re
import shutil
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import ValidationError

from . import __version__
from .compare import compare_runs
from .config import RunConfig, load_config
from .documents import SUPPORTED_SUFFIXES, load_corpus, load_eval_set, parse_bytes, parse_eval_text
from .llm import embeddings_available, llm_available
from .pipeline import resolve_corpus, resolve_eval, run_pipeline
from .store import RunStore, datasets_dir, home

STATIC = Path(__file__).parent / "static"
CONFIGS = Path(__file__).resolve().parent.parent / "configs"
MAX_UPLOAD_BYTES = 25 * 1024 * 1024
_NAME_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,47}$")


def _presets() -> dict[str, dict[str, Any]]:
    presets: dict[str, dict[str, Any]] = {}
    for name in ("default", "tuned"):
        path = CONFIGS / f"{name}.toml"
        cfg = load_config(path) if path.exists() else RunConfig(name=name)
        presets[name] = cfg.model_dump()
    return presets


def _seed(store: RunStore) -> None:
    """First launch: run the default and tuned configs so the UI opens on real data."""
    if store.list() or os.environ.get("RETRACE_NO_SEED"):
        return
    for cfg in _presets().values():
        store.save(run_pipeline(RunConfig.model_validate(cfg)))


def _inline_script_hashes(html: str) -> list[str]:
    hashes = []
    for body in re.findall(r"<script>(.*?)</script>", html, re.S):
        digest = hashlib.sha256(body.encode()).digest()
        hashes.append(f"'sha256-{base64.b64encode(digest).decode()}'")
    return hashes


def create_app(store: RunStore | None = None, seed: bool = True) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if seed:
            _seed(app.state.store)
        yield

    app = FastAPI(
        title="Retrace",
        version=__version__,
        lifespan=lifespan,
        docs_url="/api/docs",
        redoc_url=None,
        openapi_url="/api/openapi.json",
    )
    app.state.store = store or RunStore()
    index_html = (STATIC / "index.html").read_text(encoding="utf-8")
    csp = "; ".join(
        [
            "default-src 'self'",
            f"script-src 'self' {' '.join(_inline_script_hashes(index_html))}",
            "style-src 'self' https://fonts.googleapis.com",
            # Charts size bars with style attributes; scripts and stylesheets stay strict.
            "style-src-attr 'unsafe-inline'",
            "font-src 'self' https://fonts.gstatic.com",
            "img-src 'self' data:",
            "connect-src 'self'",
            "base-uri 'none'",
            "frame-ancestors 'none'",
            "form-action 'self'",
        ]
    )

    @app.middleware("http")
    async def security_headers(request: Request, call_next):
        response = await call_next(request)
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Referrer-Policy"] = "same-origin"
        if request.url.path.startswith("/static/"):
            response.headers["Cache-Control"] = "no-cache"
        if response.headers.get("content-type", "").startswith("text/html"):
            response.headers["Content-Security-Policy"] = csp
        return response

    def get_store() -> RunStore:
        return app.state.store

    # -- pages -------------------------------------------------------------------------
    @app.get("/", response_class=HTMLResponse, include_in_schema=False)
    def index() -> HTMLResponse:
        return HTMLResponse(index_html)

    @app.get("/favicon.svg", include_in_schema=False)
    def favicon() -> FileResponse:
        return FileResponse(STATIC / "favicon.svg", media_type="image/svg+xml")

    app.mount("/static", StaticFiles(directory=STATIC), name="static")

    # -- meta --------------------------------------------------------------------------
    @app.get("/api/health")
    def health() -> dict[str, str]:
        return {"status": "ok", "version": __version__}

    @app.get("/api/meta")
    def meta() -> dict[str, Any]:
        return {
            "version": __version__,
            "llm_available": llm_available(),
            "embeddings_available": embeddings_available(),
            "fastembed_installed": _has_fastembed(),
            "home": str(home().resolve()),
            "presets": _presets(),
            "env": {
                key: bool(os.environ.get(key))
                for key in (
                    "RETRACE_LLM_BASE_URL",
                    "RETRACE_LLM_API_KEY",
                    "RETRACE_LLM_MODEL",
                    "RETRACE_EMBED_BASE_URL",
                    "RETRACE_EMBED_API_KEY",
                    "RETRACE_EMBED_MODEL",
                    "RETRACE_FASTEMBED_MODEL",
                    "RETRACE_HOME",
                    "RETRACE_NO_SEED",
                )
            },
        }

    # -- runs --------------------------------------------------------------------------
    @app.get("/api/runs")
    def list_runs() -> list[dict[str, Any]]:
        return get_store().list()

    @app.post("/api/runs", status_code=201)
    def create_run(payload: dict[str, Any]) -> dict[str, Any]:
        try:
            cfg = RunConfig.model_validate(payload)
        except ValidationError as exc:
            raise HTTPException(422, detail=json.loads(exc.json())) from exc
        try:
            run = run_pipeline(cfg)
        except (FileNotFoundError, RuntimeError, ValueError) as exc:
            raise HTTPException(400, detail=str(exc)) from exc
        get_store().save(run)
        return run.summary()

    @app.get("/api/runs/{ref}")
    def get_run(ref: str, full: bool = False) -> dict[str, Any]:
        run = get_store().get(ref)
        if run is None:
            raise HTTPException(404, f"No run matches '{ref}'")
        body = run.model_dump(mode="json")
        body["config_summary"] = run.config.summary()
        if not full:
            for q in body["questions"]:
                q["retrieved"] = [
                    {k: v for k, v in r.items() if k != "text"} for r in q["retrieved"]
                ]
                q.pop("prompt", None)
        return body

    @app.get("/api/runs/{ref}/questions/{qid}")
    def get_question(ref: str, qid: str) -> dict[str, Any]:
        store = get_store()
        run = store.get(ref)
        q = store.question(ref, qid)
        if run is None or q is None:
            raise HTTPException(404, "Question not found")
        ids = [x.id for x in run.questions]
        i = ids.index(qid)
        return {
            "run": {**run.summary(), "config": run.config.model_dump(), "corpus": run.corpus},
            "question": q.model_dump(mode="json"),
            "prev": ids[i - 1] if i > 0 else None,
            "next": ids[i + 1] if i + 1 < len(ids) else None,
        }

    @app.delete("/api/runs/{ref}", status_code=204)
    def delete_run(ref: str) -> None:
        if not get_store().delete(ref):
            raise HTTPException(404, f"No run matches '{ref}'")

    @app.get("/api/compare")
    def compare(a: str, b: str) -> dict[str, Any]:
        store = get_store()
        ra, rb = store.get(a), store.get(b)
        if ra is None or rb is None:
            raise HTTPException(404, "Both runs must exist")
        return compare_runs(ra, rb)

    # -- datasets ----------------------------------------------------------------------
    def _describe(name: str) -> dict[str, Any]:
        docs = load_corpus(resolve_corpus(name))
        items = load_eval_set(resolve_eval(name))
        return {
            "name": name,
            "builtin": name == "sample",
            "documents": [
                {"id": d.id, "title": d.title, "words": len(d.text.split())} for d in docs
            ],
            "words": sum(len(d.text.split()) for d in docs),
            "questions": len(items),
            "with_gold_passage": sum(1 for i in items if i.gold_passage),
        }

    @app.get("/api/datasets")
    def list_datasets() -> list[dict[str, Any]]:
        names = [
            "sample",
            *sorted(
                p.name
                for p in datasets_dir().iterdir()
                if p.is_dir() and (p / "eval.jsonl").exists()
            ),
        ]
        return [_describe(n) for n in names]

    @app.get("/api/datasets/{name}")
    def get_dataset(name: str) -> dict[str, Any]:
        if name != "sample" and not (datasets_dir() / name).is_dir():
            raise HTTPException(404, "Unknown dataset")
        info = _describe(name)
        info["eval"] = [i.model_dump() for i in load_eval_set(resolve_eval(name))]
        return info

    @app.get("/api/datasets/{name}/documents/{doc_id}")
    def get_document(name: str, doc_id: str) -> dict[str, Any]:
        if name != "sample" and not (datasets_dir() / name).is_dir():
            raise HTTPException(404, "Unknown dataset")
        for d in load_corpus(resolve_corpus(name)):
            if d.id == doc_id:
                return {"id": d.id, "title": d.title, "text": d.text}
        raise HTTPException(404, "Unknown document")

    @app.post("/api/datasets", status_code=201)
    async def upload_dataset(
        name: str = Form(...),
        documents: list[UploadFile] = File(...),
        eval_file: UploadFile = File(...),
    ) -> dict[str, Any]:
        name = name.strip().lower()
        if not _NAME_RE.match(name) or name == "sample":
            raise HTTPException(400, "Name must be lowercase letters, digits, '-' or '_'.")
        total = 0
        parsed = []
        for upload in documents:
            filename = Path(upload.filename or "").name
            if Path(filename).suffix.lower() not in SUPPORTED_SUFFIXES:
                raise HTTPException(400, f"Unsupported file type: {filename}")
            data = await upload.read()
            total += len(data)
            if total > MAX_UPLOAD_BYTES:
                raise HTTPException(413, "Upload is larger than 25 MB.")
            try:
                doc = parse_bytes(filename, data)
            except Exception as exc:  # malformed PDF/DOCX
                raise HTTPException(400, f"Could not read {filename}: {exc}") from exc
            parsed.append(doc)
        try:
            items = parse_eval_text((await eval_file.read()).decode("utf-8"))
        except (ValueError, ValidationError) as exc:
            raise HTTPException(400, f"Could not parse the eval set: {exc}") from exc
        if not parsed or not items:
            raise HTTPException(400, "Need at least one document and one eval question.")
        target = datasets_dir() / name
        if target.exists():
            shutil.rmtree(target)
        (target / "corpus").mkdir(parents=True)
        for doc in parsed:
            (target / "corpus" / f"{doc.id}.md").write_text(doc.text, encoding="utf-8")
        (target / "eval.jsonl").write_text(
            "\n".join(i.model_dump_json() for i in items) + "\n", encoding="utf-8"
        )
        return _describe(name)

    @app.exception_handler(FileNotFoundError)
    async def not_found(_: Request, exc: FileNotFoundError) -> JSONResponse:
        return JSONResponse({"detail": str(exc)}, status_code=404)

    return app


def _has_fastembed() -> bool:
    try:
        import fastembed  # noqa: F401
    except ImportError:
        return False
    return True
