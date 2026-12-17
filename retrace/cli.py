"""Command line interface: run, compare, list, show, demo, serve."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import __version__
from .compare import compare_runs
from .config import RunConfig, load_config
from .models import FAILURE_STAGES, RunResult
from .pipeline import run_pipeline
from .store import RunStore

CONFIG_DIR = Path(__file__).resolve().parent.parent / "configs"


def _pct(v: float) -> str:
    return f"{v * 100:5.1f}%"


def _print_run(run: RunResult) -> None:
    m = run.metrics
    k = int(m["k"])
    print(f"run {run.id}  {run.name}  ({run.config.summary()})")
    print(
        f"  corpus: {run.corpus['documents']} docs, {run.corpus['chunks']} chunks, "
        f"{len(run.questions)} questions, {run.duration_ms:.0f} ms"
    )
    print(
        f"  accuracy {_pct(m['accuracy'])}   recall@{k} {_pct(m['recall_at_k'])}   "
        f"MRR {m['mrr']:.3f}   nDCG@{k} {m['ndcg_at_k']:.3f}   "
        f"faithfulness {_pct(m['faithfulness'])}"
    )
    fails = "  ".join(f"{s} {run.stage_counts.get(s, 0)}" for s in FAILURE_STAGES)
    print(f"  failures by stage: {fails}")
    for s in run.suggestions[:3]:
        print(f"  - {s.title}")


def cmd_run(args: argparse.Namespace) -> int:
    cfg = load_config(args.config) if args.config else RunConfig()
    if args.name:
        cfg.name = args.name
    run = run_pipeline(cfg)
    if not args.no_save:
        RunStore().save(run)
    if args.json:
        json.dump(run.model_dump(mode="json"), sys.stdout, indent=2)
        print()
    else:
        _print_run(run)
    return 0


def cmd_compare(args: argparse.Namespace) -> int:
    store = RunStore()
    a, b = store.get(args.run_a), store.get(args.run_b)
    for ref, run in ((args.run_a, a), (args.run_b, b)):
        if run is None:
            print(f"error: no run matches '{ref}'", file=sys.stderr)
            return 2
    assert a is not None and b is not None
    diff = compare_runs(a, b)
    if args.json:
        json.dump(diff, sys.stdout, indent=2)
        print()
        return 0
    print(f"A {a.id} {a.name:<14} {a.config.summary()}")
    print(f"B {b.id} {b.name:<14} {b.config.summary()}")
    print("\nmetric            A        B      delta")
    for row in diff["metrics"]:
        print(f"  {row['key']:<13} {row['a']:7.3f}  {row['b']:7.3f}  {row['delta']:+7.3f}")
    print("\nfailures by stage A    B   delta")
    for row in diff["stages"]:
        print(f"  {row['stage']:<13} {row['a']:4d} {row['b']:4d}  {row['delta']:+4d}")
    print(f"\nfixed ({len(diff['fixed'])}):")
    for r in diff["fixed"]:
        print(f"  {r['id']}  was {r['from']:<10} {r['question']}")
    print(f"broke ({len(diff['broke'])}):")
    for r in diff["broke"]:
        print(f"  {r['id']}  now {r['to']:<10} {r['question']}")
    return 0


def cmd_list(_: argparse.Namespace) -> int:
    for r in RunStore().list():
        print(
            f"{r['id']}  {r['created_at']}  {r['name']:<16} acc {_pct(r['metrics']['accuracy'])}"
            f"  {r['config_summary']}"
        )
    return 0


def cmd_show(args: argparse.Namespace) -> int:
    run = RunStore().get(args.run)
    if run is None:
        print(f"error: no run matches '{args.run}'", file=sys.stderr)
        return 2
    _print_run(run)
    print()
    for q in run.questions:
        if q.stage != "pass":
            print(f"  {q.id}  {q.stage:<10}  {q.question}")
    return 0


def cmd_demo(_: argparse.Namespace) -> int:
    store = RunStore()
    runs = []
    for name in ("default", "tuned"):
        run = run_pipeline(load_config(CONFIG_DIR / f"{name}.toml"))
        store.save(run)
        runs.append(run)
        _print_run(run)
        print()
    diff = compare_runs(*runs)
    print(f"compare: {len(diff['fixed'])} fixed, {len(diff['broke'])} broke")
    return 0


def cmd_serve(args: argparse.Namespace) -> int:
    import uvicorn

    uvicorn.run(
        "retrace.server:create_app", factory=True, host=args.host, port=args.port, log_level="info"
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="retrace",
        description=("Trace every wrong answer back to the RAG stage that caused it."),
    )
    p.add_argument("--version", action="version", version=f"retrace {__version__}")
    sub = p.add_subparsers(dest="command", required=True)

    r = sub.add_parser("run", help="run a config against a corpus and eval set")
    r.add_argument("--config", help="TOML config (default: built-in defaults)")
    r.add_argument("--name", help="override the run name")
    r.add_argument("--json", action="store_true", help="print the full run as JSON")
    r.add_argument("--no-save", action="store_true", help="do not store the run")
    r.set_defaults(func=cmd_run)

    c = sub.add_parser("compare", help="compare two runs (id, id prefix, name, latest, previous)")
    c.add_argument("run_a")
    c.add_argument("run_b")
    c.add_argument("--json", action="store_true")
    c.set_defaults(func=cmd_compare)

    sub.add_parser("list", help="list stored runs").set_defaults(func=cmd_list)
    s = sub.add_parser("show", help="show one run and its failures")
    s.add_argument("run")
    s.set_defaults(func=cmd_show)
    sub.add_parser(
        "demo", help="run the default and tuned configs on the sample data"
    ).set_defaults(func=cmd_demo)

    v = sub.add_parser("serve", help="start the web UI")
    v.add_argument("--host", default="127.0.0.1")
    v.add_argument("--port", type=int, default=8104)
    v.set_defaults(func=cmd_serve)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return int(args.func(args) or 0)
