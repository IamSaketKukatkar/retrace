from __future__ import annotations

from pathlib import Path

import pytest

from retrace.config import RunConfig, load_config
from retrace.documents import Document, EvalItem
from retrace.pipeline import run_pipeline

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(autouse=True)
def isolated_home(tmp_path, monkeypatch):
    """Every test gets its own RETRACE_HOME so nothing touches the working tree."""
    monkeypatch.setenv("RETRACE_HOME", str(tmp_path / "home"))
    for key in ("RETRACE_LLM_BASE_URL", "RETRACE_LLM_MODEL", "RETRACE_EMBED_BASE_URL"):
        monkeypatch.delenv(key, raising=False)
    return tmp_path / "home"


@pytest.fixture(scope="session")
def default_cfg() -> RunConfig:
    return load_config(ROOT / "configs" / "default.toml")


@pytest.fixture(scope="session")
def tuned_cfg() -> RunConfig:
    return load_config(ROOT / "configs" / "tuned.toml")


@pytest.fixture(scope="session")
def default_run(default_cfg):
    return run_pipeline(default_cfg)


@pytest.fixture(scope="session")
def tuned_run(tuned_cfg):
    return run_pipeline(tuned_cfg)


@pytest.fixture
def tiny_docs() -> list[Document]:
    text = (
        "# Leave\n\n"
        "Employees receive 20 days of paid time off each year. Unused days expire in March.\n\n"
        "## Sick time\n\n"
        "Sick time is separate. Every employee gets 10 days of sick time per year.\n\n"
        "# Travel\n\n"
        "The domestic per diem is 65 dollars. The international per diem is 85 dollars.\n"
    )
    return [Document(id="handbook", title="Handbook", text=text)]


@pytest.fixture
def tiny_items() -> list[EvalItem]:
    return [
        EvalItem(
            id="a", question="How many days of sick time per year?", expected_answer="10 days"
        ),
        EvalItem(
            id="b",
            question="What is the international per diem?",
            expected_answer="85 dollars",
            gold_passage="The international per diem is 85 dollars.",
        ),
        EvalItem(id="c", question="What is the dental deductible?", expected_answer="50 dollars"),
    ]
