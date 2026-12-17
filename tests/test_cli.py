import json
from pathlib import Path

from retrace.cli import main

CONFIGS = Path(__file__).resolve().parent.parent / "configs"


def test_cli_run_json(capsys):
    assert main(["run", "--config", str(CONFIGS / "default.toml"), "--json", "--no-save"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["name"] == "baseline"
    assert len(data["questions"]) == 45


def test_cli_run_list_compare(capsys):
    assert main(["run", "--config", str(CONFIGS / "default.toml")]) == 0
    assert main(["run", "--config", str(CONFIGS / "tuned.toml")]) == 0
    capsys.readouterr()
    assert main(["compare", "baseline", "tuned"]) == 0
    out = capsys.readouterr().out
    assert "fixed (" in out and "accuracy" in out
    assert main(["compare", "previous", "latest", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["fixed"]
    assert main(["list"]) == 0
    assert "tuned" in capsys.readouterr().out
    assert main(["show", "latest"]) == 0


def test_cli_compare_unknown_run(capsys):
    assert main(["compare", "nope", "nada"]) == 2
