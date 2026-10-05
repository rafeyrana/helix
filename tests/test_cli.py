import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from typer.testing import CliRunner

from helix.bench.inspect import inspect_run
from helix.cli import app

runner = CliRunner()


def test_help_and_version_ignore_missing_config():
    for arguments in (["--help"], ["--version"]):
        result = runner.invoke(app, ["--config", "/missing/config", *arguments])
        assert result.exit_code == 0


def test_cli_smoke_and_inspection(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    result = runner.invoke(app, ["bench", "run", "smoke", "--json"])
    assert result.exit_code == 0, result.output
    record = json.loads(result.stdout)
    assert record["counts"]["succeeded"] == 3
    result = runner.invoke(app, ["bench", "inspect", record["path"], "--json"])
    assert result.exit_code == 0
    assert json.loads(result.stdout)["integrity"] == "complete"


def test_errors_do_not_create_runs(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    for arguments in (
        ["bench", "run", "unknown"],
        ["bench", "run", "smoke", "--seed", "-1"],
        ["bench", "run", "smoke", "--device", "cuda"],
    ):
        assert runner.invoke(app, arguments).exit_code == 2
    assert not (tmp_path / "runs").exists()


def test_doctor_and_config_json(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    result = runner.invoke(app, ["doctor", "--json"])
    assert result.exit_code == 0
    assert json.loads(result.stdout)["hardware"] == "not_probed"
    assert list((tmp_path / "runs").iterdir()) == []
    result = runner.invoke(app, ["config", "show"])
    assert json.loads(result.stdout)["resolved"]["runtime"]["device"] == "cpu"


def test_independent_processes_have_isolated_runs(tmp_path):
    env = {key: value for key, value in os.environ.items() if not key.startswith("HELIX_")}

    def execute(_):
        completed = subprocess.run(
            [sys.executable, "-m", "helix", "bench", "run", "smoke", "--json"],
            cwd=tmp_path,
            env=env,
            capture_output=True,
            text=True,
            check=True,
        )
        assert completed.stderr == ""
        return json.loads(completed.stdout)

    with ThreadPoolExecutor(max_workers=2) as pool:
        a, b = list(pool.map(execute, range(2)))
    assert a["run_id"] != b["run_id"]
    assert a["path"] != b["path"]
    assert all(inspect_run(Path(row["path"]))["integrity"] == "complete" for row in (a, b))
