import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "validate_hardware.py"


def execute(tmp_path, *arguments):
    env = {key: value for key, value in os.environ.items() if not key.startswith("HELIX_")}
    env["HELIX_RUNS_DIR"] = str(tmp_path / "doctor-runs")
    return subprocess.run(
        [sys.executable, str(SCRIPT), *arguments],
        cwd=tmp_path,
        env=env,
        text=True,
        capture_output=True,
    )


def test_hardware_validation_rejects_unknown_device(tmp_path):
    result = execute(tmp_path, "--device", "unknown")
    assert result.returncode == 2
    assert "invalid choice" in result.stderr


def test_hardware_validation_preserves_real_doctor_error(tmp_path):
    blocked = tmp_path / "doctor-runs"
    blocked.write_text("not a directory")
    result = execute(tmp_path, "--device", "cpu", "--runs-dir", str(blocked))
    assert result.returncode == 1
    assert result.stdout == ""
    assert "Output write probe failed" in result.stderr
    assert str(blocked) in result.stderr
    assert "Traceback" not in result.stderr


@pytest.mark.tensor
@pytest.mark.parametrize("relative", [False, True])
def test_hardware_validation_checks_selected_directory(tmp_path, relative):
    pytest.importorskip("torch")
    (tmp_path / "doctor-runs").write_text("unrelated invalid environment path")
    target = tmp_path / "runs"
    argument = "runs" if relative else str(target)
    result = execute(tmp_path, "--device", "cpu", "--runs-dir", argument)
    assert result.returncode == 0, result.stderr
    report = json.loads(result.stdout)
    assert report["doctor"]["ok"] is True
    assert report["doctor"]["runs_dir"] == str(target)
    assert Path(report["run"]["path"]).parent == target
    assert report["run"]["device"]["resolved"] == "cpu"
    assert report["run"]["counts"]["succeeded"] == 3
    assert report["inspection"]["integrity"] == "complete"
