import json
import runpy
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "validate_hardware.py"


@pytest.fixture
def validation(monkeypatch, tmp_path):
    responses = [
        {"ok": True},
        {"path": str(tmp_path / "run"), "device": {"resolved": "cpu"}},
        {"integrity": "complete"},
    ]
    calls = []

    def child(arguments, **_options):
        response = responses[len(calls)]
        calls.append(arguments[3:])
        if isinstance(response, subprocess.CalledProcessError):
            response.cmd = arguments
            raise response
        return subprocess.CompletedProcess(arguments, 0, stdout=json.dumps(response))

    monkeypatch.setattr(subprocess, "run", child)
    monkeypatch.setattr(sys, "argv", [str(SCRIPT), "--device", "cpu"])
    return responses, calls


def test_hardware_validation_reports_all_three_checks(validation, capsys):
    responses, calls = validation
    runpy.run_path(str(SCRIPT), run_name="__main__")
    assert json.loads(capsys.readouterr().out) == dict(
        zip(("doctor", "run", "inspection"), responses, strict=True)
    )
    assert calls[0] == ["doctor", "--device", "cpu", "--json"]
    assert calls[1][:3] == ["bench", "run", "tensor-smoke"]
    assert calls[2] == ["bench", "inspect", responses[1]["path"], "--json"]


@pytest.mark.parametrize(
    "stage,stdout,stderr",
    [
        (0, "doctor diagnostic", ""),
        (1, "", "workload diagnostic"),
        (2, "report", "inspection error"),
    ],
)
def test_hardware_failure_preserves_diagnostics_and_exit_status(
    validation, capsys, stage, stdout, stderr
):
    responses, calls = validation
    responses[stage] = subprocess.CalledProcessError(7, [], output=stdout, stderr=stderr)
    with pytest.raises(SystemExit) as failure:
        runpy.run_path(str(SCRIPT), run_name="__main__")
    assert failure.value.code == 7
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "exit 7" in captured.err
    for output in (stdout, stderr):
        if output:
            assert output in captured.err
    assert len(calls) == stage + 1


def test_hardware_validation_rejects_wrong_device_before_inspection(validation, capsys):
    responses, calls = validation
    responses[1]["device"]["resolved"] = "mps"
    with pytest.raises(SystemExit) as failure:
        runpy.run_path(str(SCRIPT), run_name="__main__")
    assert failure.value.code == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "differs from requested" in captured.err
    assert len(calls) == 2


def test_hardware_validation_reports_child_signal(validation, capsys):
    responses, calls = validation
    responses[0] = subprocess.CalledProcessError(-9, [], stderr="worker terminated")
    with pytest.raises(SystemExit) as failure:
        runpy.run_path(str(SCRIPT), run_name="__main__")
    assert failure.value.code == 137
    captured = capsys.readouterr()
    assert "signal 9" in captured.err
    assert "worker terminated" in captured.err
    assert captured.out == ""
    assert len(calls) == 1
