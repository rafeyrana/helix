import runpy
import sys
from pathlib import Path

import pytest

run_json = runpy.run_path(str(Path(__file__).resolve().parents[1] / "scripts" / "_checks.py"))[
    "run_json"
]


def test_json_command_executes_real_process(tmp_path):
    assert run_json([sys.executable, "-c", "print('{\"value\": 42}')"], cwd=tmp_path) == {
        "value": 42
    }


def test_failed_process_preserves_output_and_exit_status(tmp_path, capsys):
    command = [
        sys.executable,
        "-c",
        'import sys\nprint("stdout diagnostic")\n'
        'print("stderr diagnostic", file=sys.stderr)\nsys.exit(7)',
    ]
    with pytest.raises(SystemExit) as failure:
        run_json(command, cwd=tmp_path)
    assert failure.value.code == 7
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "stdout diagnostic" in captured.err
    assert "stderr diagnostic" in captured.err


def test_terminated_process_preserves_signal_status(tmp_path, capsys):
    command = [sys.executable, "-c", "import os, signal; os.kill(os.getpid(), signal.SIGTERM)"]
    with pytest.raises(SystemExit) as failure:
        run_json(command, cwd=tmp_path)
    assert failure.value.code == 143
    assert "signal 15" in capsys.readouterr().err


@pytest.mark.parametrize("output", ["not json", "[]"])
def test_invalid_command_output_is_rejected(tmp_path, output):
    with pytest.raises(SystemExit) as failure:
        run_json([sys.executable, "-c", f"print({output!r})"], cwd=tmp_path)
    assert failure.value.code == 1
