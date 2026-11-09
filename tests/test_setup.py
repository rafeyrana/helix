import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "setup_environment.sh"


@pytest.fixture
def setup_project(tmp_path):
    repo = tmp_path / "checkout with spaces"
    (repo / "scripts").mkdir(parents=True)
    shutil.copyfile(SCRIPT, repo / "scripts" / SCRIPT.name)
    (repo / ".python-version").write_text("3.12\n")
    stub = tmp_path / "uv_stub.py"
    stub.write_text("""import json
import os
import sys

paths = {key: os.environ[key] for key in (
    "UV_PROJECT_ENVIRONMENT", "UV_PYTHON_INSTALL_DIR", "UV_CACHE_DIR"
)}
with open(os.environ["SETUP_TEST_LOG"], "a") as handle:
    handle.write(json.dumps({"args": sys.argv[1:], "paths": paths}) + "\\n")
if os.environ.get("SETUP_TEST_FAIL_STAGE") == sys.argv[1]:
    sys.exit(17)
""")
    uv = tmp_path / "fake uv"
    uv.write_text('#!/bin/sh\nexec "$SETUP_TEST_PYTHON" "$SETUP_TEST_SCRIPT" "$@"\n')
    uv.chmod(0o755)
    env = {key: value for key, value in os.environ.items() if not key.startswith("UV_")}
    env.update(
        UV_BIN=str(uv),
        HOME=str(tmp_path / "home"),
        XDG_DATA_HOME=str(tmp_path / "data"),
        HELIX_RUNTIME_DIR=str(tmp_path / "external runtime"),
        SETUP_TEST_PYTHON=sys.executable,
        SETUP_TEST_SCRIPT=str(stub),
        SETUP_TEST_LOG=str(tmp_path / "calls.jsonl"),
    )
    return repo, env


def execute(project, *arguments):
    repo, env = project
    return subprocess.run(
        ["bash", str(repo / "scripts" / SCRIPT.name), *arguments],
        cwd=repo.parent,
        env=env,
        text=True,
        capture_output=True,
    )


def calls(project):
    return [
        json.loads(line) for line in Path(project[1]["SETUP_TEST_LOG"]).read_text().splitlines()
    ]


def test_cpu_setup_uses_persistent_paths_and_locked_extra(setup_project):
    repo, env = setup_project
    result = execute(setup_project)
    assert result.returncode == 0, result.stderr
    recorded = calls(setup_project)
    assert recorded[0]["args"] == ["python", "install", "3.12"]
    assert recorded[1]["args"] == [
        "sync",
        "--project",
        str(repo),
        "--locked",
        "--extra",
        "cpu",
        "--python",
        "3.12",
    ]
    runtime = Path(env["HELIX_RUNTIME_DIR"])
    assert recorded[0]["paths"] == {
        "UV_PROJECT_ENVIRONMENT": str(runtime / "venv"),
        "UV_PYTHON_INSTALL_DIR": str(runtime / "python"),
        "UV_CACHE_DIR": str(runtime / "cache"),
    }
    assert str(runtime / "venv" / "bin" / "activate") in result.stdout


def test_default_runtime_uses_user_data_directory(setup_project):
    _, env = setup_project
    del env["HELIX_RUNTIME_DIR"]
    result = execute(setup_project)
    assert result.returncode == 0, result.stderr
    runtime = Path(calls(setup_project)[0]["paths"]["UV_PROJECT_ENVIRONMENT"]).parent
    assert runtime.parent == Path(env["XDG_DATA_HOME"]) / "helix"


@pytest.mark.parametrize("runtime", ["relative", "inside", "symlink_inside"])
def test_setup_rejects_unsafe_runtime_locations(setup_project, runtime):
    repo, env = setup_project
    target = repo / "runtime"
    if runtime == "relative":
        env["HELIX_RUNTIME_DIR"] = "relative/path"
    elif runtime == "inside":
        env["HELIX_RUNTIME_DIR"] = str(target)
    else:
        target.mkdir()
        link = repo.parent / "linked runtime"
        link.symlink_to(target, target_is_directory=True)
        env["HELIX_RUNTIME_DIR"] = str(link)
    assert execute(setup_project).returncode == 2
    assert not Path(env["SETUP_TEST_LOG"]).exists()


def test_setup_preserves_existing_project_environment(setup_project):
    repo, _ = setup_project
    old = repo / ".venv"
    old.mkdir()
    (old / "marker").write_text("keep")
    assert execute(setup_project, "cpu").returncode == 0
    assert (old / "marker").read_text() == "keep"


@pytest.mark.parametrize("arguments", [("gpu",), ("cpu", "extra")])
def test_setup_rejects_invalid_arguments(setup_project, arguments):
    assert execute(setup_project, *arguments).returncode == 2


def test_setup_requires_uv(setup_project):
    setup_project[1]["UV_BIN"] = "/missing/uv"
    assert execute(setup_project).returncode == 1


@pytest.mark.parametrize("stage,expected_calls", [("python", 1), ("sync", 2)])
def test_setup_stops_after_installer_failure(setup_project, stage, expected_calls):
    setup_project[1]["SETUP_TEST_FAIL_STAGE"] = stage
    result = execute(setup_project)
    assert result.returncode == 17
    assert len(calls(setup_project)) == expected_calls
    assert "Environment ready" not in result.stdout


def test_setup_help_does_not_install(setup_project):
    result = execute(setup_project, "--help")
    assert result.returncode == 0
    assert "cpu|cuda" in result.stdout
    assert not Path(setup_project[1]["SETUP_TEST_LOG"]).exists()


def test_default_runtime_isolates_checkouts(setup_project):
    repo, env = setup_project
    del env["HELIX_RUNTIME_DIR"]
    other = repo.parent / "other checkout"
    shutil.copytree(repo, other)
    assert execute(setup_project).returncode == 0
    assert execute((other, env)).returncode == 0
    recorded = calls(setup_project)
    assert (
        recorded[0]["paths"]["UV_PROJECT_ENVIRONMENT"]
        != (recorded[2]["paths"]["UV_PROJECT_ENVIRONMENT"])
    )


def test_project_environment_symlink_is_ignored(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(["git", "init", "--quiet", str(repo)], check=True, capture_output=True)
    shutil.copyfile(SCRIPT.parents[1] / ".gitignore", repo / ".gitignore")
    target = tmp_path / "external"
    target.mkdir()
    (repo / ".venv").symlink_to(target, target_is_directory=True)
    result = subprocess.run(["git", "check-ignore", ".venv"], cwd=repo, capture_output=True)
    assert result.returncode == 0


@pytest.mark.parametrize(
    "system,machine,exit_code",
    [("Darwin", "arm64", 2), ("Linux", "aarch64", 2), ("Linux", "x86_64", 0)],
)
def test_cuda_setup_checks_supported_platform(setup_project, system, machine, exit_code):
    repo, env = setup_project
    binary = repo.parent / "bin"
    binary.mkdir()
    uname = binary / "uname"
    uname.write_text(f'#!/bin/sh\ncase "$1" in -s) echo {system};; -m) echo {machine};; esac\n')
    uname.chmod(0o755)
    env["PATH"] = f"{binary}{os.pathsep}{env['PATH']}"
    result = execute(setup_project, "cuda")
    assert result.returncode == exit_code, result.stderr
    if exit_code == 0:
        assert calls(setup_project)[1]["args"][5] == "cuda"
    else:
        assert not Path(env["SETUP_TEST_LOG"]).exists()
