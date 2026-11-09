import os
import platform
import shutil
import subprocess
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "setup_environment.sh"


@pytest.fixture
def setup_project(tmp_path):
    repo = tmp_path / "checkout with spaces"
    (repo / "scripts").mkdir(parents=True)
    shutil.copyfile(SCRIPT, repo / "scripts" / SCRIPT.name)
    (repo / ".python-version").write_text("3.12\n")
    uv = shutil.which("uv")
    assert uv is not None, "Setup tests require the real uv executable"
    env = os.environ | {
        "UV_BIN": uv,
        "UV_OFFLINE": "true",
        "HELIX_RUNTIME_DIR": str(tmp_path / "external runtime"),
    }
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


@pytest.mark.parametrize("arguments", [("gpu",), ("cpu", "extra")])
def test_setup_rejects_invalid_arguments(setup_project, arguments):
    assert execute(setup_project, *arguments).returncode == 2


def test_setup_help_does_not_install(setup_project):
    result = execute(setup_project, "--help")
    assert result.returncode == 0
    assert "cpu|cuda" in result.stdout
    assert not Path(setup_project[1]["HELIX_RUNTIME_DIR"]).exists()


def test_setup_requires_uv(setup_project):
    setup_project[1]["UV_BIN"] = "/missing/uv"
    assert execute(setup_project).returncode == 1


@pytest.mark.parametrize("location", ["relative", "inside", "symlink_inside"])
def test_setup_rejects_unsafe_runtime_locations(setup_project, location):
    repo, env = setup_project
    target = repo / "runtime"
    if location == "relative":
        env["HELIX_RUNTIME_DIR"] = "relative/path"
    elif location == "inside":
        env["HELIX_RUNTIME_DIR"] = str(target)
    else:
        target.mkdir()
        link = repo.parent / "linked runtime"
        link.symlink_to(target, target_is_directory=True)
        env["HELIX_RUNTIME_DIR"] = str(link)
    result = execute(setup_project)
    assert result.returncode == 2
    assert "Environment ready" not in result.stdout


def test_real_offline_installer_failure_preserves_checkout(setup_project):
    repo, env = setup_project
    old = repo / ".venv"
    old.mkdir()
    (old / "marker").write_text("keep")
    result = execute(setup_project, "cpu")
    assert result.returncode != 0
    assert "Network connectivity is disabled" in result.stderr
    assert "Environment ready" not in result.stdout
    assert (old / "marker").read_text() == "keep"
    assert not (Path(env["HELIX_RUNTIME_DIR"]) / "venv").exists()


def test_cuda_setup_uses_real_host_platform(setup_project):
    result = execute(setup_project, "cuda")
    if platform.system() == "Linux" and platform.machine() == "x86_64":
        assert result.returncode != 0
        assert result.returncode != 2
        assert "Network connectivity is disabled" in result.stderr
    else:
        assert result.returncode == 2
        assert "requires Linux x86_64" in result.stderr


def test_project_environment_symlink_is_ignored(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(["git", "init", "--quiet", str(repo)], check=True, capture_output=True)
    shutil.copyfile(SCRIPT.parents[1] / ".gitignore", repo / ".gitignore")
    target = tmp_path / "external"
    target.mkdir()
    (repo / ".venv").symlink_to(target, target_is_directory=True)
    assert (
        subprocess.run(["git", "check-ignore", ".venv"], cwd=repo, capture_output=True).returncode
        == 0
    )
