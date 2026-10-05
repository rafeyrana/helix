from pathlib import Path

import pytest

from helix.config import resolve_config


def test_precedence_and_path_sources(tmp_path):
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    file = elsewhere / "config.toml"
    file.write_text('[paths]\nruns_dir="file-runs"\n[benchmark]\nseed=1\n')
    resolved = resolve_config(file, cwd=tmp_path, environ={"HELIX_SEED": "2"})
    assert resolved.settings.benchmark.seed == 2
    assert resolved.settings.benchmark.cases == 3
    assert Path(resolved.settings.paths.runs_dir) == elsewhere / "file-runs"
    assert resolved.origins["benchmark.seed"] == "environment:HELIX_SEED"
    resolved = resolve_config(
        file,
        {"benchmark.seed": 3, "paths.runs_dir": "cli-runs"},
        cwd=tmp_path,
        environ={"HELIX_SEED": "2"},
    )
    assert resolved.settings.benchmark.seed == 3
    assert Path(resolved.settings.paths.runs_dir) == tmp_path / "cli-runs"
    assert resolved.origins["benchmark.seed"] == "cli"


def test_no_parent_search(tmp_path):
    (tmp_path / "helix.toml").write_text("[benchmark]\nseed=999\n")
    child = tmp_path / "child"
    child.mkdir()
    assert resolve_config(cwd=child, environ={}).settings.benchmark.seed == 42


@pytest.mark.parametrize(
    "content",
    [
        "schema_version=true",
        "schema_version=2",
        "[benchmark]\nseed=true",
        "[benchmark]\nseed=-1",
        "[benchmark]\ncases=0",
        "[benchmark]\nsead=3",
        "[unexpected]\nx=1",
        "[paths]\nruns_dir=123",
        "[broken",
    ],
)
def test_invalid_config(tmp_path, content):
    path = tmp_path / "config.toml"
    path.write_text(content)
    with pytest.raises(ValueError):
        resolve_config(path, cwd=tmp_path, environ={})


def test_missing_explicit_config(tmp_path):
    with pytest.raises(FileNotFoundError):
        resolve_config(tmp_path / "missing", cwd=tmp_path, environ={})


@pytest.mark.parametrize("variables", [{"HELIX_SEED": "abc"}, {"HELIX_DEVICE": "gpu"}])
def test_invalid_environment(tmp_path, variables):
    with pytest.raises(ValueError):
        resolve_config(cwd=tmp_path, environ=variables)


def test_spaces_and_home(tmp_path):
    result = resolve_config(cwd=tmp_path, environ={"HELIX_RUNS_DIR": "with spaces"})
    assert Path(result.settings.paths.runs_dir) == tmp_path / "with spaces"
    result = resolve_config(cwd=tmp_path, environ={"HELIX_RUNS_DIR": "~/helix-runs"})
    assert Path(result.settings.paths.runs_dir) == Path.home() / "helix-runs"
