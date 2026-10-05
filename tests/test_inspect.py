import shutil
from pathlib import Path

import pytest

from helix.artifacts import atomic_json, json_bytes, read_json, read_jsonl
from helix.bench.inspect import inspect_run
from helix.bench.runner import run_benchmark
from helix.bench.workloads import Smoke


@pytest.fixture
def completed(config):
    return run_benchmark(config, Smoke("cpu"))[0]


def test_moved_run_and_additive_fields(completed, tmp_path):
    moved = tmp_path / "moved"
    shutil.copytree(completed, moved)
    manifest = read_json(moved / "manifest.json")
    manifest["future_field"] = "additive"
    atomic_json(moved / "manifest.json", manifest)
    assert inspect_run(moved)["integrity"] == "complete"


@pytest.mark.parametrize("mutation", ["identity", "counts", "status", "version", "artifact_map"])
def test_rejects_inconsistent_metadata(completed, mutation):
    name = "summary.json" if mutation == "counts" else "manifest.json"
    value = read_json(completed / name)
    if mutation == "identity":
        value["run_id"] = "different"
    elif mutation == "counts":
        value["counts"]["requested"] = 4
    elif mutation == "status":
        value["status"] = "failed"
    elif mutation == "version":
        value["schema_version"] = 99
    else:
        value["artifacts"]["events"] = "../events.jsonl"
    atomic_json(completed / name, value)
    assert inspect_run(completed)["integrity"] in ("invalid", "unsupported")


@pytest.mark.parametrize(
    "mutation", ["sequence", "missing_terminal", "phase", "case", "corrupt_middle"]
)
def test_rejects_corrupt_events(completed, mutation):
    path = completed / "events.jsonl"
    rows, _ = read_jsonl(path)
    if mutation == "sequence":
        rows[1]["seq"] = 999
    elif mutation == "missing_terminal":
        rows.pop()
    elif mutation == "phase":
        next(r for r in rows if r["kind"] == "phase.finished")["attributes"]["duration_ns"] = -1
    elif mutation == "case":
        next(r for r in rows if r["kind"] == "case.finished")["attributes"]["status"] = "failed"
    payload = b"".join(json_bytes(row) + b"\n" for row in rows)
    if mutation == "corrupt_middle":
        payload = payload.replace(b"\n", b"\n{bad}\n", 1)
    path.write_bytes(payload)
    assert inspect_run(completed)["integrity"] == "invalid"


def test_incomplete_tail_reports_line(completed):
    manifest = read_json(completed / "manifest.json")
    manifest.update(status="running", finished_at_utc=None)
    atomic_json(completed / "manifest.json", manifest)
    with (completed / "events.jsonl").open("ab") as handle:
        handle.write(b'{"truncated":')
    result = inspect_run(completed)
    assert result["integrity"] == "incomplete"
    assert any(d["code"] == "truncated_tail" and d["line"] for d in result["diagnostics"])


def test_missing_terminal_artifact(completed):
    (completed / "summary.json").unlink()
    assert inspect_run(completed)["integrity"] == "invalid"


def test_v1_compatibility_fixture():
    fixture = Path(__file__).parent / "fixtures" / "runs" / "v1-smoke-success"
    assert inspect_run(fixture)["integrity"] == "complete"


def test_bootstrap_interruption_is_incomplete(completed):
    manifest = read_json(completed / "manifest.json")
    manifest.update(status="running", finished_at_utc=None)
    atomic_json(completed / "manifest.json", manifest)
    for path in completed.iterdir():
        if path.name != "manifest.json":
            path.unlink()
    assert inspect_run(completed)["integrity"] == "incomplete"


def test_additive_phase_attributes_are_compatible(completed):
    path = completed / "events.jsonl"
    rows, _ = read_jsonl(path)
    next(row for row in rows if row["kind"] == "phase.finished")["attributes"]["future"] = True
    path.write_bytes(b"".join(json_bytes(row) + b"\n" for row in rows))
    assert inspect_run(completed)["integrity"] == "complete"
