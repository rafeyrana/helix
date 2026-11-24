from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from helix.artifacts import ArtifactError, JsonlWriter, read_json, read_jsonl
from helix.bench.base import WorkloadCase
from helix.bench.inspect import inspect_run
from helix.bench.runner import run_benchmark
from helix.bench.workloads import Smoke
from helix.config import resolve_config


@pytest.mark.parametrize("error_type", [ValueError, KeyboardInterrupt])
@pytest.mark.parametrize("stage", ["download", "load", "warmup", "generate"])
def test_partial_observations_survive_stage_failure(config, error_type, stage):
    stages = ["download", "load", "warmup", "generate"]

    class Observed(Smoke):
        def execute(self, case, context):
            context.outputs["model"] = {"revision": "pinned"}
            context.outputs["completed"] = []
            for name in stages:
                with context.phase(name):
                    if name == stage:
                        raise error_type("injected stage failure")
                context.outputs["completed"].append(name)
            return {}

    directory, summary = run_benchmark(config, Observed("cpu"))
    assert summary.status == ("cancelled" if error_type is KeyboardInterrupt else "failed")
    rows = read_jsonl(directory / "results.jsonl")[0]
    assert len(rows) == 1
    assert rows[0]["outputs"]["model"] == {"revision": "pinned"}
    assert rows[0]["outputs"]["completed"] == stages[: stages.index(stage)]
    assert rows[0]["phases"][-1]["status"] == summary.status
    assert inspect_run(directory)["integrity"] == "complete"


def test_returned_outputs_override_partial_values_without_cross_case_leaks(config):
    class Observed(Smoke):
        shared = []

        def execute(self, case, context):
            assert context.outputs == {}
            self.shared.append(case.index)
            context.outputs.update({"value": "partial", "indices": self.shared})
            return {"value": "final"}

    directory, _ = run_benchmark(config, Observed("cpu"))
    rows = read_jsonl(directory / "results.jsonl")[0]
    assert [row["outputs"]["indices"] for row in rows] == [[0], [0, 1], [0, 1, 2]]
    assert all(row["outputs"]["value"] == "final" for row in rows)


@pytest.mark.parametrize("body_error", [None, ValueError, KeyboardInterrupt])
@pytest.mark.parametrize("sync_error", [RuntimeError, KeyboardInterrupt])
def test_final_synchronization_preserves_phase_and_original_outcome(config, body_error, sync_error):
    class InterruptedSync(Smoke):
        def execute(self, case, context):
            calls = 0

            def synchronize():
                nonlocal calls
                calls += 1
                if calls == 2:
                    raise sync_error("synchronization error")

            with context.phase("execution", synchronize=synchronize):
                if body_error:
                    raise body_error("body error")
            return {}

    directory, summary = run_benchmark(config, InterruptedSync("cpu"))
    expected = body_error or sync_error
    assert summary.error.type == expected.__name__
    assert summary.status == ("cancelled" if expected is KeyboardInterrupt else "failed")
    row = read_jsonl(directory / "results.jsonl")[0][0]
    assert row["phases"][0]["status"] == summary.status
    assert inspect_run(directory)["integrity"] == "complete"


class JumpingWallClock:
    counter = 0
    wall = 0

    def now_ns(self):
        self.counter += 10_000
        return self.counter

    def utc(self):
        self.wall += 1
        return datetime(2026, 10, 4, tzinfo=UTC) - timedelta(seconds=self.wall)


def test_success_repeatability_and_local_rng(config):
    import random

    state = random.getstate()
    first, summary = run_benchmark(config, Smoke("cpu"))
    second, _ = run_benchmark(config, Smoke("cpu"))
    assert first != second
    assert summary.counts.succeeded == 3
    a = read_jsonl(first / "results.jsonl")[0]
    b = read_jsonl(second / "results.jsonl")[0]
    assert [r["outputs"] for r in a] == [r["outputs"] for r in b]
    assert a[0]["outputs"]["payload_sha256"] == (
        "a0d6aa4ff468ec8776fd0782a0fec3e3de25a43e356f8c36189110ea9d35a630"
    )
    assert random.getstate() == state
    assert inspect_run(first)["integrity"] == "complete"
    assert set(p.name for p in first.iterdir()) == {
        "manifest.json",
        "summary.json",
        "environment.json",
        "config.json",
        "events.jsonl",
        "results.jsonl",
    }


def test_wall_clock_jump_does_not_corrupt_durations(config):
    path, summary = run_benchmark(config, Smoke("cpu"), clock=JumpingWallClock())
    assert summary.duration_ns > 0
    assert inspect_run(path)["integrity"] == "complete"


def test_device_mismatch_fails_before_allocation(config):
    selected = resolve_config(overrides={"runtime.device": "mps"}, cwd=config.cwd, environ={})
    with pytest.raises(ValueError, match="Workload requested device differs from configuration"):
        run_benchmark(selected, Smoke("cpu"))
    assert not Path(selected.settings.paths.runs_dir).exists()


def test_auto_device_preserves_requested_and_resolved_identity(config):
    selected = resolve_config(overrides={"runtime.device": "auto"}, cwd=config.cwd, environ={})
    path, summary = run_benchmark(selected, Smoke("auto"))
    assert summary.device.requested == "auto"
    assert summary.device.resolved == "cpu"
    assert inspect_run(path)["integrity"] == "complete"


@pytest.mark.parametrize("count", [0, 2, 4])
def test_wrong_case_count_records_failure(config, count):
    class WrongCount(Smoke):
        def cases(self, settings):
            for index in range(count):
                yield WorkloadCase(index, {"case_index": index, "values": [1, 2, 3]})

    path, summary = run_benchmark(config, WrongCount("cpu"))
    assert summary.status == "failed"
    assert summary.error.type == "ValueError"
    assert summary.counts.requested == 3
    assert summary.counts.attempted == min(count, 3)
    assert inspect_run(path)["integrity"] == "complete"


def test_nested_phases_can_overlap_without_invalidating_case(config):
    class Nested(Smoke):
        def execute(self, case, context):
            with context.phase("outer"):
                with context.phase("middle"):
                    with context.phase("inner"):
                        pass
            return {}

    path, _ = run_benchmark(config, Nested("cpu"), clock=JumpingWallClock())
    row = read_jsonl(path / "results.jsonl")[0][0]
    assert sum(phase["duration_ns"] for phase in row["phases"]) > row["duration_ns"]
    assert inspect_run(path)["integrity"] == "complete"


@pytest.mark.parametrize(
    "exception,status", [(RuntimeError("bad case"), "failed"), (KeyboardInterrupt(), "cancelled")]
)
def test_workload_failure_and_cancellation(config, exception, status):
    class Broken(Smoke):
        def execute(self, case, context):
            if case.index == 1:
                with context.phase("broken"):
                    raise exception
            return super().execute(case, context)

    path, summary = run_benchmark(config, Broken("cpu"))
    assert summary.status == status
    assert summary.counts.attempted == 2
    assert summary.counts.succeeded == 1
    assert getattr(summary.counts, status) == 1
    assert inspect_run(path)["integrity"] == "complete"


@pytest.mark.parametrize("target", ["summary.json", "manifest.json"])
def test_finalization_failure_never_publishes_success(config, monkeypatch, target):
    from helix.bench import runner

    original = runner.atomic_json

    def fail(path, value):
        terminal = getattr(value, "status", None) != "running"
        if path.name == target and terminal:
            raise ArtifactError("publication failed")
        original(path, value)

    monkeypatch.setattr(runner, "atomic_json", fail)
    with pytest.raises(ArtifactError):
        run_benchmark(config, Smoke("cpu"))
    path = next(Path(config.settings.paths.runs_dir).iterdir())
    assert read_json(path / "manifest.json")["status"] == "running"
    assert inspect_run(path)["integrity"] == "incomplete"


def test_event_write_failure_is_not_a_workload_success(config, monkeypatch):
    original = JsonlWriter.write

    def fail(self, value):
        if getattr(value, "kind", None) == "phase.finished":
            raise ArtifactError("event disk failed")
        original(self, value)

    monkeypatch.setattr("helix.artifacts.JsonlWriter.write", fail)
    with pytest.raises(ArtifactError, match="event disk failed"):
        run_benchmark(config, Smoke("cpu"))


def test_original_error_survives_writer_cleanup(config, monkeypatch):
    original = JsonlWriter.write

    def fail(self, value):
        if getattr(value, "kind", None) == "case.started":
            raise ArtifactError("primary write failure")
        original(self, value)

    def close(self):
        self.handle.close()
        raise ArtifactError("secondary close failure")

    monkeypatch.setattr(JsonlWriter, "write", fail)
    monkeypatch.setattr(JsonlWriter, "close", close)
    with pytest.raises(ArtifactError, match="primary write failure"):
        run_benchmark(config, Smoke("cpu"))


def test_cancellation_before_first_case(config):
    class Interrupted(Smoke):
        def cases(self, config):
            raise KeyboardInterrupt()

    path, summary = run_benchmark(config, Interrupted("cpu"))
    assert summary.status == "cancelled"
    assert summary.counts.attempted == 0
    assert inspect_run(path)["integrity"] == "complete"


def test_cancellation_while_recording_leaves_incomplete_run(config, monkeypatch):
    original = JsonlWriter.write

    def interrupt(self, record):
        if getattr(record, "kind", None) == "case.finished":
            raise KeyboardInterrupt()
        original(self, record)

    monkeypatch.setattr(JsonlWriter, "write", interrupt)
    with pytest.raises(KeyboardInterrupt):
        run_benchmark(config, Smoke("cpu"))
    path = next(Path(config.settings.paths.runs_dir).iterdir())
    assert read_json(path / "manifest.json")["status"] == "running"


def test_suppressed_phase_failure_cannot_be_success(config):
    class Suppressed(Smoke):
        def execute(self, case, context):
            try:
                with context.phase("failed"):
                    raise RuntimeError("bad phase")
            except RuntimeError:
                pass
            return {}

    path, summary = run_benchmark(config, Suppressed("cpu"))
    assert summary.status == "failed"
    assert inspect_run(path)["integrity"] == "complete"


@pytest.mark.parametrize("operation", ["flush", "close"])
def test_stream_publication_failure_preserves_running_marker(config, monkeypatch, operation):
    original = getattr(JsonlWriter, operation)

    def fail(self):
        original(self)
        if self.path.name == "results.jsonl":
            raise ArtifactError(f"{operation} failed")

    monkeypatch.setattr(JsonlWriter, operation, fail)
    with pytest.raises(ArtifactError, match=f"{operation} failed"):
        run_benchmark(config, Smoke("cpu"))
    path = next(Path(config.settings.paths.runs_dir).iterdir())
    assert read_json(path / "manifest.json")["status"] == "running"
