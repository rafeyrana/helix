from pathlib import Path

from helix.artifacts import ArtifactError, JsonlWriter, atomic_json
from helix.bench.base import CaseContext, Workload
from helix.config import ConfigurationSnapshot, ResolvedConfig
from helix.diagnostics import environment
from helix.events import EventSink
from helix.ids import request_id, run_id
from helix.schemas import (
    CaseResult,
    Counts,
    EnvironmentRecord,
    ErrorInfo,
    Manifest,
    Summary,
    TimingSummary,
)
from helix.timing import HostClock, elapsed_ns

ARTIFACTS = {
    "config": "config.json",
    "environment": "environment.json",
    "events": "events.jsonl",
    "results": "results.jsonl",
    "summary": "summary.json",
}


def allocate(root: Path, name: str, clock: HostClock) -> tuple[str, Path]:
    root.mkdir(parents=True, exist_ok=True)
    for _ in range(5):
        identity = run_id()
        directory = root / f"{clock.utc():%Y%m%dT%H%M%S%fZ}-{name}-{identity}"
        try:
            directory.mkdir()
            return identity, directory
        except FileExistsError:
            continue
    raise FileExistsError("Unable to allocate a unique run directory")


def run_benchmark(
    config: ResolvedConfig,
    workload: Workload,
    *,
    clock: HostClock | None = None,
) -> tuple[Path, Summary]:
    if workload.device.requested != config.settings.runtime.device:
        raise ValueError("Workload requested device differs from configuration")
    clock = clock or HostClock()
    identity, directory = allocate(Path(config.settings.paths.runs_dir), workload.info.name, clock)
    origin, started = clock.now_ns(), clock.utc()
    manifest = Manifest(
        run_id=identity,
        workload=workload.info,
        device=workload.device,
        status="running",
        started_at_utc=started,
        artifacts=ARTIFACTS,
    )
    atomic_json(directory / "manifest.json", manifest)
    atomic_json(
        directory / "config.json", ConfigurationSnapshot(run_id=identity, **config.snapshot())
    )
    atomic_json(
        directory / "environment.json",
        EnvironmentRecord(run_id=identity, **environment(config.cwd)),
    )
    event_writer = JsonlWriter(directory / "events.jsonl")
    result_writer = None
    try:
        result_writer = JsonlWriter(directory / "results.jsonl")
        sink = EventSink(event_writer, identity, clock, origin)
        sink.emit("run.started", workload=workload.info.name)
        rows = []
        status, error = "succeeded", None
        active_case = False
        try:
            for case in workload.cases(config.settings.benchmark):
                if type(case.index) is not int or case.index != len(rows):
                    raise ValueError("Workload case indices must be consecutive integers from zero")
                if len(rows) >= config.settings.benchmark.cases:
                    raise ValueError("Workload produced more cases than requested")
                active_case = True
                rid = request_id()
                sink.emit("case.started", rid, case_index=case.index)
                context = CaseContext(rid, sink, clock)
                case_start = clock.now_ns()
                outcome, case_status, case_error = context.outputs, "succeeded", None
                try:
                    outcome.update(workload.execute(case, context))
                    if any(phase.status != "succeeded" for phase in context.phases):
                        raise RuntimeError("Workload returned success after a non-successful phase")
                except ArtifactError:
                    raise
                except KeyboardInterrupt as exception:
                    case_status, case_error = "cancelled", ErrorInfo.from_exception(exception)
                except Exception as exception:
                    case_status, case_error = "failed", ErrorInfo.from_exception(exception)
                row = CaseResult(
                    run_id=identity,
                    request_id=rid,
                    case_index=case.index,
                    status=case_status,
                    duration_ns=elapsed_ns(case_start, clock.now_ns()),
                    phases=context.phases,
                    outputs=outcome,
                    error=case_error,
                )
                result_writer.write(row)
                sink.emit("case.finished", rid, case_index=case.index, status=case_status)
                result_writer.flush()
                event_writer.flush()
                rows.append(row)
                active_case = False
                if case_status != "succeeded":
                    status, error = case_status, case_error
                    break
            if status == "succeeded" and len(rows) != config.settings.benchmark.cases:
                raise ValueError("Workload produced fewer cases than requested")
        except KeyboardInterrupt as exception:
            if active_case:
                raise
            status, error = "cancelled", ErrorInfo.from_exception(exception)
        except Exception as exception:
            # Storage errors leave the running manifest as the incomplete marker.
            if isinstance(exception, ArtifactError) or active_case:
                raise
            status, error = "failed", ErrorInfo.from_exception(exception)
        counts = Counts(
            requested=config.settings.benchmark.cases,
            attempted=len(rows),
            succeeded=sum(r.status == "succeeded" for r in rows),
            failed=sum(r.status == "failed" for r in rows),
            cancelled=sum(r.status == "cancelled" for r in rows),
        )
        summary = Summary(
            run_id=identity,
            workload=workload.info,
            device=workload.device,
            status=status,
            started_at_utc=started,
            finished_at_utc=clock.utc(),
            duration_ns=elapsed_ns(origin, clock.now_ns()),
            counts=counts,
            completed_case_timing=TimingSummary.from_results(rows),
            error=error,
        )
        sink.emit("run.finished", status=status)
        result_writer.close()
        event_writer.close()
        atomic_json(directory / "summary.json", summary)
        manifest.status, manifest.finished_at_utc = status, summary.finished_at_utc
        atomic_json(directory / "manifest.json", manifest)
        return directory, summary
    except BaseException:
        for writer in (result_writer, event_writer):
            if writer is not None and not writer.handle.closed:
                try:
                    writer.close()
                except OSError:
                    pass
        raise
