from collections import Counter
from pathlib import Path

from helix.artifacts import read_json, read_jsonl
from helix.bench.runner import ARTIFACTS
from helix.config import ConfigurationSnapshot
from helix.schemas import CaseResult, EnvironmentRecord, Event, Manifest, Summary, TimingSummary


def inspect_run(directory: Path) -> dict:
    directory = directory.expanduser().resolve()
    report = {
        "path": str(directory),
        "recorded_status": None,
        "integrity": "invalid",
        "diagnostics": [],
        "run_id": None,
        "summary": None,
    }
    diagnostics = report["diagnostics"]

    def issue(code, message, file=None, line=None):
        diagnostics.append({"code": code, "message": str(message), "file": file, "line": line})

    def load(name, model):
        try:
            raw = read_json(directory / name)
            if type(raw.get("schema_version")) is not int or raw["schema_version"] != 1:
                issue("unsupported", "Expected schema_version 1", name)
                return None
            return model.model_validate(raw)
        except FileNotFoundError as error:
            issue("missing_record", error, name)
            return None
        except (OSError, ValueError) as error:
            issue("invalid_record", error, name)
            return None

    manifest = load("manifest.json", Manifest)
    if manifest is None:
        if any(d["code"] == "unsupported" for d in diagnostics):
            report["integrity"] = "unsupported"
        elif directory.is_dir() and any(d["code"] == "missing_record" for d in diagnostics):
            report["integrity"] = "incomplete"
        return report
    report.update(recorded_status=manifest.status, run_id=manifest.run_id)
    if manifest.artifacts != ARTIFACTS:
        issue("artifact_map", "Unexpected artifact filenames", "manifest.json")
    config = load("config.json", ConfigurationSnapshot)
    env = load("environment.json", EnvironmentRecord)
    for name, raw in (("config.json", config), ("environment.json", env)):
        if raw is not None and raw.run_id != manifest.run_id:
            issue("identity", "Run ID differs from manifest", name)
    requested = None
    if config:
        requested = config.resolved.benchmark.cases
        if config.resolved.runtime.device != manifest.device.requested:
            issue("device", "Requested device differs from config", "manifest.json")

    def records(name, model):
        try:
            raw, errors = read_jsonl(directory / name)
            diagnostics.extend(errors)
        except OSError as error:
            issue("missing_stream", error, name)
            return []
        rows = []
        for index, value in enumerate(raw, 1):
            try:
                if type(value.get("schema_version")) is not int or value["schema_version"] != 1:
                    issue("unsupported", "Expected schema_version 1", name, index)
                    continue
                row = model.model_validate(value)
                if row.run_id != manifest.run_id:
                    issue("identity", "Run ID differs from manifest", name, index)
                rows.append(row)
            except ValueError as error:
                issue("invalid_record", error, name, index)
        return rows

    events = records("events.jsonl", Event)
    results = records("results.jsonl", CaseResult)
    starts, finishes, active_phases, phases = {}, {}, {}, {}
    known = {
        "run.started",
        "run.finished",
        "case.started",
        "case.finished",
        "phase.started",
        "phase.finished",
    }
    previous_offset = -1
    run_starts, run_finishes = [], []
    for expected_seq, event in enumerate(events):
        if event.seq != expected_seq or event.offset_ns < previous_offset:
            issue(
                "event_order",
                "Discontinuous sequence or decreasing offset",
                "events.jsonl",
                expected_seq + 1,
            )
        previous_offset = event.offset_ns
        attributes, rid = event.attributes, event.request_id
        if event.kind == "run.started":
            run_starts.append(event)
            if attributes.get("workload") != manifest.workload.name:
                issue("workload", "Event workload differs from manifest", "events.jsonl")
            if expected_seq != 0:
                issue("lifecycle", "run.started must be first", "events.jsonl")
        elif event.kind == "run.finished":
            run_finishes.append(event)
            if expected_seq != len(events) - 1:
                issue("lifecycle", "run.finished must be last", "events.jsonl")
        elif event.kind in ("case.started", "case.finished", "phase.started", "phase.finished"):
            if not rid:
                issue("identity", "Case/phase event requires a request ID", "events.jsonl")
                continue
            if event.kind == "case.started":
                case_index = attributes.get("case_index")
                if type(case_index) is not int or case_index != len(starts):
                    issue("case_index", "Case indices must be consecutive integers", "events.jsonl")
                if rid in starts or rid in finishes:
                    issue("case_lifecycle", "Duplicate case start", "events.jsonl")
                starts[rid] = event
            elif event.kind == "case.finished":
                if rid not in starts or rid in finishes:
                    issue("case_lifecycle", "Unmatched or duplicate case finish", "events.jsonl")
                finishes[rid] = event
            else:
                key = rid, attributes.get("phase_id")
                if not isinstance(key[1], str) or not isinstance(attributes.get("phase"), str):
                    issue("phase_payload", "Phase requires string name and ID", "events.jsonl")
                elif rid not in starts or rid in finishes:
                    issue("phase_lifecycle", "Phase outside a running case", "events.jsonl")
                elif event.kind == "phase.started":
                    if key in active_phases or key in phases:
                        issue("phase_lifecycle", "Duplicate phase start", "events.jsonl")
                    active_phases[key] = event
                elif key not in active_phases:
                    issue("phase_lifecycle", "Unmatched phase finish", "events.jsonl")
                else:
                    start = active_phases.pop(key)
                    duration = attributes.get("duration_ns")
                    if (
                        attributes.get("phase") != start.attributes.get("phase")
                        or type(duration) is not int
                        or duration < 0
                        or duration > event.offset_ns - start.offset_ns
                        or attributes.get("status") not in ("succeeded", "failed", "cancelled")
                        or not isinstance(attributes.get("clock"), str)
                    ):
                        issue("phase_payload", "Invalid phase finish fields", "events.jsonl")
                    phases[key] = attributes
        if event.kind not in known:
            issue("unknown_event", f"Unrecognized event kind: {event.kind}", "events.jsonl")
    if (events or manifest.status != "running") and len(run_starts) != 1:
        issue("lifecycle", "Expected one run.started event", "events.jsonl")
    result_ids = [r.request_id for r in results]
    if len(set(result_ids)) != len(result_ids) or len({r.case_index for r in results}) != len(
        results
    ):
        issue("case_identity", "Duplicate request ID or case index", "results.jsonl")
    for row in results:
        started, finished = starts.get(row.request_id), finishes.get(row.request_id)
        if (
            started is None
            or finished is None
            or started.attributes.get("case_index") != row.case_index
            or finished.attributes.get("case_index") != row.case_index
            or finished.attributes.get("status") != row.status
        ):
            issue("case_result", "Result differs from its lifecycle events", "results.jsonl")
        elif row.duration_ns > finished.offset_ns - started.offset_ns:
            issue("case_timing", "Case duration exceeds its lifecycle span", "results.jsonl")
        if len({p.phase_id for p in row.phases}) != len(row.phases):
            issue("phase_result", "Duplicate phase ID in result", "results.jsonl")
        for phase in row.phases:
            expected = {
                "phase_id": phase.phase_id,
                "phase": phase.name,
                "status": phase.status,
                "duration_ns": phase.duration_ns,
                "clock": phase.clock,
            }
            observed = phases.get((row.request_id, phase.phase_id), {})
            if any(observed.get(key) != value for key, value in expected.items()):
                issue("phase_result", "Result phase differs from its event", "results.jsonl")
    if manifest.status != "running":
        summary = load("summary.json", Summary)
        if summary:
            report["summary"] = summary.model_dump(mode="json")
            if (
                summary.run_id != manifest.run_id
                or summary.status != manifest.status
                or summary.workload != manifest.workload
                or summary.device != manifest.device
                or summary.started_at_utc != manifest.started_at_utc
                or summary.finished_at_utc != manifest.finished_at_utc
            ):
                issue("summary", "Summary differs from manifest", "summary.json")
            execution_end = max(
                (e.offset_ns for e in events if e.kind in ("run.started", "case.finished")),
                default=0,
            )
            if summary.duration_ns < execution_end or (
                len(run_finishes) == 1 and summary.duration_ns > run_finishes[0].offset_ns
            ):
                issue("run_timing", "Run duration falls outside its execution span", "summary.json")
            actual = Counter(row.status for row in results)
            counts = summary.counts
            if (
                counts.requested != requested
                or counts.attempted != len(results)
                or any(
                    getattr(counts, status) != actual[status]
                    for status in ("succeeded", "failed", "cancelled")
                )
                or summary.completed_case_timing != TimingSummary.from_results(results)
            ):
                issue("summary_counts", "Summary differs from result rows/config", "summary.json")
        if len(run_finishes) != 1 or run_finishes[0].attributes.get("status") != manifest.status:
            issue("lifecycle", "Expected one matching terminal event", "events.jsonl")
        if set(starts) != set(finishes) or set(finishes) != set(result_ids) or active_phases:
            issue("lifecycle", "Unfinished or missing cases/phases", "events.jsonl")
        if len(phases) != sum(len(r.phases) for r in results):
            issue("phase_result", "Event/result phase counts differ", "results.jsonl")
    if any(d["code"] == "unsupported" for d in diagnostics):
        report["integrity"] = "unsupported"
    elif manifest.status == "running":
        severe = [
            d
            for d in diagnostics
            if d["code"]
            not in (
                "truncated_tail",
                "unterminated_line",
                "missing_stream",
                "missing_record",
                "unknown_event",
            )
        ]
        report["integrity"] = "invalid" if severe else "incomplete"
    else:
        report["integrity"] = (
            "invalid" if any(d["code"] != "unknown_event" for d in diagnostics) else "complete"
        )
    return report
