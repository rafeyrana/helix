//! Read-only validation of Helix v1 benchmark artifacts.
//!
//! JSONL input is read one physical line at a time. Memory is proportional to
//! request/phase identities and the largest record, within bounded input limits.
//! These are input limits, not a process RSS guarantee. Counters above u64::MAX, including
//! an overflowing sum of durations, are explicitly unsupported by this port.
//! JSON nesting is limited to 128 levels.
//! Outputs are opaque JSON: this inspector does not verify hashes or execution.

mod json;
mod models;

use models::*;
use serde::de::DeserializeOwned;
use serde_json::{Value, json};
use std::collections::{HashMap, HashSet};
use std::fs::File;
use std::io::{BufRead, BufReader, Read};
use std::path::{Path, PathBuf};

type Diagnostics = Vec<Value>;

const MAX_DIAGNOSTICS: usize = 256;

struct ReadBudget {
    remaining: u64,
    record_bytes: u64,
    stopped: bool,
}

impl Default for ReadBudget {
    fn default() -> Self {
        Self {
            remaining: 64 * 1024 * 1024,
            record_bytes: 1024 * 1024,
            stopped: false,
        }
    }
}

impl ReadBudget {
    fn read_limit(&self) -> u64 {
        self.remaining.min(self.record_bytes) + 1
    }

    fn consume(
        &mut self,
        bytes: usize,
        file: &str,
        line: Option<u64>,
        diagnostics: &mut Diagnostics,
    ) -> bool {
        if bytes as u64 > self.remaining || bytes as u64 > self.record_bytes {
            self.stopped = true;
            issue(
                diagnostics,
                "resource_limit",
                "Input exceeds the cumulative byte or record-size limit",
                file,
                line,
            );
            return false;
        }
        self.remaining -= bytes as u64;
        true
    }
}

fn issue(
    diagnostics: &mut Diagnostics,
    code: &str,
    message: impl std::fmt::Display,
    file: &str,
    line: Option<u64>,
) {
    if diagnostics.len() >= MAX_DIAGNOSTICS {
        return;
    }
    if diagnostics.len() == MAX_DIAGNOSTICS - 1 {
        diagnostics.push(json!({
            "code": "resource_limit", "message": "Diagnostic limit reached; inspection stopped",
            "file": file, "line": line,
        }));
        return;
    }
    diagnostics.push(json!({
        "code": code, "message": message.to_string(), "file": file, "line": line,
    }));
}

// serde_json's arbitrary_precision feature preserves integer tokens. Only
// numeric fields interpreted by this inspector have a u64 range restriction;
// additive fields and arbitrary outputs can contain larger integers.
fn exceeds_counter_range(value: &Value) -> bool {
    let Some(number) = value.as_number() else {
        return false;
    };
    let token = number.to_string();
    token.bytes().all(|byte| byte.is_ascii_digit()) && token.parse::<u64>().is_err()
}

fn has_large_counter(raw: &Value, file: &str) -> bool {
    let paths: &[&str] = match file {
        "manifest.json" => &["/device/total_memory_bytes", "/device/torch_num_threads"],
        "config.json" => &["/resolved/benchmark/seed", "/resolved/benchmark/cases"],
        "environment.json" => &["/platform/cpu_count"],
        "events.jsonl" => &["/seq", "/offset_ns"],
        "results.jsonl" => &["/case_index", "/duration_ns"],
        "summary.json" => &[
            "/duration_ns",
            "/device/total_memory_bytes",
            "/device/torch_num_threads",
            "/counts/requested",
            "/counts/attempted",
            "/counts/succeeded",
            "/counts/failed",
            "/counts/cancelled",
            "/completed_case_timing/count",
            "/completed_case_timing/total_ns",
            "/completed_case_timing/min_ns",
            "/completed_case_timing/max_ns",
        ],
        _ => &[],
    };
    if paths
        .iter()
        .any(|path| raw.pointer(path).is_some_and(exceeds_counter_range))
    {
        return true;
    }
    if file == "events.jsonl" {
        let field = match raw.get("kind").and_then(Value::as_str) {
            Some("case.started" | "case.finished") => "/attributes/case_index",
            Some("phase.finished") => "/attributes/duration_ns",
            _ => return false,
        };
        return raw.pointer(field).is_some_and(exceeds_counter_range);
    }
    if file == "results.jsonl"
        && let Some(phases) = raw.get("phases").and_then(Value::as_array)
    {
        return phases
            .iter()
            .any(|phase| phase.get("duration_ns").is_some_and(exceeds_counter_range));
    }
    false
}

// Serde's derived structs also accept positional sequences. V1 records require
// JSON objects, including nested records, so enforce those shapes explicitly.
fn invalid_object_shape(raw: &Value, file: &str) -> bool {
    let paths: &[&str] = match file {
        "manifest.json" => &["/workload", "/device"],
        "config.json" => &[
            "/resolved",
            "/resolved/paths",
            "/resolved/benchmark",
            "/resolved/runtime",
        ],
        "environment.json" => &["/python", "/platform", "/git"],
        "events.jsonl" => &["/attributes"],
        "summary.json" => &["/workload", "/device", "/counts", "/completed_case_timing"],
        _ => &[],
    };
    if paths
        .iter()
        .any(|path| raw.pointer(path).is_some_and(|value| !value.is_object()))
    {
        return true;
    }
    if matches!(file, "results.jsonl" | "summary.json")
        && raw
            .get("error")
            .is_some_and(|value| !value.is_null() && !value.is_object())
    {
        return true;
    }
    file == "results.jsonl"
        && raw
            .get("phases")
            .and_then(Value::as_array)
            .is_some_and(|phases| phases.iter().any(|phase| !phase.is_object()))
}

fn decode<T: DeserializeOwned>(
    raw: Value,
    file: &str,
    line: Option<u64>,
    diagnostics: &mut Diagnostics,
    validate: impl FnOnce(&T) -> Result<(), &'static str>,
) -> Option<T> {
    if raw.get("schema_version").and_then(Value::as_u64) != Some(1) {
        issue(
            diagnostics,
            "unsupported",
            "Expected integer schema_version 1",
            file,
            line,
        );
        return None;
    }
    if file == "config.json"
        && let Some(version) = raw.pointer("/resolved/schema_version")
        && version.as_u64() != Some(1)
    {
        issue(
            diagnostics,
            "unsupported",
            "Expected integer resolved.schema_version 1",
            file,
            line,
        );
        return None;
    }
    if has_large_counter(&raw, file) {
        issue(
            diagnostics,
            "unsupported",
            "Counter or duration exceeds this Rust port's u64 range",
            file,
            line,
        );
        return None;
    }
    if invalid_object_shape(&raw, file) {
        issue(
            diagnostics,
            "invalid_record",
            "Nested records must be JSON objects",
            file,
            line,
        );
        return None;
    }
    match serde_json::from_value::<T>(raw) {
        Ok(record) => match validate(&record) {
            Ok(()) => Some(record),
            Err(error) => {
                issue(diagnostics, "invalid_record", error, file, line);
                None
            }
        },
        Err(error) => {
            issue(diagnostics, "invalid_record", error, file, line);
            None
        }
    }
}

fn load<T: DeserializeOwned>(
    directory: &Path,
    name: &str,
    budget: &mut ReadBudget,
    diagnostics: &mut Diagnostics,
    validate: impl FnOnce(&T) -> Result<(), &'static str>,
) -> Option<T> {
    if budget.stopped || diagnostics.len() >= MAX_DIAGNOSTICS {
        return None;
    }
    let file = match File::open(directory.join(name)) {
        Ok(file) => file,
        Err(error) => {
            let code = if error.kind() == std::io::ErrorKind::NotFound {
                "missing_record"
            } else {
                "invalid_record"
            };
            issue(diagnostics, code, error, name, None);
            return None;
        }
    };
    let raw = read_document(file, name, budget, diagnostics)?;
    decode(raw, name, None, diagnostics, validate)
}

fn read_document(
    input: impl Read,
    name: &str,
    budget: &mut ReadBudget,
    diagnostics: &mut Diagnostics,
) -> Option<Value> {
    let mut bytes = Vec::new();
    if let Err(error) = input.take(budget.read_limit()).read_to_end(&mut bytes) {
        budget.stopped = true;
        issue(diagnostics, "invalid_record", error, name, None);
        return None;
    }
    if !budget.consume(bytes.len(), name, None, diagnostics) {
        return None;
    }
    let raw = match json::read(bytes.as_slice()) {
        Ok(raw) if raw.is_object() => raw,
        Ok(_) => {
            issue(
                diagnostics,
                "invalid_record",
                "Expected a JSON object with finite numbers",
                name,
                None,
            );
            return None;
        }
        Err(error) => {
            issue(diagnostics, "invalid_record", error, name, None);
            return None;
        }
    };
    Some(raw)
}

fn read_stream(
    directory: &Path,
    name: &str,
    budget: &mut ReadBudget,
    diagnostics: &mut Diagnostics,
    visit: impl FnMut(Value, u64, &mut Diagnostics),
) {
    if budget.stopped || diagnostics.len() >= MAX_DIAGNOSTICS {
        return;
    }
    let file = match File::open(directory.join(name)) {
        Ok(file) => file,
        Err(error) => {
            let code = if error.kind() == std::io::ErrorKind::NotFound {
                "missing_stream"
            } else {
                "stream_io"
            };
            issue(diagnostics, code, error, name, None);
            return;
        }
    };
    scan_stream(file, name, budget, diagnostics, visit);
}

fn scan_stream(
    input: impl Read,
    name: &str,
    budget: &mut ReadBudget,
    diagnostics: &mut Diagnostics,
    mut visit: impl FnMut(Value, u64, &mut Diagnostics),
) {
    // Limit the underlying file too: BufReader must not read ahead beyond the
    // cumulative budget. One extra byte distinguishes an exact fit from excess.
    let mut reader = BufReader::new(input.take(budget.remaining + 1));
    let mut bytes = Vec::new();
    let mut line = 0_u64;
    loop {
        if diagnostics.len() >= MAX_DIAGNOSTICS {
            break;
        }
        bytes.clear();
        match (&mut reader)
            .take(budget.read_limit())
            .read_until(b'\n', &mut bytes)
        {
            Ok(0) => break,
            Ok(_) => line += 1,
            Err(error) => {
                budget.stopped = true;
                issue(diagnostics, "stream_io", error, name, Some(line + 1));
                break;
            }
        }
        if !budget.consume(bytes.len(), name, Some(line), diagnostics) {
            break;
        }
        let terminated = bytes.last() == Some(&b'\n');
        let raw = match json::read(bytes.as_slice()) {
            Ok(raw) if raw.is_object() => raw,
            parsed => {
                let message = match parsed {
                    Err(error) => error.to_string(),
                    Ok(_) => "Expected a JSON object with finite numbers".into(),
                };
                let code = if terminated {
                    "corrupt_line"
                } else {
                    "truncated_tail"
                };
                issue(diagnostics, code, message, name, Some(line));
                continue;
            }
        };
        if !terminated {
            issue(
                diagnostics,
                "unterminated_line",
                "Missing final newline",
                name,
                Some(line),
            );
        }
        visit(raw, line, diagnostics);
    }
}

struct CaseStart {
    index: Option<u64>,
    offset: u64,
}

struct CaseFinish {
    index: Option<u64>,
    status: Option<Status>,
    offset: u64,
}

enum PhaseState {
    Active { name: String, offset: u64 },
    Finished(Phase),
}

#[derive(Default)]
struct CaseState {
    start: Option<CaseStart>,
    finish: Option<CaseFinish>,
    phases: HashMap<String, PhaseState>,
    result_seen: bool,
}

#[derive(Default)]
struct EventState {
    count: u64,
    previous_offset: Option<u64>,
    run_starts: u64,
    run_finishes: u64,
    terminal_status: Option<Status>,
    terminal_offset: u64,
    execution_end: u64,
    case_starts: u64,
    case_indices: HashMap<u64, String>,
    completed_phases: u64,
    cases: HashMap<String, CaseState>,
}

fn terminal_status(value: Option<&Value>) -> Option<Status> {
    match value.and_then(Value::as_str) {
        Some("succeeded") => Some(Status::Succeeded),
        Some("failed") => Some(Status::Failed),
        Some("cancelled") => Some(Status::Cancelled),
        _ => None,
    }
}

impl EventState {
    fn observe(
        &mut self,
        event: Event,
        line: u64,
        manifest: &Manifest,
        diagnostics: &mut Diagnostics,
    ) {
        let file = "events.jsonl";
        if event.run_id != manifest.run_id {
            issue(
                diagnostics,
                "identity",
                "Run ID differs from manifest",
                file,
                Some(line),
            );
        }
        if event.seq != self.count
            || self
                .previous_offset
                .is_some_and(|offset| event.offset_ns < offset)
        {
            issue(
                diagnostics,
                "event_order",
                "Discontinuous sequence or decreasing offset",
                file,
                Some(line),
            );
        }
        if self.run_finishes != 0 {
            issue(
                diagnostics,
                "lifecycle",
                "run.finished must be last",
                file,
                Some(line),
            );
        }
        self.previous_offset = Some(event.offset_ns);
        self.count += 1;
        let attributes = &event.attributes;
        match event.kind.as_str() {
            "run.started" => {
                self.run_starts += 1;
                self.execution_end = self.execution_end.max(event.offset_ns);
                if attributes.get("workload").and_then(Value::as_str)
                    != Some(&manifest.workload.name)
                {
                    issue(
                        diagnostics,
                        "workload",
                        "Event workload differs from manifest",
                        file,
                        Some(line),
                    );
                }
                if self.count != 1 {
                    issue(
                        diagnostics,
                        "lifecycle",
                        "run.started must be first",
                        file,
                        Some(line),
                    );
                }
            }
            "run.finished" => {
                self.run_finishes += 1;
                self.terminal_offset = event.offset_ns;
                self.terminal_status = terminal_status(attributes.get("status"));
                if self.terminal_status.is_none() {
                    issue(
                        diagnostics,
                        "lifecycle",
                        "run.finished requires a terminal status",
                        file,
                        Some(line),
                    );
                }
            }
            "case.started" | "case.finished" | "phase.started" | "phase.finished" => {
                let Some(rid) = event.request_id.as_deref().filter(|rid| !rid.is_empty()) else {
                    issue(
                        diagnostics,
                        "identity",
                        "Case/phase event requires a request ID",
                        file,
                        Some(line),
                    );
                    return;
                };
                let case = self.cases.entry(rid.to_owned()).or_default();
                match event.kind.as_str() {
                    "case.started" => {
                        let index = attributes.get("case_index").and_then(Value::as_u64);
                        if index != Some(self.case_starts) {
                            issue(
                                diagnostics,
                                "case_index",
                                "Case indices must be consecutive nonnegative integers",
                                file,
                                Some(line),
                            );
                        }
                        if case.start.is_some() || case.finish.is_some() {
                            issue(
                                diagnostics,
                                "case_lifecycle",
                                "Duplicate or out-of-order case start",
                                file,
                                Some(line),
                            );
                        }
                        if case.start.is_none() {
                            self.case_starts += 1;
                            case.start = Some(CaseStart {
                                index,
                                offset: event.offset_ns,
                            });
                            if let Some(index) = index {
                                self.case_indices
                                    .entry(index)
                                    .or_insert_with(|| rid.to_owned());
                            }
                        }
                    }
                    "case.finished" => {
                        self.execution_end = self.execution_end.max(event.offset_ns);
                        let index = attributes.get("case_index").and_then(Value::as_u64);
                        let status = terminal_status(attributes.get("status"));
                        if index.is_none() || status.is_none() {
                            issue(
                                diagnostics,
                                "case_payload",
                                "Case finish requires an integer case_index and terminal status",
                                file,
                                Some(line),
                            );
                        }
                        if case.start.is_none() || case.finish.is_some() {
                            issue(
                                diagnostics,
                                "case_lifecycle",
                                "Unmatched or duplicate case finish",
                                file,
                                Some(line),
                            );
                        }
                        if case
                            .start
                            .as_ref()
                            .is_some_and(|start| start.index != index)
                        {
                            issue(
                                diagnostics,
                                "case_index",
                                "Case finish index differs from start",
                                file,
                                Some(line),
                            );
                        }
                        if case
                            .phases
                            .values()
                            .any(|phase| matches!(phase, PhaseState::Active { .. }))
                        {
                            issue(
                                diagnostics,
                                "phase_lifecycle",
                                "Case finished with active phases",
                                file,
                                Some(line),
                            );
                        }
                        if case.finish.is_none() {
                            case.finish = Some(CaseFinish {
                                index,
                                status,
                                offset: event.offset_ns,
                            });
                        }
                    }
                    _ => {
                        let phase_id = attributes.get("phase_id").and_then(Value::as_str);
                        let name = attributes.get("phase").and_then(Value::as_str);
                        let (Some(phase_id), Some(name)) = (phase_id, name) else {
                            issue(
                                diagnostics,
                                "phase_payload",
                                "Phase requires string name and ID",
                                file,
                                Some(line),
                            );
                            return;
                        };
                        if case.start.is_none() || case.finish.is_some() {
                            issue(
                                diagnostics,
                                "phase_lifecycle",
                                "Phase outside a running case",
                                file,
                                Some(line),
                            );
                            return;
                        }
                        if event.kind == "phase.started" {
                            if case.phases.contains_key(phase_id) {
                                issue(
                                    diagnostics,
                                    "phase_lifecycle",
                                    "Duplicate phase start",
                                    file,
                                    Some(line),
                                );
                            } else {
                                case.phases.insert(
                                    phase_id.to_owned(),
                                    PhaseState::Active {
                                        name: name.to_owned(),
                                        offset: event.offset_ns,
                                    },
                                );
                            }
                            return;
                        }
                        let Some(PhaseState::Active {
                            name: start_name,
                            offset,
                        }) = case.phases.get(phase_id)
                        else {
                            issue(
                                diagnostics,
                                "phase_lifecycle",
                                "Unmatched or duplicate phase finish",
                                file,
                                Some(line),
                            );
                            return;
                        };
                        let duration = attributes.get("duration_ns").and_then(Value::as_u64);
                        let status = terminal_status(attributes.get("status"));
                        let clock = attributes.get("clock").and_then(Value::as_str);
                        let span = event.offset_ns.checked_sub(*offset);
                        let valid_duration = duration
                            .zip(span)
                            .is_some_and(|(duration, span)| duration <= span);
                        if name != start_name
                            || !valid_duration
                            || status.is_none()
                            || clock.is_none()
                        {
                            issue(
                                diagnostics,
                                "phase_payload",
                                "Invalid phase finish fields",
                                file,
                                Some(line),
                            );
                            return;
                        }
                        if let (Some(duration_ns), Some(status), Some(clock)) =
                            (duration, status, clock)
                        {
                            case.phases.insert(
                                phase_id.to_owned(),
                                PhaseState::Finished(Phase {
                                    phase_id: phase_id.to_owned(),
                                    name: name.to_owned(),
                                    status,
                                    duration_ns,
                                    clock: clock.to_owned(),
                                }),
                            );
                            self.completed_phases += 1;
                        }
                    }
                }
            }
            _ => issue(
                diagnostics,
                "unknown_event",
                format!("Unrecognized event kind: {}", event.kind),
                file,
                Some(line),
            ),
        }
    }
}

#[derive(Default)]
struct Results {
    indices: HashSet<u64>,
    attempted: u64,
    succeeded: u64,
    failed: u64,
    cancelled: u64,
    phases: u64,
    timing: TimingSummary,
}

impl Results {
    fn observe(
        &mut self,
        row: CaseResult,
        line: u64,
        manifest: &Manifest,
        events: &mut EventState,
        diagnostics: &mut Diagnostics,
    ) {
        let file = "results.jsonl";
        if row.run_id != manifest.run_id {
            issue(
                diagnostics,
                "identity",
                "Run ID differs from manifest",
                file,
                Some(line),
            );
        }
        if events
            .case_indices
            .get(&row.case_index)
            .is_some_and(|rid| rid != &row.request_id)
        {
            issue(
                diagnostics,
                "case_result",
                "Case index belongs to a different request",
                file,
                Some(line),
            );
        }
        let case = events.cases.entry(row.request_id.clone()).or_default();
        let unique_index = self.indices.insert(row.case_index);
        if case.result_seen || !unique_index {
            issue(
                diagnostics,
                "case_identity",
                "Duplicate request ID or case index",
                file,
                Some(line),
            );
        }
        case.result_seen = true;
        let running = manifest.status == Status::Running;
        if case.start.is_none() || case.finish.is_none() {
            // The writer publishes results before case.finished, and buffered
            // event writes may be lost on interruption of a still-running run.
            let code = if running {
                "pending_case"
            } else {
                "case_result"
            };
            issue(
                diagnostics,
                code,
                "Result is missing lifecycle events",
                file,
                Some(line),
            );
        }
        if case
            .start
            .as_ref()
            .is_some_and(|start| start.index != Some(row.case_index))
            || case.finish.as_ref().is_some_and(|finish| {
                finish.index != Some(row.case_index) || finish.status != Some(row.status)
            })
        {
            issue(
                diagnostics,
                "case_result",
                "Result differs from its lifecycle events",
                file,
                Some(line),
            );
        }
        if let (Some(start), Some(finish)) = (&case.start, &case.finish)
            && finish
                .offset
                .checked_sub(start.offset)
                .is_none_or(|span| row.duration_ns > span)
        {
            issue(
                diagnostics,
                "case_timing",
                "Case duration exceeds its lifecycle span",
                file,
                Some(line),
            );
        }
        let mut phase_ids = HashSet::new();
        for phase in &row.phases {
            if !phase_ids.insert(&phase.phase_id) {
                issue(
                    diagnostics,
                    "phase_result",
                    "Duplicate phase ID in result",
                    file,
                    Some(line),
                );
            }
            match case.phases.get(&phase.phase_id) {
                Some(PhaseState::Finished(observed)) if observed == phase => {}
                Some(PhaseState::Finished(_)) => issue(
                    diagnostics,
                    "phase_result",
                    "Result phase differs from its event",
                    file,
                    Some(line),
                ),
                Some(PhaseState::Active { name, .. }) if name != &phase.name => {
                    issue(
                        diagnostics,
                        "phase_result",
                        "Result phase name differs from its start",
                        file,
                        Some(line),
                    );
                }
                _ => {
                    let code = if running && case.finish.is_none() {
                        "pending_phase"
                    } else {
                        "phase_result"
                    };
                    issue(
                        diagnostics,
                        code,
                        "Result phase is missing a finish event",
                        file,
                        Some(line),
                    );
                }
            }
        }
        if case.finish.is_some() && case.phases.keys().any(|id| !phase_ids.contains(id)) {
            issue(
                diagnostics,
                "phase_result",
                "Finished case has event phases missing from its result",
                file,
                Some(line),
            );
        }
        self.attempted += 1;
        self.phases += row.phases.len() as u64;
        match row.status {
            Status::Succeeded => {
                self.succeeded += 1;
                self.timing.count += 1;
                if let Some(total) = self.timing.total_ns.checked_add(row.duration_ns) {
                    self.timing.total_ns = total;
                } else {
                    issue(
                        diagnostics,
                        "unsupported",
                        "Sum of successful case durations exceeds this Rust port's u64 range",
                        file,
                        Some(line),
                    );
                }
                self.timing.min_ns = Some(
                    self.timing
                        .min_ns
                        .map_or(row.duration_ns, |value| value.min(row.duration_ns)),
                );
                self.timing.max_ns = Some(
                    self.timing
                        .max_ns
                        .map_or(row.duration_ns, |value| value.max(row.duration_ns)),
                );
            }
            Status::Failed => self.failed += 1,
            Status::Cancelled => self.cancelled += 1,
            Status::Running => {} // Rejected by CaseResult::validate.
        }
    }
}

// Round the exact integer ratio once, to nearest-even f64. Casting the total
// before division loses information above 2^53 (for example 9007199254740993/3).
fn mean_ns(total: u64, count: u64) -> Option<f64> {
    if count == 0 {
        return None;
    }
    if total == 0 {
        return Some(0.0);
    }
    let mut exponent = count.leading_zeros() as i32 - total.leading_zeros() as i32;
    let below_power = if exponent >= 0 {
        (total as u128) < (count as u128) << exponent
    } else {
        (total as u128) << -exponent < count as u128
    };
    if below_power {
        exponent -= 1;
    }
    let shift = 52 - exponent;
    // For nonzero u64 inputs these scaled operands use at most 117 bits.
    let (numerator, denominator) = if shift >= 0 {
        ((total as u128) << shift, count as u128)
    } else {
        (total as u128, (count as u128) << -shift)
    };
    let mut significand = numerator / denominator;
    let twice_remainder = (numerator % denominator) * 2;
    if twice_remainder > denominator || (twice_remainder == denominator && significand % 2 != 0) {
        significand += 1;
    }
    Some((significand as f64) * 2_f64.powi(exponent - 52))
}

fn absolute_directory(directory: &Path) -> PathBuf {
    let mut expanded = directory.to_path_buf();
    if let Ok(rest) = directory.strip_prefix("~")
        && let Some(home) = std::env::var_os("HOME")
    {
        expanded = PathBuf::from(home).join(rest);
    }
    expanded
        .canonicalize()
        .or_else(|_| std::path::absolute(&expanded))
        .unwrap_or(expanded)
}

/// Inspect fixed v1 artifact filenames without executing a workload or changing
/// the run. A complete report certifies artifact consistency, not output truth.
pub fn inspect_run(directory: &std::path::Path) -> serde_json::Value {
    inspect_with_budget(directory, ReadBudget::default())
}

fn inspect_with_budget(directory: &Path, mut budget: ReadBudget) -> Value {
    let directory = absolute_directory(directory);
    let mut report = json!({
        "path": directory.to_string_lossy(), "recorded_status": null,
        "integrity": "invalid", "diagnostics": [], "run_id": null, "summary": null,
    });
    let mut diagnostics = Vec::new();
    let Some(manifest) = load::<Manifest>(
        &directory,
        "manifest.json",
        &mut budget,
        &mut diagnostics,
        Manifest::validate,
    ) else {
        if diagnostics
            .iter()
            .any(|issue| issue["code"] == "unsupported" || issue["code"] == "resource_limit")
        {
            report["integrity"] = json!("unsupported");
        } else if directory.is_dir()
            && diagnostics
                .iter()
                .any(|issue| issue["code"] == "missing_record")
        {
            report["integrity"] = json!("incomplete");
        }
        report["diagnostics"] = json!(diagnostics);
        return report;
    };
    report["recorded_status"] = json!(manifest.status);
    report["run_id"] = json!(manifest.run_id);
    let expected_artifacts = [
        ("config", "config.json"),
        ("environment", "environment.json"),
        ("events", "events.jsonl"),
        ("results", "results.jsonl"),
        ("summary", "summary.json"),
    ];
    if manifest.artifacts.len() != expected_artifacts.len()
        || expected_artifacts
            .iter()
            .any(|(key, name)| manifest.artifacts.get(*key).map(String::as_str) != Some(*name))
    {
        issue(
            &mut diagnostics,
            "artifact_map",
            "Unexpected artifact filenames",
            "manifest.json",
            None,
        );
    }
    let config = load::<ConfigurationSnapshot>(
        &directory,
        "config.json",
        &mut budget,
        &mut diagnostics,
        ConfigurationSnapshot::validate,
    );
    if let Some(config) = &config {
        if config.run_id != manifest.run_id {
            issue(
                &mut diagnostics,
                "identity",
                "Run ID differs from manifest",
                "config.json",
                None,
            );
        }
        if config.resolved.runtime.device != manifest.device.requested {
            issue(
                &mut diagnostics,
                "device",
                "Requested device differs from config",
                "manifest.json",
                None,
            );
        }
    }
    if let Some(environment) = load::<Environment>(
        &directory,
        "environment.json",
        &mut budget,
        &mut diagnostics,
        Environment::validate,
    ) && environment.run_id != manifest.run_id
    {
        issue(
            &mut diagnostics,
            "identity",
            "Run ID differs from manifest",
            "environment.json",
            None,
        );
    }
    let mut events = EventState::default();
    read_stream(
        &directory,
        "events.jsonl",
        &mut budget,
        &mut diagnostics,
        |raw, line, diagnostics| {
            // Preserve the parsed attribute values: from_value::<Value> would
            // reinterpret serde_json's reserved number key inside objects.
            let attributes = raw
                .get("attributes")
                .and_then(Value::as_object)
                .cloned()
                .unwrap_or_default();
            if let Some(mut event) =
                decode::<Event>(raw, "events.jsonl", Some(line), diagnostics, |_| Ok(()))
            {
                event.attributes = attributes;
                events.observe(event, line, &manifest, diagnostics);
            }
        },
    );
    if (events.count != 0 || manifest.status != Status::Running) && events.run_starts != 1 {
        issue(
            &mut diagnostics,
            "lifecycle",
            "Expected one run.started event",
            "events.jsonl",
            None,
        );
    }
    let mut results = Results::default();
    read_stream(
        &directory,
        "results.jsonl",
        &mut budget,
        &mut diagnostics,
        |raw, line, diagnostics| {
            if let Some(row) = decode::<CaseResult>(
                raw,
                "results.jsonl",
                Some(line),
                diagnostics,
                CaseResult::validate,
            ) {
                results.observe(row, line, &manifest, &mut events, diagnostics);
            }
        },
    );
    results.timing.mean_ns = mean_ns(results.timing.total_ns, results.timing.count);
    if manifest.status != Status::Running {
        if let Some(summary) = load::<Summary>(
            &directory,
            "summary.json",
            &mut budget,
            &mut diagnostics,
            Summary::validate,
        ) {
            if summary.run_id != manifest.run_id
                || summary.status != manifest.status
                || summary.workload != manifest.workload
                || summary.device != manifest.device
                || summary.started_at_utc != manifest.started_at_utc
                || Some(summary.finished_at_utc) != manifest.finished_at_utc
            {
                issue(
                    &mut diagnostics,
                    "summary",
                    "Summary differs from manifest",
                    "summary.json",
                    None,
                );
            }
            if summary.duration_ns < events.execution_end
                || (events.run_finishes == 1 && summary.duration_ns > events.terminal_offset)
            {
                issue(
                    &mut diagnostics,
                    "run_timing",
                    "Run duration falls outside its execution span",
                    "summary.json",
                    None,
                );
            }
            let counts = &summary.counts;
            let requested = config
                .as_ref()
                .map(|config| config.resolved.benchmark.cases);
            if Some(counts.requested) != requested
                || counts.attempted != results.attempted
                || counts.succeeded != results.succeeded
                || counts.failed != results.failed
                || counts.cancelled != results.cancelled
                || summary.completed_case_timing != results.timing
            {
                issue(
                    &mut diagnostics,
                    "summary_counts",
                    "Summary differs from result rows/config",
                    "summary.json",
                    None,
                );
            }
            // Typed serialization drops additive fields just as the Python model does.
            match serde_json::to_value(summary) {
                Ok(value) => report["summary"] = value,
                Err(error) => issue(
                    &mut diagnostics,
                    "invalid_record",
                    error,
                    "summary.json",
                    None,
                ),
            }
        }
        if events.run_finishes != 1 || events.terminal_status != Some(manifest.status) {
            issue(
                &mut diagnostics,
                "lifecycle",
                "Expected one matching terminal event",
                "events.jsonl",
                None,
            );
        }
        if events.cases.values().any(|case| {
            case.start.is_none()
                || case.finish.is_none()
                || !case.result_seen
                || case
                    .phases
                    .values()
                    .any(|phase| matches!(phase, PhaseState::Active { .. }))
        }) {
            issue(
                &mut diagnostics,
                "lifecycle",
                "Unfinished or missing cases/phases",
                "events.jsonl",
                None,
            );
        }
        if events.completed_phases != results.phases {
            issue(
                &mut diagnostics,
                "phase_result",
                "Event/result phase counts differ",
                "results.jsonl",
                None,
            );
        }
    }
    let integrity = if diagnostics
        .iter()
        .any(|issue| issue["code"] == "unsupported" || issue["code"] == "resource_limit")
    {
        "unsupported"
    } else if manifest.status == Status::Running {
        let severe = diagnostics.iter().any(|issue| {
            !matches!(
                issue["code"].as_str(),
                Some(
                    "truncated_tail"
                        | "unterminated_line"
                        | "missing_stream"
                        | "missing_record"
                        | "unknown_event"
                        | "pending_case"
                        | "pending_phase"
                )
            )
        });
        if severe { "invalid" } else { "incomplete" }
    } else if diagnostics
        .iter()
        .any(|issue| issue["code"] != "unknown_event")
    {
        "invalid"
    } else {
        "complete"
    };
    report["integrity"] = json!(integrity);
    report["diagnostics"] = json!(diagnostics);
    report
}

#[cfg(test)]
mod tests {
    use super::{
        MAX_DIAGNOSTICS, ReadBudget, inspect_with_budget, issue, load, mean_ns, read_document,
        read_stream, scan_stream,
    };
    use std::cell::Cell;
    use std::fs;
    use std::io::{self, Read};
    use std::path::Path;

    struct Counted<'a> {
        bytes_read: &'a Cell<usize>,
        maximum: usize,
        pattern: &'static [u8],
    }

    impl Read for Counted<'_> {
        fn read(&mut self, bytes: &mut [u8]) -> io::Result<usize> {
            let count = bytes.len().min(17);
            let start = self.bytes_read.get();
            // Fail at the read itself: a regression must not hang or allocate
            // indefinitely before an assertion after the scanner returns.
            assert!(
                start + count <= self.maximum,
                "reader consumed beyond its bound"
            );
            for (index, byte) in bytes[..count].iter_mut().enumerate() {
                *byte = self.pattern[(start + index) % self.pattern.len()];
            }
            self.bytes_read.set(start + count);
            Ok(count)
        }
    }

    #[test]
    fn cumulative_budget_is_shared_across_all_artifacts_and_accepts_exact_fit() {
        let source = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../tests/fixtures/runs/v1-smoke-success");
        let directory = tempfile::tempdir().unwrap();
        let mut bytes = 0;
        for entry in fs::read_dir(source).unwrap() {
            let entry = entry.unwrap();
            bytes += fs::copy(entry.path(), directory.path().join(entry.file_name())).unwrap();
        }
        let exact = inspect_with_budget(
            directory.path(),
            ReadBudget {
                remaining: bytes,
                ..ReadBudget::default()
            },
        );
        assert_eq!(exact["integrity"], "complete", "{exact}");
        let short = inspect_with_budget(
            directory.path(),
            ReadBudget {
                remaining: bytes - 1,
                ..ReadBudget::default()
            },
        );
        assert_eq!(short["integrity"], "unsupported", "{short}");
        assert!(
            short["diagnostics"]
                .as_array()
                .unwrap()
                .iter()
                .any(|issue| issue["code"] == "resource_limit" && issue["file"] == "summary.json")
        );
    }

    #[test]
    fn stream_limits_are_applied_before_visiting_oversized_records() {
        for (input, total, record, visits, remaining, limited) in [
            ("{}\n{}\n", 6, 3, 2, 0, false),
            ("{}\n{}\n", 5, 3, 1, 2, true),
            ("{}\n{}\n", 6, 2, 0, 6, true),
            ("{}\n", 3, 3, 1, 0, false),
        ] {
            let directory = tempfile::tempdir().unwrap();
            fs::write(directory.path().join("events.jsonl"), input).unwrap();
            let mut budget = ReadBudget {
                remaining: total,
                record_bytes: record,
                stopped: false,
            };
            let mut diagnostics = Vec::new();
            let mut count = 0;
            read_stream(
                directory.path(),
                "events.jsonl",
                &mut budget,
                &mut diagnostics,
                |_, _, _| count += 1,
            );
            assert_eq!(count, visits);
            assert_eq!(budget.remaining, remaining);
            assert_eq!(budget.stopped, limited);
            assert_eq!(diagnostics.len(), usize::from(limited));
        }
    }

    #[test]
    fn bounded_reader_does_not_drain_an_oversized_unterminated_record() {
        for (total, record, maximum_read) in [(10000, 64, 81), (64, 10000, 65)] {
            let count = Cell::new(0);
            let mut budget = ReadBudget {
                remaining: total,
                record_bytes: record,
                stopped: false,
            };
            let mut diagnostics = Vec::new();
            scan_stream(
                Counted {
                    bytes_read: &count,
                    maximum: maximum_read,
                    pattern: b" ",
                },
                "events.jsonl",
                &mut budget,
                &mut diagnostics,
                |_, _, _| panic!("oversized input must not be parsed"),
            );
            assert!(budget.stopped);
            assert!(count.get() <= maximum_read, "{} bytes read", count.get());
            assert_eq!(diagnostics[0]["code"], "resource_limit");
        }
    }

    #[test]
    fn document_reader_stops_before_allocating_an_oversized_document() {
        for (total, record) in [(10000, 64), (64, 10000)] {
            let count = Cell::new(0);
            let input = Counted {
                bytes_read: &count,
                maximum: 65,
                pattern: b" ",
            };
            let mut budget = ReadBudget {
                remaining: total,
                record_bytes: record,
                stopped: false,
            };
            let mut diagnostics = Vec::new();
            assert!(read_document(input, "manifest.json", &mut budget, &mut diagnostics).is_none());
            assert_eq!(count.get(), 65);
            assert!(budget.stopped);
            assert_eq!(diagnostics[0]["code"], "resource_limit");
        }
    }

    #[test]
    fn diagnostic_saturation_stops_both_parsing_and_visiting() {
        for pattern in [b"{bad}\n".as_slice(), b"{}\n"] {
            let count = Cell::new(0);
            let input = Counted {
                bytes_read: &count,
                maximum: MAX_DIAGNOSTICS * pattern.len() + 17,
                pattern,
            };
            let mut budget = ReadBudget {
                remaining: 100000,
                record_bytes: 64,
                stopped: false,
            };
            let mut diagnostics = Vec::new();
            let mut visits = 0;
            scan_stream(
                input,
                "events.jsonl",
                &mut budget,
                &mut diagnostics,
                |_, line, diagnostics| {
                    visits += 1;
                    assert!(
                        visits <= MAX_DIAGNOSTICS,
                        "visited after diagnostic saturation"
                    );
                    issue(
                        diagnostics,
                        "unknown_event",
                        "future observation",
                        "events.jsonl",
                        Some(line),
                    );
                },
            );
            assert_eq!(
                visits,
                if pattern == b"{}\n" {
                    MAX_DIAGNOSTICS
                } else {
                    0
                }
            );
            assert_eq!(diagnostics.len(), MAX_DIAGNOSTICS);
            assert_eq!(diagnostics.last().unwrap()["code"], "resource_limit");
        }
    }

    #[test]
    fn record_limits_count_utf8_crlf_and_json_whitespace_as_bytes() {
        let document = "{\"schema_version\":1,\"value\":\"é\"} ";
        let directory = tempfile::tempdir().unwrap();
        fs::write(directory.path().join("config.json"), document).unwrap();
        for delta in [-1_i64, 0, 1] {
            let limit = (document.len() as i64 + delta) as u64;
            let mut budget = ReadBudget {
                remaining: 1000,
                record_bytes: limit,
                stopped: false,
            };
            let mut diagnostics = Vec::new();
            let value = load::<serde_json::Value>(
                directory.path(),
                "config.json",
                &mut budget,
                &mut diagnostics,
                |_| Ok(()),
            );
            assert_eq!(value.is_some(), delta >= 0);
            assert_eq!(budget.stopped, delta < 0);
        }
        for ending in ["\r\n", "\n", ""] {
            let input = format!("{{\"x\":\"é\"}}{ending}");
            for delta in [-1_i64, 0, 1] {
                let limit = (input.len() as i64 + delta) as u64;
                let mut budget = ReadBudget {
                    remaining: 1000,
                    record_bytes: limit,
                    stopped: false,
                };
                let mut diagnostics = Vec::new();
                let mut visits = 0;
                scan_stream(
                    input.as_bytes(),
                    "events.jsonl",
                    &mut budget,
                    &mut diagnostics,
                    |_, _, _| visits += 1,
                );
                assert_eq!(visits, usize::from(delta >= 0));
                assert_eq!(budget.stopped, delta < 0);
            }
        }
    }

    #[test]
    fn mean_matches_python_integer_division_vectors() {
        // Expected IEEE-754 bits from CPython integer true division, including
        // halfway ties in both directions and the u64 boundary.
        let vectors = [
            (0_u64, 3_u64, 0x0000000000000000_u64),
            (1, 3, 0x3fd5555555555555),
            (1, u64::MAX, 0x3bf0000000000000),
            (9007199254740993, 1, 0x4340000000000000),
            (9007199254740995, 1, 0x4340000000000002),
            (9007199254740993, 3, 0x4325555555555556),
            (u64::MAX, 1, 0x43f0000000000000),
            (u64::MAX, u64::MAX - 1, 0x3ff0000000000000),
            (u64::MAX, 7, 0x43c2492492492492),
            (9223372036854775931, 13, 0x43a3b13b13b13b14),
        ];
        assert_eq!(mean_ns(0, 0), None);
        for (total, count, expected) in vectors {
            assert_eq!(
                mean_ns(total, count).unwrap().to_bits(),
                expected,
                "{total}/{count}"
            );
        }
    }
}
