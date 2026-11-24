use chrono::{DateTime, Datelike, SecondsFormat, Timelike, Utc};
use serde::{Deserialize, Deserializer, Serialize, Serializer, de::Error};
use serde_json::{Map, Value};
use std::collections::BTreeMap;

// Parse the supplied offset before converting: DateTime<Utc> alone would accept
// a non-UTC timestamp and silently normalize it.
fn utc<'de, D: Deserializer<'de>>(deserializer: D) -> Result<DateTime<Utc>, D::Error> {
    let text = String::deserialize(deserializer)?;
    parse_utc(&text).map_err(D::Error::custom)
}

fn optional_utc<'de, D: Deserializer<'de>>(
    deserializer: D,
) -> Result<Option<DateTime<Utc>>, D::Error> {
    let text = Option::<String>::deserialize(deserializer)?;
    text.as_deref()
        .map(parse_utc)
        .transpose()
        .map_err(D::Error::custom)
}

fn parse_utc(text: &str) -> Result<DateTime<Utc>, String> {
    let timestamp = DateTime::parse_from_rfc3339(text).map_err(|error| error.to_string())?;
    if !(1..=9999).contains(&timestamp.year()) {
        return Err("Timestamp year is outside Python's v1 datetime range".into());
    }
    if timestamp.offset().local_minus_utc() != 0 {
        return Err("Timestamps must be timezone-aware UTC".into());
    }
    if timestamp.timestamp_subsec_nanos() >= 1_000_000_000 {
        return Err("Leap-second timestamps are not supported by v1".into());
    }
    // Python's datetime stores microseconds and truncates finer input precision.
    Ok(timestamp
        .with_nanosecond(timestamp.timestamp_subsec_micros() * 1000)
        .unwrap()
        .with_timezone(&Utc))
}

fn serialize_utc<S: Serializer>(
    timestamp: &DateTime<Utc>,
    serializer: S,
) -> Result<S::Ok, S::Error> {
    let format = if timestamp.timestamp_subsec_micros() == 0 {
        SecondsFormat::Secs
    } else {
        SecondsFormat::Micros
    };
    serializer.serialize_str(&timestamp.to_rfc3339_opts(format, true))
}

#[derive(Clone, Copy, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase", try_from = "String")]
pub(crate) enum Status {
    Running,
    Succeeded,
    Failed,
    Cancelled,
}

impl TryFrom<String> for Status {
    type Error = &'static str;

    fn try_from(value: String) -> Result<Self, Self::Error> {
        match value.as_str() {
            "running" => Ok(Self::Running),
            "succeeded" => Ok(Self::Succeeded),
            "failed" => Ok(Self::Failed),
            "cancelled" => Ok(Self::Cancelled),
            _ => Err("Expected running, succeeded, failed, or cancelled status"),
        }
    }
}

#[derive(Deserialize, Serialize, PartialEq)]
pub(crate) struct Workload {
    pub name: String,
    version: String,
    kind: String,
}

#[derive(Clone, Copy, Deserialize, Serialize, PartialEq)]
#[serde(rename_all = "lowercase", try_from = "String")]
pub(crate) enum DeviceChoice {
    Cpu,
    Cuda,
    Mps,
    Auto,
}

impl TryFrom<String> for DeviceChoice {
    type Error = &'static str;

    fn try_from(value: String) -> Result<Self, Self::Error> {
        match value.as_str() {
            "cpu" => Ok(Self::Cpu),
            "cuda" => Ok(Self::Cuda),
            "mps" => Ok(Self::Mps),
            "auto" => Ok(Self::Auto),
            _ => Err("Expected cpu, cuda, mps, or auto device"),
        }
    }
}

#[derive(Deserialize, Serialize, PartialEq)]
pub(crate) struct Device {
    pub requested: DeviceChoice,
    resolved: DeviceChoice,
    name: String,
    torch_version: Option<String>,
    cuda_runtime: Option<String>,
    total_memory_bytes: Option<u64>,
    compute_capability: Option<String>,
    driver_version: Option<String>,
    torch_num_threads: Option<u64>,
    #[serde(default = "host_clock")]
    timing_mode: String,
}

fn host_clock() -> String {
    "host_perf_counter".into()
}

impl Device {
    fn validate(&self) -> Result<(), &'static str> {
        if self.resolved == DeviceChoice::Auto {
            return Err("Resolved device must be cpu, cuda, or mps");
        }
        Ok(())
    }
}

#[derive(Deserialize, Serialize)]
pub(crate) struct Manifest {
    schema_version: u64,
    pub run_id: String,
    pub workload: Workload,
    pub device: Device,
    pub status: Status,
    #[serde(deserialize_with = "utc", serialize_with = "serialize_utc")]
    pub started_at_utc: DateTime<Utc>,
    #[serde(default, deserialize_with = "optional_utc")]
    pub finished_at_utc: Option<DateTime<Utc>>,
    pub artifacts: BTreeMap<String, String>,
}

impl Manifest {
    pub(crate) fn validate(&self) -> Result<(), &'static str> {
        self.device.validate()?;
        if (self.status == Status::Running) != self.finished_at_utc.is_none() {
            return Err("Only a running manifest can omit its finish timestamp");
        }
        Ok(())
    }
}

#[derive(Deserialize, Serialize)]
pub(crate) struct ConfigurationSnapshot {
    schema_version: u64,
    pub run_id: String,
    pub resolved: Config,
    origins: BTreeMap<String, String>,
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Config {
    #[serde(default = "one")]
    schema_version: u64,
    #[serde(default)]
    paths: Paths,
    #[serde(default)]
    pub benchmark: Benchmark,
    #[serde(default)]
    pub runtime: Runtime,
}

fn one() -> u64 {
    1
}

#[derive(Deserialize, Serialize)]
#[serde(default, deny_unknown_fields)]
struct Paths {
    runs_dir: String,
}

impl Default for Paths {
    fn default() -> Self {
        Self {
            runs_dir: "runs".into(),
        }
    }
}

#[derive(Deserialize, Serialize)]
#[serde(default, deny_unknown_fields)]
pub(crate) struct Benchmark {
    seed: u64,
    pub cases: u64,
}

impl Default for Benchmark {
    fn default() -> Self {
        Self { seed: 42, cases: 3 }
    }
}

#[derive(Deserialize, Serialize)]
#[serde(default, deny_unknown_fields)]
pub(crate) struct Runtime {
    pub device: DeviceChoice,
}

impl Default for Runtime {
    fn default() -> Self {
        Self {
            device: DeviceChoice::Cpu,
        }
    }
}

impl ConfigurationSnapshot {
    pub(crate) fn validate(&self) -> Result<(), &'static str> {
        if self.resolved.schema_version != 1 {
            return Err("Expected resolved schema_version 1");
        }
        if self.resolved.paths.runs_dir.is_empty() {
            return Err("paths.runs_dir must not be empty");
        }
        if self.resolved.benchmark.cases == 0 {
            return Err("benchmark.cases must be at least one");
        }
        Ok(())
    }
}

#[derive(Deserialize, Serialize)]
struct PythonEnvironment {
    version: String,
    executable: String,
}

#[derive(Deserialize, Serialize)]
struct PlatformEnvironment {
    os: String,
    release: Option<String>,
    machine: String,
    cpu_count: Option<u64>,
}

#[derive(Deserialize, Serialize)]
struct GitEnvironment {
    #[serde(deserialize_with = "Option::deserialize")]
    sha: Option<String>,
    #[serde(deserialize_with = "Option::deserialize")]
    dirty: Option<bool>,
    #[serde(deserialize_with = "Option::deserialize")]
    root: Option<String>,
}

#[derive(Deserialize, Serialize)]
pub(crate) struct Environment {
    schema_version: u64,
    pub run_id: String,
    python: PythonEnvironment,
    helix_version: String,
    platform: PlatformEnvironment,
    dependencies: BTreeMap<String, Option<String>>,
    invocation_cwd: String,
    git: GitEnvironment,
    diagnostics: Vec<String>,
}

impl Environment {
    pub(crate) fn validate(&self) -> Result<(), &'static str> {
        if self.platform.cpu_count == Some(0) {
            return Err("platform.cpu_count must be at least one");
        }
        Ok(())
    }
}

#[derive(Deserialize, Serialize)]
pub(crate) struct Event {
    schema_version: u64,
    pub run_id: String,
    pub seq: u64,
    pub kind: String,
    #[serde(deserialize_with = "utc")]
    timestamp_utc: DateTime<Utc>,
    pub offset_ns: u64,
    pub request_id: Option<String>,
    #[serde(skip)]
    pub attributes: Map<String, Value>,
}

#[derive(Deserialize, Serialize)]
pub(crate) struct ErrorInfo {
    #[serde(rename = "type")]
    error_type: String,
    message: String,
}

#[derive(Deserialize, Serialize, PartialEq)]
pub(crate) struct Phase {
    pub phase_id: String,
    pub name: String,
    pub status: Status,
    pub duration_ns: u64,
    pub clock: String,
}

#[derive(Deserialize)]
pub(crate) struct CaseResult {
    #[serde(rename = "schema_version")]
    _schema_version: u64,
    pub run_id: String,
    pub request_id: String,
    pub case_index: u64,
    pub status: Status,
    pub duration_ns: u64,
    pub phases: Vec<Phase>,
    #[serde(rename = "outputs")]
    _outputs: BTreeMap<String, serde::de::IgnoredAny>,
    error: Option<ErrorInfo>,
}

impl CaseResult {
    pub(crate) fn validate(&self) -> Result<(), &'static str> {
        if self.status == Status::Running {
            return Err("Case results must have a terminal status");
        }
        if (self.status == Status::Succeeded) != self.error.is_none() {
            return Err("Only successful cases can omit error metadata");
        }
        for phase in &self.phases {
            if phase.status == Status::Running {
                return Err("Result phases must have a terminal status");
            }
            if self.status == Status::Succeeded && phase.status != Status::Succeeded {
                return Err("A successful case cannot contain a non-successful phase");
            }
            if phase.duration_ns > self.duration_ns {
                return Err("Phase duration exceeds case duration");
            }
        }
        Ok(())
    }
}

#[derive(Deserialize, Serialize)]
pub(crate) struct Counts {
    pub requested: u64,
    pub attempted: u64,
    pub succeeded: u64,
    pub failed: u64,
    pub cancelled: u64,
}

#[derive(Default, Deserialize, Serialize, PartialEq)]
pub(crate) struct TimingSummary {
    pub count: u64,
    pub total_ns: u64,
    #[serde(deserialize_with = "Option::deserialize")]
    pub min_ns: Option<u64>,
    #[serde(deserialize_with = "Option::deserialize")]
    pub max_ns: Option<u64>,
    #[serde(deserialize_with = "Option::deserialize")]
    pub mean_ns: Option<f64>,
}

#[derive(Deserialize, Serialize)]
pub(crate) struct Summary {
    schema_version: u64,
    pub run_id: String,
    pub workload: Workload,
    pub device: Device,
    pub status: Status,
    #[serde(deserialize_with = "utc", serialize_with = "serialize_utc")]
    pub started_at_utc: DateTime<Utc>,
    #[serde(deserialize_with = "utc", serialize_with = "serialize_utc")]
    pub finished_at_utc: DateTime<Utc>,
    pub duration_ns: u64,
    #[serde(default = "duration_scope")]
    duration_scope: String,
    pub counts: Counts,
    pub completed_case_timing: TimingSummary,
    error: Option<ErrorInfo>,
}

fn duration_scope() -> String {
    "run_execution_before_finalization".into()
}

impl Summary {
    pub(crate) fn validate(&self) -> Result<(), &'static str> {
        self.device.validate()?;
        if self.status == Status::Running {
            return Err("Summary must have a terminal status");
        }
        if self.duration_scope != "run_execution_before_finalization" {
            return Err("Unexpected duration_scope");
        }
        let counts = &self.counts;
        let total = counts
            .succeeded
            .checked_add(counts.failed)
            .and_then(|value| value.checked_add(counts.cancelled));
        if counts.requested == 0
            || counts.attempted > counts.requested
            || total != Some(counts.attempted)
        {
            return Err("Inconsistent requested, attempted, or terminal case counts");
        }
        if self.status == Status::Succeeded && counts.succeeded != counts.requested {
            return Err("A successful run must complete all requested cases");
        }
        if let Some(mean) = self.completed_case_timing.mean_ns
            && (!mean.is_finite() || mean < 0.0)
        {
            return Err("mean_ns must be finite and nonnegative");
        }
        Ok(())
    }
}
