from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, JsonValue, field_validator, model_validator

TerminalStatus = Literal["succeeded", "failed", "cancelled"]
DeviceChoice = Literal["cpu", "cuda", "mps", "auto"]


class Record(BaseModel):
    model_config = ConfigDict(extra="ignore", allow_inf_nan=False)
    schema_version: Literal[1] = 1
    run_id: str

    @field_validator("schema_version", mode="before")
    @classmethod
    def version_is_integer(cls, value):
        if type(value) is not int:
            raise ValueError("schema_version must be an integer")
        return value

    @field_validator("*", mode="after")
    @classmethod
    def utc_timestamps(cls, value):
        if isinstance(value, datetime) and (
            value.tzinfo is None or value.utcoffset().total_seconds()
        ):
            raise ValueError("Timestamps must be timezone-aware UTC")
        return value


class ErrorInfo(BaseModel):
    type: str
    message: str

    @classmethod
    def from_exception(cls, error: BaseException):
        return cls(type=type(error).__name__, message=str(error)[:2000])


class WorkloadInfo(BaseModel):
    name: str
    version: str
    kind: str


class DeviceInfo(BaseModel):
    requested: DeviceChoice
    resolved: Literal["cpu", "cuda", "mps"]
    name: str
    torch_version: str | None = None
    cuda_runtime: str | None = None
    total_memory_bytes: int | None = None
    compute_capability: str | None = None
    driver_version: str | None = None
    torch_num_threads: int | None = None
    timing_mode: str = "host_perf_counter"


class PythonEnvironment(BaseModel):
    version: str
    executable: str


class PlatformEnvironment(BaseModel):
    os: str
    release: str | None = None
    machine: str
    cpu_count: int | None = Field(default=None, ge=1, strict=True)


class GitEnvironment(BaseModel):
    sha: str | None
    dirty: bool | None = Field(strict=True)
    root: str | None


class EnvironmentRecord(Record):
    python: PythonEnvironment
    helix_version: str
    platform: PlatformEnvironment
    dependencies: dict[str, str | None]
    invocation_cwd: str
    git: GitEnvironment
    diagnostics: list[str]


class Manifest(Record):
    workload: WorkloadInfo
    device: DeviceInfo
    status: Literal["running", "succeeded", "failed", "cancelled"]
    started_at_utc: datetime
    finished_at_utc: datetime | None = None
    artifacts: dict[str, str]

    @model_validator(mode="after")
    def terminal_timestamp(self):
        if (self.status == "running") != (self.finished_at_utc is None):
            raise ValueError("Only a running manifest can omit its finish timestamp")
        return self


class Event(Record):
    seq: int = Field(ge=0, strict=True)
    kind: str
    timestamp_utc: datetime
    offset_ns: int = Field(ge=0, strict=True)
    request_id: str | None = None
    attributes: dict[str, JsonValue] = Field(default_factory=dict)


class Phase(BaseModel):
    phase_id: str
    name: str
    status: TerminalStatus
    duration_ns: int = Field(ge=0, strict=True)
    clock: str


class CaseResult(Record):
    request_id: str
    case_index: int = Field(ge=0, strict=True)
    status: TerminalStatus
    duration_ns: int = Field(ge=0, strict=True)
    phases: list[Phase]
    outputs: dict[str, JsonValue]
    error: ErrorInfo | None = None

    @model_validator(mode="after")
    def outcome_consistency(self):
        if (self.status == "succeeded") != (self.error is None):
            raise ValueError("Only successful cases can omit error metadata")
        if self.status == "succeeded" and any(p.status != "succeeded" for p in self.phases):
            raise ValueError("A successful case cannot contain a failed phase")
        if any(phase.duration_ns > self.duration_ns for phase in self.phases):
            raise ValueError("Phase duration exceeds case duration")
        return self


class Counts(BaseModel):
    requested: int = Field(ge=1, strict=True)
    attempted: int = Field(ge=0, strict=True)
    succeeded: int = Field(ge=0, strict=True)
    failed: int = Field(ge=0, strict=True)
    cancelled: int = Field(ge=0, strict=True)

    @model_validator(mode="after")
    def consistency(self):
        if self.attempted > self.requested:
            raise ValueError("attempted exceeds requested")
        if self.attempted != self.succeeded + self.failed + self.cancelled:
            raise ValueError("attempted must equal the terminal case counts")
        return self


class TimingSummary(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False)
    count: int = Field(ge=0, strict=True)
    total_ns: int = Field(ge=0, strict=True)
    min_ns: int | None = Field(ge=0, strict=True)
    max_ns: int | None = Field(ge=0, strict=True)
    mean_ns: float | None = Field(ge=0)

    @classmethod
    def from_results(cls, results: list[CaseResult]):
        durations = [row.duration_ns for row in results if row.status == "succeeded"]
        return cls(
            count=len(durations),
            total_ns=sum(durations),
            min_ns=min(durations) if durations else None,
            max_ns=max(durations) if durations else None,
            mean_ns=sum(durations) / len(durations) if durations else None,
        )


class Summary(Record):
    workload: WorkloadInfo
    device: DeviceInfo
    status: TerminalStatus
    started_at_utc: datetime
    finished_at_utc: datetime
    duration_ns: int = Field(ge=0, strict=True)
    duration_scope: Literal["run_execution_before_finalization"] = (
        "run_execution_before_finalization"
    )
    counts: Counts
    completed_case_timing: TimingSummary
    error: ErrorInfo | None = None

    @model_validator(mode="after")
    def success_counts(self):
        if self.status == "succeeded" and self.counts.succeeded != self.counts.requested:
            raise ValueError("A successful run must complete all requested cases")
        return self
