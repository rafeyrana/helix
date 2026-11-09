from datetime import UTC, datetime
from uuid import UUID

import pytest

from helix.artifacts import json_bytes
from helix.ids import request_id, run_id
from helix.schemas import CaseResult, Counts, Event, TimingSummary
from helix.timing import elapsed_ns


def test_id_validity_and_uniqueness():
    identities = [run_id() for _ in range(100)]
    assert len(set(identities)) == len(identities)
    assert all(UUID(identity.removeprefix("run_")).version == 4 for identity in identities)
    assert UUID(request_id().removeprefix("req_")).version == 4


def test_duration_math():
    assert elapsed_ns(1_000, 1_999) == 999
    assert elapsed_ns(42, 42) == 0
    with pytest.raises(ValueError):
        elapsed_ns(42, 41)


@pytest.mark.parametrize("value", [float("nan"), float("inf"), -float("inf")])
def test_finite_json(value):
    with pytest.raises(ValueError):
        json_bytes({"nested": {"value": value}})


def test_record_validation():
    record = Event(
        run_id=run_id(), seq=0, kind="run.started", timestamp_utc=datetime.now(UTC), offset_ns=0
    )
    assert Event.model_validate_json(json_bytes(record)) == record
    with pytest.raises(ValueError):
        Event.model_validate({**record.model_dump(), "schema_version": True})
    with pytest.raises(ValueError):
        Event.model_validate({**record.model_dump(), "timestamp_utc": datetime.now()})
    with pytest.raises(ValueError):
        Counts(requested=3, attempted=1, succeeded=0, failed=0, cancelled=0)
    assert TimingSummary.from_results([]).mean_ns is None


def test_timing_summary_rejects_invalid_measurements():
    with pytest.raises(ValueError):
        TimingSummary(count=1, total_ns=1, min_ns=1, max_ns=1, mean_ns=float("inf"))


def test_case_rejects_phase_longer_than_execution():
    with pytest.raises(ValueError, match="Phase duration exceeds case duration"):
        CaseResult(
            run_id="run_test",
            request_id="req_test",
            case_index=0,
            status="succeeded",
            duration_ns=1,
            outputs={},
            phases=[
                {
                    "phase_id": "0",
                    "name": "work",
                    "status": "succeeded",
                    "duration_ns": 2,
                    "clock": "host_perf_counter",
                }
            ],
        )
