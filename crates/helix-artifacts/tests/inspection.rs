use helix_artifacts::inspect_run;
use serde_json::{Value, json};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use tempfile::TempDir;

fn fixture_path(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/fixtures/runs")
        .join(name)
}

fn copy_fixture(name: &str) -> TempDir {
    let directory = tempfile::tempdir().unwrap();
    for entry in fs::read_dir(fixture_path(name)).unwrap() {
        let entry = entry.unwrap();
        fs::copy(entry.path(), directory.path().join(entry.file_name())).unwrap();
    }
    directory
}

fn edit_record(directory: &Path, file: &str, edit: impl FnOnce(&mut Value)) {
    let path = directory.join(file);
    let mut value: Value = serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
    edit(&mut value);
    fs::write(path, serde_json::to_vec(&value).unwrap()).unwrap();
}

fn edit_stream(directory: &Path, file: &str, edit: impl FnOnce(&mut Vec<Value>)) {
    let path = directory.join(file);
    let mut rows: Vec<Value> = fs::read_to_string(&path)
        .unwrap()
        .lines()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect();
    edit(&mut rows);
    let mut output = String::new();
    for row in rows {
        output.push_str(&serde_json::to_string(&row).unwrap());
        output.push('\n');
    }
    fs::write(path, output).unwrap();
}

fn has_code(report: &Value, code: &str) -> bool {
    report["diagnostics"]
        .as_array()
        .unwrap()
        .iter()
        .any(|issue| issue["code"] == code)
}

#[test]
fn historical_terminal_runs_are_complete_independent_of_success() {
    for (name, status) in [
        ("v1-smoke-success", "succeeded"),
        ("v1-smoke-failed", "failed"),
        ("v1-smoke-cancelled", "cancelled"),
    ] {
        let report = inspect_run(&fixture_path(name));
        assert_eq!(report["integrity"], "complete", "{name}: {report}");
        assert_eq!(report["recorded_status"], status);
        assert_eq!(report["diagnostics"], json!([]));
    }
}

#[test]
fn additive_record_fields_do_not_break_old_schema_readers() {
    let directory = copy_fixture("v1-smoke-success");
    edit_record(directory.path(), "manifest.json", |record| {
        record["future_field"] = json!({"nested": true});
    });
    assert_eq!(inspect_run(directory.path())["integrity"], "complete");
}

#[test]
fn unknown_nested_configuration_is_rejected() {
    let directory = copy_fixture("v1-smoke-success");
    edit_record(directory.path(), "config.json", |record| {
        record["resolved"]["runtime"]["unsupported"] = json!(true);
    });
    assert_eq!(inspect_run(directory.path())["integrity"], "invalid");
}

#[test]
fn unsupported_record_versions_are_distinct_from_corruption() {
    for file in [
        "manifest.json",
        "config.json",
        "environment.json",
        "summary.json",
    ] {
        let directory = copy_fixture("v1-smoke-success");
        edit_record(directory.path(), file, |record| {
            record["schema_version"] = json!(2)
        });
        assert_eq!(
            inspect_run(directory.path())["integrity"],
            "unsupported",
            "{file}"
        );
    }
}

#[test]
fn metadata_identity_device_and_counts_are_cross_checked() {
    for (file, field, value) in [
        ("config.json", "run_id", json!("wrong")),
        ("environment.json", "run_id", json!("wrong")),
        ("summary.json", "run_id", json!("wrong")),
    ] {
        let directory = copy_fixture("v1-smoke-success");
        edit_record(directory.path(), file, |record| record[field] = value);
        assert_eq!(
            inspect_run(directory.path())["integrity"],
            "invalid",
            "{file}"
        );
    }
    let directory = copy_fixture("v1-smoke-success");
    edit_record(directory.path(), "summary.json", |record| {
        record["counts"]["attempted"] = json!(2);
    });
    assert_eq!(inspect_run(directory.path())["integrity"], "invalid");
    let directory = copy_fixture("v1-smoke-success");
    edit_record(directory.path(), "config.json", |record| {
        record["resolved"]["runtime"]["device"] = json!("mps");
    });
    assert!(has_code(&inspect_run(directory.path()), "device"));
}

#[test]
fn artifact_map_cannot_redirect_inspection_outside_the_run() {
    let directory = copy_fixture("v1-smoke-success");
    edit_record(directory.path(), "manifest.json", |record| {
        record["artifacts"]["events"] = json!("../events.jsonl");
    });
    let report = inspect_run(directory.path());
    assert_eq!(report["integrity"], "invalid");
    assert!(has_code(&report, "artifact_map"));
}

#[test]
fn strict_counters_reject_booleans_floats_and_negative_values() {
    for value in [json!(true), json!(1.0), json!(-1), json!("1")] {
        let directory = copy_fixture("v1-smoke-success");
        edit_stream(directory.path(), "events.jsonl", |rows| {
            rows[1]["seq"] = value
        });
        assert_eq!(inspect_run(directory.path())["integrity"], "invalid");
    }
}

#[test]
fn malformed_stream_rows_preserve_physical_line_numbers() {
    let directory = copy_fixture("v1-smoke-success");
    let original = fs::read_to_string(directory.path().join("events.jsonl")).unwrap();
    let first = original.lines().next().unwrap();
    fs::write(
        directory.path().join("events.jsonl"),
        format!("{first}\n{{bad}}\n{{\"schema_version\":1,\"seq\":true}}\n"),
    )
    .unwrap();
    let report = inspect_run(directory.path());
    assert_eq!(report["integrity"], "invalid");
    assert!(
        report["diagnostics"]
            .as_array()
            .unwrap()
            .iter()
            .any(|issue| { issue["code"] == "invalid_record" && issue["line"] == 3 }),
        "{report}"
    );
}

#[test]
fn interrupted_bootstrap_is_incomplete_but_missing_path_is_invalid() {
    let directory = copy_fixture("v1-smoke-success");
    edit_record(directory.path(), "manifest.json", |record| {
        record["status"] = json!("running");
        record["finished_at_utc"] = Value::Null;
    });
    for file in [
        "config.json",
        "environment.json",
        "events.jsonl",
        "results.jsonl",
        "summary.json",
    ] {
        fs::remove_file(directory.path().join(file)).unwrap();
    }
    assert_eq!(inspect_run(directory.path())["integrity"], "incomplete");
    assert_eq!(
        inspect_run(&directory.path().join("missing"))["integrity"],
        "invalid"
    );
}

#[test]
fn truncated_running_stream_is_not_a_complete_run() {
    let directory = copy_fixture("v1-smoke-success");
    edit_record(directory.path(), "manifest.json", |record| {
        record["status"] = json!("running");
        record["finished_at_utc"] = Value::Null;
    });
    edit_stream(directory.path(), "events.jsonl", |rows| {
        rows.pop();
    });
    let path = directory.path().join("events.jsonl");
    let mut data = fs::read(&path).unwrap();
    data.extend_from_slice(b"{\"unfinished\":");
    fs::write(path, data).unwrap();
    fs::remove_file(directory.path().join("summary.json")).unwrap();
    let report = inspect_run(directory.path());
    assert_eq!(report["integrity"], "incomplete", "{report}");
    assert!(has_code(&report, "truncated_tail"));
}

#[test]
fn invalid_utf8_and_nonfinite_numbers_are_diagnostics_not_panics() {
    for bytes in [b"\xff\n".as_slice(), b"{\"x\":NaN}\n", b"{\"x\":1e400}\n"] {
        let directory = copy_fixture("v1-smoke-success");
        fs::write(directory.path().join("results.jsonl"), bytes).unwrap();
        assert_eq!(inspect_run(directory.path())["integrity"], "invalid");
    }
}

#[test]
fn timestamps_must_have_a_utc_offset() {
    for timestamp in [
        "2026-10-04T00:00:00",
        "2026-10-04T00:00:00+01:00",
        "not-a-time",
    ] {
        let directory = copy_fixture("v1-smoke-success");
        edit_record(directory.path(), "manifest.json", |record| {
            record["started_at_utc"] = json!(timestamp);
        });
        let report = inspect_run(directory.path());
        assert_eq!(report["integrity"], "invalid");
        assert!(has_code(&report, "invalid_record"));
    }
}

#[test]
fn year_zero_is_rejected_in_required_and_optional_timestamps() {
    for (file, field) in [
        ("manifest.json", "started_at_utc"),
        ("manifest.json", "finished_at_utc"),
        ("summary.json", "started_at_utc"),
        ("summary.json", "finished_at_utc"),
        ("events.jsonl", "timestamp_utc"),
    ] {
        let directory = copy_fixture("v1-smoke-success");
        if file == "events.jsonl" {
            edit_stream(directory.path(), file, |rows| {
                rows[0][field] = json!("0000-01-01T00:00:00Z");
            });
        } else {
            edit_record(directory.path(), file, |record| {
                record[field] = json!("0000-01-01T00:00:00Z");
            });
        }
        let report = inspect_run(directory.path());
        assert_eq!(report["integrity"], "invalid", "{file}/{field}: {report}");
        assert!(has_code(&report, "invalid_record"));
    }
}

#[test]
fn event_order_and_duplicate_results_are_rejected() {
    let directory = copy_fixture("v1-smoke-success");
    edit_stream(directory.path(), "events.jsonl", |rows| {
        rows[2]["offset_ns"] = json!(0)
    });
    assert!(has_code(&inspect_run(directory.path()), "event_order"));
    let directory = copy_fixture("v1-smoke-success");
    edit_stream(directory.path(), "results.jsonl", |rows| {
        rows.push(rows[0].clone())
    });
    assert!(has_code(&inspect_run(directory.path()), "case_identity"));
}

#[test]
fn missing_terminal_event_or_summary_cannot_pass() {
    let directory = copy_fixture("v1-smoke-success");
    edit_stream(directory.path(), "events.jsonl", |rows| {
        rows.pop();
    });
    assert_eq!(inspect_run(directory.path())["integrity"], "invalid");
    let directory = copy_fixture("v1-smoke-success");
    fs::remove_file(directory.path().join("summary.json")).unwrap();
    assert_eq!(inspect_run(directory.path())["integrity"], "invalid");
}

#[test]
fn phase_results_are_checked_against_their_actual_events() {
    let directory = copy_fixture("v1-smoke-failed");
    edit_stream(directory.path(), "results.jsonl", |rows| {
        rows[0]["phases"][0]["duration_ns"] = json!(0);
    });
    assert!(has_code(&inspect_run(directory.path()), "phase_result"));
}

#[test]
fn run_and_case_durations_cannot_exceed_the_recorded_spans() {
    let directory = copy_fixture("v1-smoke-success");
    edit_record(directory.path(), "summary.json", |record| {
        record["duration_ns"] = json!(4)
    });
    assert!(has_code(&inspect_run(directory.path()), "run_timing"));
    let directory = copy_fixture("v1-smoke-success");
    edit_stream(directory.path(), "results.jsonl", |rows| {
        rows[0]["duration_ns"] = json!(3)
    });
    assert!(has_code(&inspect_run(directory.path()), "case_timing"));
}

#[test]
fn unknown_additive_events_warn_without_invalidating_a_complete_run() {
    let directory = copy_fixture("v1-smoke-success");
    edit_stream(directory.path(), "events.jsonl", |rows| {
        let mut event = rows[2].clone();
        event["kind"] = json!("future.observation");
        rows.insert(3, event);
        for (index, row) in rows.iter_mut().enumerate() {
            row["seq"] = json!(index);
        }
    });
    let report = inspect_run(directory.path());
    assert_eq!(report["integrity"], "complete", "{report}");
    assert!(has_code(&report, "unknown_event"));
}

#[test]
fn standalone_binary_contract_works_outside_the_repository() {
    let working_directory = tempfile::tempdir().unwrap();
    let output = Command::new(env!("CARGO_BIN_EXE_helix-inspect"))
        .arg(fixture_path("v1-smoke-success"))
        .current_dir(working_directory.path())
        .output()
        .unwrap();
    assert!(output.status.success(), "{:?}", output);
    let report: Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(report["integrity"], "complete");
    let output = Command::new(env!("CARGO_BIN_EXE_helix-inspect"))
        .current_dir(working_directory.path())
        .output()
        .unwrap();
    assert_eq!(output.status.code(), Some(2));
    let output = Command::new(env!("CARGO_BIN_EXE_helix-inspect"))
        .arg(fixture_path("v1-smoke-failed"))
        .current_dir(working_directory.path())
        .output()
        .unwrap();
    assert_eq!(output.status.code(), Some(1));
    let report: Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(report["integrity"], "complete");
    assert_eq!(report["recorded_status"], "failed");
    for (name, integrity) in [("v1-smoke-cancelled", "complete"), ("missing", "invalid")] {
        let output = Command::new(env!("CARGO_BIN_EXE_helix-inspect"))
            .arg(fixture_path(name))
            .current_dir(working_directory.path())
            .output()
            .unwrap();
        assert_eq!(output.status.code(), Some(1));
        let report: Value = serde_json::from_slice(&output.stdout).unwrap();
        assert_eq!(report["integrity"], integrity);
    }
    for (version, status, integrity) in [
        (1, "running", "incomplete"),
        (2, "succeeded", "unsupported"),
    ] {
        let directory = copy_fixture("v1-smoke-success");
        edit_record(directory.path(), "manifest.json", |record| {
            record["schema_version"] = json!(version);
            record["status"] = json!(status);
            if status == "running" {
                record["finished_at_utc"] = Value::Null;
            }
        });
        let output = Command::new(env!("CARGO_BIN_EXE_helix-inspect"))
            .arg(directory.path())
            .output()
            .unwrap();
        assert_eq!(output.status.code(), Some(1));
        let report: Value = serde_json::from_slice(&output.stdout).unwrap();
        assert_eq!(report["integrity"], integrity);
    }
}

#[test]
fn case_finish_indices_are_strict_integers() {
    for value in [json!(false), json!(0.0)] {
        let directory = copy_fixture("v1-smoke-success");
        edit_stream(directory.path(), "events.jsonl", |rows| {
            rows[2]["attributes"]["case_index"] = value
        });
        assert_eq!(inspect_run(directory.path())["integrity"], "invalid");
    }
}

#[test]
fn interrupted_result_publication_is_incomplete_without_contradiction() {
    let directory = copy_fixture("v1-smoke-success");
    edit_record(directory.path(), "manifest.json", |record| {
        record["status"] = json!("running");
        record["finished_at_utc"] = Value::Null;
    });
    edit_stream(directory.path(), "events.jsonl", |rows| rows.truncate(2));
    fs::remove_file(directory.path().join("summary.json")).unwrap();
    let report = inspect_run(directory.path());
    assert_eq!(report["integrity"], "incomplete", "{report}");
    edit_stream(directory.path(), "results.jsonl", |rows| {
        rows[0]["request_id"] = json!("never-started")
    });
    assert_eq!(inspect_run(directory.path())["integrity"], "invalid");
}

#[test]
fn aggregate_mean_preserves_integer_division_rounding() {
    let directory = copy_fixture("v1-smoke-success");
    let duration = 3_002_399_751_580_331_u64;
    let total = duration * 3;
    edit_record(directory.path(), "config.json", |record| {
        record["resolved"]["benchmark"]["cases"] = json!(3);
    });
    edit_stream(directory.path(), "results.jsonl", |rows| {
        let template = rows[0].clone();
        rows.clear();
        for index in 0..3 {
            let mut row = template.clone();
            row["case_index"] = json!(index);
            row["request_id"] = json!(format!("req_{index}"));
            row["duration_ns"] = json!(duration);
            rows.push(row);
        }
    });
    edit_stream(directory.path(), "events.jsonl", |rows| {
        let start = rows[1].clone();
        let finish = rows[2].clone();
        let mut terminal = rows[3].clone();
        rows.truncate(1);
        let mut offset = 0;
        for index in 0..3 {
            offset += 1;
            let mut event = start.clone();
            event["request_id"] = json!(format!("req_{index}"));
            event["attributes"]["case_index"] = json!(index);
            event["seq"] = json!(rows.len());
            event["offset_ns"] = json!(offset);
            rows.push(event);
            offset += duration;
            let mut event = finish.clone();
            event["request_id"] = json!(format!("req_{index}"));
            event["attributes"]["case_index"] = json!(index);
            event["seq"] = json!(rows.len());
            event["offset_ns"] = json!(offset);
            rows.push(event);
        }
        terminal["seq"] = json!(rows.len());
        terminal["offset_ns"] = json!(offset + 1);
        rows.push(terminal);
    });
    edit_record(directory.path(), "summary.json", |record| {
        record["counts"] =
            json!({"requested":3,"attempted":3,"succeeded":3,"failed":0,"cancelled":0});
        record["duration_ns"] = json!(total + 3);
        record["completed_case_timing"] = json!({
            "count":3,"total_ns":total,"min_ns":duration,"max_ns":duration,
            "mean_ns":3_002_399_751_580_331.0_f64,
        });
    });
    let report = inspect_run(directory.path());
    assert_eq!(report["integrity"], "complete", "{report}");
    edit_record(directory.path(), "summary.json", |record| {
        record["completed_case_timing"]["mean_ns"] = json!(3_002_399_751_580_330.5_f64);
    });
    assert!(has_code(&inspect_run(directory.path()), "summary_counts"));
}

#[test]
fn nullable_required_timing_fields_must_still_be_present() {
    let directory = copy_fixture("v1-smoke-success");
    edit_record(directory.path(), "summary.json", |record| {
        record["completed_case_timing"]
            .as_object_mut()
            .unwrap()
            .remove("mean_ns");
    });
    assert_eq!(inspect_run(directory.path())["integrity"], "invalid");
}

#[test]
fn objects_cannot_impersonate_numbers_and_opaque_objects_remain_valid() {
    let number_object = json!({"$serde_json::private::Number": "1"});
    for (file, field, integrity) in [
        ("manifest.json", "schema_version", "unsupported"),
        ("results.jsonl", "duration_ns", "invalid"),
    ] {
        let directory = copy_fixture("v1-smoke-success");
        if file.ends_with("jsonl") {
            edit_stream(directory.path(), file, |rows| {
                rows[0][field] = number_object.clone()
            });
        } else {
            edit_record(directory.path(), file, |record| {
                record[field] = number_object.clone()
            });
        }
        assert_eq!(inspect_run(directory.path())["integrity"], integrity);
    }
    let directory = copy_fixture("v1-smoke-success");
    edit_stream(directory.path(), "events.jsonl", |rows| {
        rows[1]["attributes"]["case_index"] = json!({"$serde_json::private::Number": "0"});
    });
    assert_eq!(inspect_run(directory.path())["integrity"], "invalid");

    let directory = copy_fixture("v1-smoke-success");
    edit_stream(directory.path(), "results.jsonl", |rows| {
        rows[0]["outputs"]["opaque"] = json!({"$serde_json::private::Number": "not a number"});
        rows[0]["outputs"]["large"] =
            serde_json::from_str::<Value>("184467440737095516160000").unwrap();
    });
    edit_stream(directory.path(), "events.jsonl", |rows| {
        rows[1]["attributes"]["opaque"] = json!({"$serde_json::private::Number": "not a number"});
    });
    assert_eq!(inspect_run(directory.path())["integrity"], "complete");
}

#[test]
fn large_counters_are_explicitly_unsupported() {
    let overflow: Value = serde_json::from_str("18446744073709551616").unwrap();
    let directory = copy_fixture("v1-smoke-success");
    edit_stream(directory.path(), "results.jsonl", |rows| {
        rows[0]["duration_ns"] = overflow.clone()
    });
    assert_eq!(inspect_run(directory.path())["integrity"], "unsupported");
    let directory = copy_fixture("v1-smoke-success");
    edit_stream(directory.path(), "events.jsonl", |rows| {
        rows[1]["attributes"]["case_index"] = overflow
    });
    assert_eq!(inspect_run(directory.path())["integrity"], "unsupported");
}

#[test]
fn finished_cases_cannot_hide_contradictory_phases_in_a_running_manifest() {
    for omit in [false, true] {
        let directory = copy_fixture("v1-smoke-failed");
        edit_record(directory.path(), "manifest.json", |record| {
            record["status"] = json!("running");
            record["finished_at_utc"] = Value::Null;
        });
        edit_stream(directory.path(), "results.jsonl", |rows| {
            if omit {
                rows[0]["phases"] = json!([]);
            } else {
                rows[0]["phases"][0]["phase_id"] = json!("invented");
            }
        });
        let report = inspect_run(directory.path());
        assert_eq!(report["integrity"], "invalid", "{report}");
        assert!(has_code(&report, "phase_result"));
    }
}

#[test]
fn v1_summary_error_metadata_is_optional_even_for_failure() {
    for fixture in ["v1-smoke-failed", "v1-smoke-cancelled"] {
        let directory = copy_fixture(fixture);
        edit_record(directory.path(), "summary.json", |record| {
            record.as_object_mut().unwrap().remove("error");
        });
        assert_eq!(inspect_run(directory.path())["integrity"], "complete");
    }
}

#[test]
fn raw_value_marker_is_an_object_and_required_maps_are_enforced() {
    let marker = json!({"$serde_json::private::RawValue": "1"});
    let directory = copy_fixture("v1-smoke-success");
    edit_stream(directory.path(), "results.jsonl", |rows| {
        rows[0]["duration_ns"] = marker.clone();
    });
    assert_eq!(inspect_run(directory.path())["integrity"], "invalid");
    let directory = copy_fixture("v1-smoke-success");
    edit_stream(directory.path(), "results.jsonl", |rows| {
        rows[0]["outputs"]["opaque"] = marker;
    });
    assert_eq!(inspect_run(directory.path())["integrity"], "complete");
    for value in [Value::Null, json!([]), json!(1)] {
        for (file, field) in [("results.jsonl", "outputs"), ("events.jsonl", "attributes")] {
            let directory = copy_fixture("v1-smoke-success");
            edit_stream(directory.path(), file, |rows| {
                rows[0][field] = value.clone();
            });
            assert!(has_code(&inspect_run(directory.path()), "invalid_record"));
        }
    }
    let directory = copy_fixture("v1-smoke-success");
    edit_stream(directory.path(), "results.jsonl", |rows| {
        rows[0].as_object_mut().unwrap().remove("outputs");
    });
    assert!(has_code(&inspect_run(directory.path()), "invalid_record"));
    let directory = copy_fixture("v1-smoke-success");
    edit_stream(directory.path(), "events.jsonl", |rows| {
        let mut future = rows[2].clone();
        future["kind"] = json!("future.observation");
        future.as_object_mut().unwrap().remove("attributes");
        rows.insert(3, future);
        for (index, row) in rows.iter_mut().enumerate() {
            row["seq"] = json!(index);
        }
    });
    assert_eq!(inspect_run(directory.path())["integrity"], "complete");
}

#[test]
fn duration_sum_overflow_is_reported_without_wrapping_or_panicking() {
    let directory = copy_fixture("v1-smoke-success");
    edit_record(directory.path(), "manifest.json", |record| {
        record["status"] = json!("running");
        record["finished_at_utc"] = Value::Null;
    });
    edit_stream(directory.path(), "results.jsonl", |rows| {
        rows[0]["duration_ns"] = json!(u64::MAX);
        rows[0]["request_id"] = json!("req_0");
        let mut other = rows[0].clone();
        other["request_id"] = json!("req_1");
        other["case_index"] = json!(1);
        rows.push(other);
    });
    edit_stream(directory.path(), "events.jsonl", |rows| {
        let start = rows[1].clone();
        let finish = rows[2].clone();
        rows.truncate(1);
        for (template, offset) in [(start, 0), (finish, u64::MAX)] {
            for index in 0..2 {
                let mut event = template.clone();
                event["request_id"] = json!(format!("req_{index}"));
                event["attributes"]["case_index"] = json!(index);
                event["seq"] = json!(rows.len());
                event["offset_ns"] = json!(offset);
                rows.push(event);
            }
        }
    });
    let report = inspect_run(directory.path());
    assert_eq!(report["integrity"], "unsupported", "{report}");
    assert!(
        report["diagnostics"]
            .as_array()
            .unwrap()
            .iter()
            .any(|issue| {
                issue["code"] == "unsupported"
                    && issue["message"].as_str().unwrap().starts_with("Sum of")
            })
    );
}

#[test]
fn nested_schema_records_cannot_use_positional_arrays() {
    for (file, path, replacement) in [
        (
            "manifest.json",
            "/workload",
            json!(["fixture", "1", "harness_smoke"]),
        ),
        (
            "manifest.json",
            "/device",
            json!([
                "cpu",
                "cpu",
                "fixture",
                null,
                null,
                null,
                null,
                null,
                null,
                "host_perf_counter"
            ]),
        ),
        ("config.json", "/resolved/paths", json!(["runs"])),
        ("config.json", "/resolved/benchmark", json!([42, 1])),
        ("config.json", "/resolved/runtime", json!(["cpu"])),
        (
            "environment.json",
            "/python",
            json!(["3.12", "/fixture/python"]),
        ),
        (
            "environment.json",
            "/platform",
            json!(["fixture", null, "fixture", 1]),
        ),
        ("environment.json", "/git", json!([null, null, null])),
        ("summary.json", "/counts", json!([1, 1, 1, 0, 0])),
        (
            "summary.json",
            "/completed_case_timing",
            json!([1, 1, 1, 1, 1.0]),
        ),
        ("summary.json", "/error", json!(["ValueError", "error"])),
    ] {
        let directory = copy_fixture("v1-smoke-success");
        edit_record(directory.path(), file, |record| {
            *record.pointer_mut(path).unwrap() = replacement;
        });
        let report = inspect_run(directory.path());
        assert_eq!(report["integrity"], "invalid", "{file}{path}: {report}");
        assert!(has_code(&report, "invalid_record"));
    }
    let directory = copy_fixture("v1-smoke-failed");
    edit_stream(directory.path(), "results.jsonl", |rows| {
        let phase = &rows[0]["phases"][0];
        rows[0]["phases"][0] = json!([
            phase["phase_id"],
            phase["name"],
            phase["status"],
            phase["duration_ns"],
            phase["clock"]
        ]);
    });
    assert!(has_code(&inspect_run(directory.path()), "invalid_record"));
}

#[test]
fn unsupported_event_versions_precede_v1_attribute_validation() {
    let directory = copy_fixture("v1-smoke-success");
    edit_stream(directory.path(), "events.jsonl", |rows| {
        rows[0]["schema_version"] = json!(2);
        rows[0]["attributes"] = Value::Null;
    });
    assert_eq!(inspect_run(directory.path())["integrity"], "unsupported");
}

#[test]
fn status_and_device_fields_require_strings() {
    for (file, path, value) in [
        ("manifest.json", "/status", "succeeded"),
        ("summary.json", "/status", "succeeded"),
        ("manifest.json", "/device/requested", "cpu"),
        ("manifest.json", "/device/resolved", "cpu"),
        ("summary.json", "/device/requested", "cpu"),
        ("summary.json", "/device/resolved", "cpu"),
        ("config.json", "/resolved/runtime/device", "cpu"),
    ] {
        let directory = copy_fixture("v1-smoke-success");
        edit_record(directory.path(), file, |record| {
            *record.pointer_mut(path).unwrap() = json!({value: null});
        });
        let report = inspect_run(directory.path());
        assert_eq!(report["integrity"], "invalid", "{file}{path}: {report}");
        assert!(has_code(&report, "invalid_record"));
    }
    for path in ["/status", "/phases/0/status"] {
        let directory = copy_fixture("v1-smoke-failed");
        edit_stream(directory.path(), "results.jsonl", |rows| {
            *rows[0].pointer_mut(path).unwrap() = json!({"succeeded":null});
        });
        assert!(has_code(&inspect_run(directory.path()), "invalid_record"));
    }
}

#[test]
fn timestamp_output_matches_python_microsecond_precision() {
    for (input, expected) in [
        ("0001-01-01T00:00:00Z", "0001-01-01T00:00:00Z"),
        ("9999-12-31T23:59:59Z", "9999-12-31T23:59:59Z"),
        ("2026-10-04T00:00:00.123000Z", "2026-10-04T00:00:00.123000Z"),
        (
            "2026-10-04T00:00:00.123456789Z",
            "2026-10-04T00:00:00.123456Z",
        ),
        ("2026-10-04T00:00:00.000000Z", "2026-10-04T00:00:00Z"),
    ] {
        let directory = copy_fixture("v1-smoke-success");
        for file in ["manifest.json", "summary.json"] {
            edit_record(directory.path(), file, |record| {
                record["started_at_utc"] = json!(input);
                record["finished_at_utc"] = json!(input);
            });
        }
        let report = inspect_run(directory.path());
        assert_eq!(report["integrity"], "complete", "{report}");
        assert_eq!(report["summary"]["started_at_utc"], expected);
        assert_eq!(report["summary"]["finished_at_utc"], expected);
    }
    let directory = copy_fixture("v1-smoke-success");
    edit_stream(directory.path(), "events.jsonl", |rows| {
        rows[0]["timestamp_utc"] = json!("2016-12-31T23:59:60Z");
    });
    assert!(has_code(&inspect_run(directory.path()), "invalid_record"));
}

#[test]
fn oversized_files_and_unterminated_lines_stop_with_resource_diagnostics() {
    for file in ["manifest.json", "events.jsonl", "results.jsonl"] {
        let directory = copy_fixture("v1-smoke-success");
        // Sparse input is deliberately far larger than the permitted record.
        fs::File::create(directory.path().join(file))
            .unwrap()
            .set_len(64 * 1024 * 1024)
            .unwrap();
        let report = inspect_run(directory.path());
        assert_eq!(report["integrity"], "unsupported", "{file}: {report}");
        assert!(
            report["diagnostics"]
                .as_array()
                .unwrap()
                .iter()
                .any(|issue| issue["code"] == "resource_limit" && issue["file"] == file)
        );
    }
}

#[test]
fn diagnostic_flood_is_capped_and_cannot_look_complete_or_incomplete() {
    for running in [false, true] {
        let directory = copy_fixture("v1-smoke-success");
        if running {
            edit_record(directory.path(), "manifest.json", |record| {
                record["status"] = json!("running");
                record["finished_at_utc"] = Value::Null;
            });
        }
        fs::write(
            directory.path().join("events.jsonl"),
            "{bad}\n".repeat(10000),
        )
        .unwrap();
        let report = inspect_run(directory.path());
        assert_eq!(report["integrity"], "unsupported", "{report}");
        let diagnostics = report["diagnostics"].as_array().unwrap();
        assert_eq!(diagnostics.len(), 256);
        assert_eq!(diagnostics[255]["code"], "resource_limit");
        assert_eq!(diagnostics[255]["line"], 256);
    }
}

#[test]
fn warning_limit_and_unread_tail_cannot_hide_failures() {
    for warnings in [255, 256] {
        let directory = copy_fixture("v1-smoke-success");
        edit_stream(directory.path(), "events.jsonl", |rows| {
            let terminal = rows.pop().unwrap();
            let mut future = rows.last().unwrap().clone();
            future["kind"] = json!("future.observation");
            for _ in 0..warnings {
                rows.push(future.clone());
            }
            rows.push(terminal);
            for (index, row) in rows.iter_mut().enumerate() {
                row["seq"] = json!(index);
            }
        });
        let report = inspect_run(directory.path());
        assert_eq!(
            report["integrity"],
            if warnings == 255 {
                "complete"
            } else {
                "unsupported"
            }
        );
        let mut bytes = fs::read(directory.path().join("events.jsonl")).unwrap();
        bytes.extend_from_slice(b"{bad}\n");
        bytes.extend(std::iter::repeat_n(b' ', 1024 * 1024 + 1));
        fs::write(directory.path().join("events.jsonl"), bytes).unwrap();
        let report = inspect_run(directory.path());
        assert_eq!(report["integrity"], "unsupported");
        assert!(has_code(&report, "resource_limit"));
    }
    let directory = copy_fixture("v1-smoke-success");
    let mut bytes = fs::read(directory.path().join("events.jsonl")).unwrap();
    bytes.extend(std::iter::repeat_n(b' ', 1024 * 1024 + 1));
    fs::write(directory.path().join("events.jsonl"), bytes).unwrap();
    let output = Command::new(env!("CARGO_BIN_EXE_helix-inspect"))
        .arg(directory.path())
        .output()
        .unwrap();
    assert_eq!(output.status.code(), Some(1));
    let report: Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(report["integrity"], "unsupported");
    assert!(has_code(&report, "resource_limit"));
}
