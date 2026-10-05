import pytest

from helix.artifacts import ArtifactError, JsonlWriter, atomic_json, read_json, read_jsonl


def test_atomic_publication_preserves_previous_on_failure(tmp_path, monkeypatch):
    path = tmp_path / "state.json"
    atomic_json(path, {"status": "running"})

    def fail(*args):
        raise OSError("replace failed")

    monkeypatch.setattr("helix.artifacts.os.replace", fail)
    with pytest.raises(ArtifactError):
        atomic_json(path, {"status": "succeeded"})
    assert read_json(path) == {"status": "running"}
    assert sorted(p.name for p in tmp_path.iterdir()) == ["state.json"]


def test_jsonl_exclusive_and_readable(tmp_path):
    path = tmp_path / "events.jsonl"
    writer = JsonlWriter(path)
    writer.write({"value": 1})
    writer.write({"value": 2})
    writer.flush()
    writer.close()
    assert read_jsonl(path) == ([{"value": 1}, {"value": 2}], [])
    with pytest.raises(FileExistsError):
        JsonlWriter(path)


def test_truncated_tail_and_middle_corruption(tmp_path):
    path = tmp_path / "events.jsonl"
    path.write_bytes(b'{"ok":1}\n{"incomplete":')
    rows, issues = read_jsonl(path)
    assert rows == [{"ok": 1}]
    assert issues[0]["code"] == "truncated_tail"
    path.write_bytes(b'{"ok":1}\n{bad}\n{"ok":2}\n')
    assert read_jsonl(path)[1][0]["code"] == "corrupt_line"


def test_invalid_json_numbers(tmp_path):
    path = tmp_path / "bad.json"
    path.write_text('{"value":NaN}')
    with pytest.raises(ValueError):
        read_json(path)
    path.write_text('{"value":1e9999}')
    with pytest.raises(ValueError):
        read_json(path)
