import hashlib
import importlib.util
import json

import pytest
from pydantic import ValidationError

from helix.artifacts import read_jsonl
from helix.bench.inspect import inspect_run
from helix.bench.model import ModelSmoke
from helix.bench.runner import run_benchmark
from helix.models import ModelProfile, model_cache, reference_profile, verify_snapshot


def test_packaged_profile_requires_immutable_identity():
    profile = reference_profile()
    assert profile.repository == "HuggingFaceTB/SmolLM2-135M-Instruct"
    assert len(profile.files) == 9
    for field, invalid in [("revision", "main"), ("schema_version", True), ("schema_version", 1.0)]:
        value = profile.model_dump(mode="json")
        value[field] = invalid
        with pytest.raises(ValidationError):
            ModelProfile.model_validate_json(json.dumps(value))
    value = profile.model_dump(mode="json")
    value["files"][0]["name"] = "../config.json"
    with pytest.raises(ValidationError):
        ModelProfile.model_validate_json(json.dumps(value))
    value = profile.model_dump(mode="json")
    value["files"].append(value["files"][0])
    with pytest.raises(ValidationError):
        ModelProfile.model_validate_json(json.dumps(value))


@pytest.fixture
def integrity_snapshot(tmp_path):
    # Small bytes exercise file integrity only, never model execution.
    data = reference_profile().model_dump(mode="json")
    for file in data["files"]:
        payload = file["name"].encode()
        (tmp_path / file["name"]).write_bytes(payload)
        file["size_bytes"] = len(payload)
        file["sha256"] = hashlib.sha256(payload).hexdigest()
    return ModelProfile.model_validate_json(json.dumps(data)), tmp_path


@pytest.mark.parametrize("damage", ["changed", "truncated", "oversized", "missing", "unlisted"])
def test_snapshot_integrity_rejects_corruption_and_unlisted_files(integrity_snapshot, damage):
    profile, directory = integrity_snapshot
    verify_snapshot(profile, directory)
    path = directory / "model.safetensors"
    original = path.read_bytes()
    if damage == "changed":
        path.write_bytes(b"X" + original[1:])
    elif damage == "truncated":
        path.write_bytes(original[:-1])
    elif damage == "oversized":
        path.write_bytes(original + b"X")
    elif damage == "missing":
        path.unlink()
    else:
        (directory / "chat_template.jinja").write_text("unverified template")
    with pytest.raises(ValueError):
        verify_snapshot(profile, directory)


@pytest.mark.parametrize("path", ["relative", "/tmp/com~apple~CloudDocs/models"])
def test_model_cache_rejects_relative_and_icloud_locations(monkeypatch, path):
    monkeypatch.setenv("HELIX_MODEL_CACHE", path)
    with pytest.raises(ValueError):
        model_cache()


@pytest.mark.tensor
def test_missing_models_extra_records_actionable_failure_without_download(
    config, tmp_path, monkeypatch
):
    pytest.importorskip("torch")
    if importlib.util.find_spec("transformers") is not None:
        pytest.skip("Requires the CPU-only environment without model dependencies")
    cache = tmp_path / "absent-model-cache"
    monkeypatch.setenv("HELIX_MODEL_CACHE", str(cache))
    directory, summary = run_benchmark(config, ModelSmoke("cpu"))
    assert summary.status == "failed"
    assert "--models" in summary.error.message
    assert not cache.exists()
    row = read_jsonl(directory / "results.jsonl")[0][0]
    assert row["outputs"]["model"]["revision"] == reference_profile().revision
    assert row["phases"][0]["name"] == "dependencies"
    assert row["phases"][0]["status"] == "failed"
    assert inspect_run(directory)["integrity"] == "complete"


@pytest.mark.parametrize("value", [None, "0", "1", "2", "true", ""])
def test_strict_mps_fallback_policy(monkeypatch, tmp_path, value):
    from types import SimpleNamespace

    # A policy-only probe, not evidence of an available or executing MPS device.
    monkeypatch.setattr(
        "helix.bench.model.tensor_runtime",
        lambda _: SimpleNamespace(info=SimpleNamespace(resolved="mps")),
    )
    monkeypatch.setenv("HELIX_MODEL_CACHE", str(tmp_path / "cache"))
    if value is None:
        monkeypatch.delenv("PYTORCH_ENABLE_MPS_FALLBACK", raising=False)
    else:
        monkeypatch.setenv("PYTORCH_ENABLE_MPS_FALLBACK", value)
    if value in (None, "0"):
        ModelSmoke("mps")
    else:
        with pytest.raises(ValueError, match="FALLBACK=0"):
            ModelSmoke("mps")
