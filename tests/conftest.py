import os
from pathlib import Path

import pytest

from helix.config import resolve_config
from helix.models import download_snapshot, reference_profile, verify_snapshot


@pytest.fixture
def config(tmp_path):
    return resolve_config(cwd=tmp_path, environ={})


@pytest.fixture
def model_snapshot(monkeypatch):
    cache = os.environ.get("HELIX_TEST_MODEL_CACHE")
    if cache is None:
        pytest.skip("Set HELIX_TEST_MODEL_CACHE to a prepared pinned checkpoint cache")
    # An explicitly requested integration run must fail on missing dependencies/weights.
    monkeypatch.setenv("HELIX_MODEL_CACHE", cache)
    monkeypatch.setenv("HELIX_MODEL_OFFLINE", "1")
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("TRANSFORMERS_OFFLINE", "1")
    profile = reference_profile()
    snapshot = download_snapshot(profile, Path(cache), offline=True)
    verify_snapshot(profile, snapshot)
    return snapshot
