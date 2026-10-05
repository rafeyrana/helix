import pytest

from helix.config import resolve_config


@pytest.fixture
def config(tmp_path):
    return resolve_config(cwd=tmp_path, environ={})
