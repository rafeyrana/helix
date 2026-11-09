import sys
from types import SimpleNamespace

import pytest

from helix.bench.inspect import inspect_run
from helix.bench.runner import run_benchmark
from helix.bench.workloads import Smoke, TensorSmoke
from helix.config import resolve_config
from helix.devices import DeviceError, tensor_runtime


def fake_torch(cuda=False, mps=False):
    return SimpleNamespace(
        __version__="test",
        version=SimpleNamespace(cuda="12.8", hip=None),
        device=lambda name: name,
        get_num_threads=lambda: 1,
        cuda=SimpleNamespace(
            is_available=lambda: cuda,
            get_device_properties=lambda _: SimpleNamespace(
                name="Test GPU", total_memory=1024, major=8, minor=9
            ),
        ),
        backends=SimpleNamespace(mps=SimpleNamespace(is_available=lambda: mps)),
    )


@pytest.mark.parametrize("device", ["cuda", "mps"])
def test_explicit_unavailable_gpu_never_falls_back(monkeypatch, device):
    monkeypatch.setattr("helix.devices.importlib.import_module", lambda _: fake_torch())
    with pytest.raises(DeviceError, match="requested"):
        tensor_runtime(device)


@pytest.mark.parametrize(
    "cuda,mps,expected", [(True, True, "cuda"), (False, True, "mps"), (False, False, "cpu")]
)
def test_auto_resolution_records_actual_device(monkeypatch, cuda, mps, expected):
    monkeypatch.setattr("helix.devices.importlib.import_module", lambda _: fake_torch(cuda, mps))
    runtime = tensor_runtime("auto")
    assert runtime.info.requested == "auto"
    assert runtime.info.resolved == expected
    if expected == "cuda":
        assert runtime.info.compute_capability == "8.9"


def test_missing_torch(monkeypatch):
    def missing(_):
        raise ImportError("not installed")

    monkeypatch.setattr("helix.devices.importlib.import_module", missing)
    with pytest.raises(DeviceError, match="PyTorch is missing"):
        tensor_runtime("cpu")


def test_host_smoke_cannot_claim_gpu():
    with pytest.raises(ValueError, match="tensor-smoke"):
        Smoke("cuda")


@pytest.mark.tensor
@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param("cuda", marks=pytest.mark.gpu),
        pytest.param("mps", marks=pytest.mark.gpu),
    ],
)
def test_real_tensor_workload(tmp_path, device):
    torch = pytest.importorskip("torch")
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA hardware unavailable")
    if device == "mps" and not torch.backends.mps.is_available():
        pytest.skip("MPS hardware unavailable")
    config = resolve_config(overrides={"runtime.device": device}, cwd=tmp_path, environ={})
    path, summary = run_benchmark(config, TensorSmoke(device))
    assert summary.status == "succeeded"
    assert summary.device.requested == device
    assert summary.device.resolved == device
    expected_clock = "host_perf_counter" if device == "cpu" else f"host_synchronized_{device}"
    assert summary.device.timing_mode == expected_clock
    assert inspect_run(path)["integrity"] == "complete"


def test_cli_import_does_not_load_torch():
    import subprocess

    subprocess.run(
        [sys.executable, "-c", "import sys; import helix.cli; assert 'torch' not in sys.modules"],
        check=True,
        capture_output=True,
    )
