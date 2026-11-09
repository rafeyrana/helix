import sys

import pytest

from helix.bench.inspect import inspect_run
from helix.bench.runner import run_benchmark
from helix.bench.workloads import Smoke, TensorSmoke
from helix.config import resolve_config
from helix.devices import DeviceError, tensor_runtime


@pytest.mark.tensor
@pytest.mark.parametrize("device", ["cpu", "auto", "cuda", "mps"])
def test_device_selection_matches_host(device):
    torch = pytest.importorskip("torch")
    cuda = torch.cuda.is_available() and torch.version.hip is None
    mps = torch.backends.mps.is_available()
    if (device == "cuda" and not cuda) or (device == "mps" and not mps):
        with pytest.raises(DeviceError, match="requested|NVIDIA"):
            tensor_runtime(device)
        return
    expected = ("cuda" if cuda else "mps" if mps else "cpu") if device == "auto" else device
    runtime = tensor_runtime(device)
    assert runtime.info.requested == device
    assert runtime.info.resolved == expected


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
