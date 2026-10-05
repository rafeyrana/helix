import importlib
import platform
import subprocess
from dataclasses import dataclass
from typing import Any

from helix.schemas import DeviceChoice, DeviceInfo


class DeviceError(RuntimeError):
    pass


@dataclass
class TensorRuntime:
    torch: Any
    device: Any
    info: DeviceInfo

    def synchronize(self) -> None:
        if self.info.resolved == "cuda":
            self.torch.cuda.synchronize(self.device)
        elif self.info.resolved == "mps":
            self.torch.mps.synchronize()


def host_device(requested: DeviceChoice = "cpu") -> DeviceInfo:
    if requested not in ("cpu", "auto"):
        raise ValueError("smoke is a host workload; use tensor-smoke for accelerator validation")
    return DeviceInfo(requested=requested, resolved="cpu", name=platform.machine())


def tensor_runtime(requested: DeviceChoice) -> TensorRuntime:
    try:
        torch = importlib.import_module("torch")
    except ImportError as error:
        raise DeviceError(
            "PyTorch is missing; install with uv sync --extra cpu or --extra cuda"
        ) from error
    selected = requested
    if selected == "auto":
        selected = (
            "cuda"
            if torch.cuda.is_available()
            else ("mps" if torch.backends.mps.is_available() else "cpu")
        )
    if selected == "cuda" and not torch.cuda.is_available():
        raise DeviceError("CUDA was requested but PyTorch cannot access an NVIDIA GPU")
    if selected == "cuda" and torch.version.hip is not None:
        raise DeviceError("The cuda mode requires an NVIDIA CUDA build, not a ROCm build")
    if selected == "mps" and not torch.backends.mps.is_available():
        raise DeviceError("MPS was requested but the Metal backend is unavailable")
    device = torch.device("cuda:0" if selected == "cuda" else selected)
    info = DeviceInfo(
        requested=requested,
        resolved=selected,
        name=platform.machine() if selected == "cpu" else "Apple Metal",
        torch_version=str(torch.__version__),
        cuda_runtime=torch.version.cuda,
        torch_num_threads=torch.get_num_threads(),
        timing_mode="host_perf_counter" if selected == "cpu" else f"host_synchronized_{selected}",
    )
    if selected == "cuda":
        properties = torch.cuda.get_device_properties(device)
        info.name = properties.name
        info.total_memory_bytes = properties.total_memory
        info.compute_capability = f"{properties.major}.{properties.minor}"
        try:
            info.driver_version = (
                subprocess.check_output(
                    ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
                    text=True,
                    stderr=subprocess.DEVNULL,
                    timeout=3,
                )
                .splitlines()[0]
                .strip()
            )
        except (OSError, subprocess.SubprocessError, IndexError):
            pass
    return TensorRuntime(torch=torch, device=device, info=info)
