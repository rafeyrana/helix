import hashlib
import random
from collections.abc import Iterator

from helix.artifacts import json_bytes
from helix.bench.base import CaseContext, WorkloadCase
from helix.bench.decode import DecodeCheck
from helix.bench.model import ModelSmoke
from helix.config import BenchmarkConfig
from helix.devices import host_device, tensor_runtime
from helix.schemas import DeviceChoice, WorkloadInfo


class Smoke:
    info = WorkloadInfo(name="smoke", version="1", kind="harness_smoke")

    def __init__(self, device: DeviceChoice):
        self.device = host_device(device)

    def cases(self, config: BenchmarkConfig) -> Iterator[WorkloadCase]:
        rng = random.Random(config.seed)
        for index in range(config.cases):
            yield WorkloadCase(
                index,
                {"case_index": index, "values": [rng.randrange(0, 1_000_000) for _ in range(8)]},
            )

    def execute(self, case: WorkloadCase, context: CaseContext) -> dict:
        with context.phase("serialize"):
            payload = json_bytes(case.payload)
        with context.phase("hash"):
            digest = hashlib.sha256(payload).hexdigest()
        return {"payload_sha256": digest, "payload_bytes": len(payload)}


class TensorSmoke(Smoke):
    info = WorkloadInfo(name="tensor-smoke", version="1", kind="hardware_validation")

    def __init__(self, device: DeviceChoice):
        self.runtime = tensor_runtime(device)
        self.device = self.runtime.info
        torch = self.runtime.torch
        with torch.inference_mode():
            self.ones = torch.ones((64, 64), device=self.runtime.device, dtype=torch.float32)
            self.ones @ self.ones
            self.runtime.synchronize()

    def execute(self, case: WorkloadCase, context: CaseContext) -> dict:
        torch = self.runtime.torch
        scale = case.payload["values"][0] % 7 + 1
        with torch.inference_mode():
            with context.phase(
                "prepare", synchronize=self.runtime.synchronize, clock_kind=self.device.timing_mode
            ):
                matrix = self.ones * scale
            with context.phase(
                "matmul", synchronize=self.runtime.synchronize, clock_kind=self.device.timing_mode
            ):
                output = matrix @ matrix
            with context.phase("verify"):
                expected = 64 * scale * scale
                if output.device.type != self.device.resolved:
                    raise RuntimeError("Tensor output is on a different device than requested")
                valid = bool(torch.all(output == expected).item())
                if not valid:
                    raise RuntimeError("Tensor result failed its analytic correctness check")
                checksum = float(output.sum().item())
        return {
            "payload_sha256": hashlib.sha256(json_bytes(case.payload)).hexdigest(),
            "matrix_shape": [64, 64],
            "dtype": "float32",
            "scale": scale,
            "result_sum": checksum,
            "correct": valid,
            "warmup_steps": 1,
            "tensor_device": str(output.device),
        }


WORKLOADS = {
    "smoke": Smoke,
    "tensor-smoke": TensorSmoke,
    "model-smoke": ModelSmoke,
    "decode-check": DecodeCheck,
}
