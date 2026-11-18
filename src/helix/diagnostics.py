import importlib.metadata
import os
import platform
import subprocess
import sys
import tempfile
from pathlib import Path

from helix import __version__
from helix.config import ResolvedConfig
from helix.devices import tensor_runtime


def environment(cwd: Path) -> dict:
    dependencies = {}
    for name in (
        "pydantic",
        "typer",
        "torch",
        "numpy",
        "transformers",
        "huggingface-hub",
        "safetensors",
        "vllm",
        "sglang",
    ):
        try:
            dependencies[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            dependencies[name] = None
    git = {"sha": None, "dirty": None, "root": None}
    diagnostics = []
    try:

        def query(*args):
            return subprocess.check_output(
                ["git", "-C", str(cwd), *args], stderr=subprocess.DEVNULL, text=True, timeout=3
            ).strip()

        git = {
            "sha": query("rev-parse", "HEAD"),
            "dirty": bool(query("status", "--porcelain")),
            "root": query("rev-parse", "--show-toplevel"),
        }
    except (OSError, subprocess.SubprocessError):
        diagnostics.append("Git provenance unavailable")
    return {
        "python": {"version": platform.python_version(), "executable": sys.executable},
        "helix_version": __version__,
        "platform": {
            "os": platform.system(),
            "release": platform.release(),
            "machine": platform.machine(),
            "cpu_count": os.cpu_count(),
        },
        "dependencies": dependencies,
        "invocation_cwd": str(cwd),
        "git": git,
        "diagnostics": diagnostics,
    }


def doctor(config: ResolvedConfig, probe: bool = False) -> dict:
    root = Path(config.settings.paths.runs_dir)
    result = {
        "environment": environment(config.cwd),
        "runs_dir": str(root),
        "requested_device": config.settings.runtime.device,
        "hardware": "not_probed",
        "ok": True,
        "diagnostics": [],
    }
    try:
        root.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryFile(dir=root) as handle:
            handle.write(b"helix write probe")
            handle.flush()
    except OSError as error:
        result["ok"] = False
        result["diagnostics"].append(f"Output write probe failed: {error}")
    if probe:
        try:
            runtime = tensor_runtime(config.settings.runtime.device)
            runtime.torch.ones(1, device=runtime.device)
            runtime.synchronize()
            result["hardware"] = runtime.info.model_dump(mode="json")
        except (RuntimeError, OSError) as error:
            result["ok"] = False
            result["diagnostics"].append(str(error))
    return result
