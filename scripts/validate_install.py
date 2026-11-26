import argparse
import importlib.util
import json
import subprocess
import sys
import tempfile
from pathlib import Path

from _checks import run_json

import helix


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs-dir", type=Path, required=True)
    args = parser.parse_args()
    package = Path(helix.__file__).resolve()
    if not package.is_relative_to(Path(sys.prefix).resolve()):
        raise SystemExit("Package validation requires an installed wheel, not an editable checkout")
    if importlib.util.find_spec("torch") is not None:
        raise SystemExit("Package validation requires a clean environment without PyTorch")
    executable = str(Path(sys.executable).parent / "helix")
    with tempfile.TemporaryDirectory(prefix="helix-install-") as temporary:
        cwd = Path(temporary)
        available = subprocess.run(
            [executable, "bench", "list"], cwd=cwd, check=True, text=True, capture_output=True
        )
        if any(name not in available.stdout for name in ("model-smoke", "decode-check")):
            raise SystemExit("Installed CLI is missing the model workload registration")
        run = run_json(
            [
                executable,
                "bench",
                "run",
                "smoke",
                "--device",
                "cpu",
                "--runs-dir",
                str(args.runs_dir.resolve()),
                "--json",
            ],
            cwd=cwd,
        )
        inspection = run_json([executable, "bench", "inspect", run["path"], "--json"], cwd=cwd)
        probe = subprocess.run(
            [executable, "doctor", "--device", "cpu", "--json"],
            cwd=cwd,
            capture_output=True,
            text=True,
        )
        if probe.returncode != 1 or "PyTorch is missing" not in probe.stdout:
            print(probe.stdout, file=sys.stderr)
            print(probe.stderr, file=sys.stderr)
            raise SystemExit("Expected an actionable missing-PyTorch diagnostic")
    print(
        json.dumps(
            {
                "package": str(package),
                "run": run,
                "inspection": inspection,
                "optional_dependency_check": "passed",
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
