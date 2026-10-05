import argparse
import json
import subprocess
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", choices=("cpu", "cuda", "mps"), required=True)
    parser.add_argument("--runs-dir", type=Path, default=Path("runs"))
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]

    def command(*arguments):
        result = subprocess.run(
            [sys.executable, "-m", "helix", *arguments],
            cwd=root,
            check=True,
            text=True,
            capture_output=True,
        )
        return json.loads(result.stdout)

    diagnostic = command("doctor", "--device", args.device, "--json")
    run = command(
        "bench",
        "run",
        "tensor-smoke",
        "--device",
        args.device,
        "--runs-dir",
        str(args.runs_dir),
        "--json",
    )
    inspection = command("bench", "inspect", run["path"], "--json")
    if run["device"]["resolved"] != args.device:
        raise RuntimeError("Selected hardware differs from requested validation target")
    print(json.dumps({"doctor": diagnostic, "run": run, "inspection": inspection}, sort_keys=True))


if __name__ == "__main__":
    main()
