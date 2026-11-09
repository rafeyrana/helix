import argparse
import json
import os
import sys
from pathlib import Path

from _checks import run_json


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", choices=("cpu", "cuda", "mps"), required=True)
    parser.add_argument("--runs-dir", type=Path, default=Path("runs"))
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    runs_dir = args.runs_dir.expanduser().resolve()
    env = os.environ | {"HELIX_RUNS_DIR": str(runs_dir)}

    def command(*arguments):
        return run_json([sys.executable, "-m", "helix", *arguments], cwd=root, env=env)

    diagnostic = command("doctor", "--device", args.device, "--json")
    run = command(
        "bench",
        "run",
        "tensor-smoke",
        "--device",
        args.device,
        "--runs-dir",
        str(runs_dir),
        "--json",
    )
    if run["device"]["resolved"] != args.device:
        print("Selected hardware differs from requested validation target", file=sys.stderr)
        raise SystemExit(1)
    inspection = command("bench", "inspect", run["path"], "--json")
    print(json.dumps({"doctor": diagnostic, "run": run, "inspection": inspection}, sort_keys=True))


if __name__ == "__main__":
    main()
