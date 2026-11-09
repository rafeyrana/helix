import argparse
import json
import shlex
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
        try:
            result = subprocess.run(
                [sys.executable, "-m", "helix", *arguments],
                cwd=root,
                check=True,
                text=True,
                capture_output=True,
            )
        except subprocess.CalledProcessError as error:
            status = (
                f"signal {-error.returncode}"
                if error.returncode < 0
                else f"exit {error.returncode}"
            )
            print(
                f"Helix command failed ({status}): {shlex.join(error.cmd)}",
                file=sys.stderr,
            )
            for output in (error.stdout, error.stderr):
                if output:
                    print(output.rstrip(), file=sys.stderr)
            exit_code = 128 - error.returncode if error.returncode < 0 else error.returncode
            raise SystemExit(exit_code) from None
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
    if run["device"]["resolved"] != args.device:
        print("Selected hardware differs from requested validation target", file=sys.stderr)
        raise SystemExit(1)
    inspection = command("bench", "inspect", run["path"], "--json")
    print(json.dumps({"doctor": diagnostic, "run": run, "inspection": inspection}, sort_keys=True))


if __name__ == "__main__":
    main()
