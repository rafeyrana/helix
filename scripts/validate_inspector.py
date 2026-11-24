import argparse
import json
import subprocess
import tempfile
from pathlib import Path

from helix.bench.inspect import inspect_run
from helix.bench.runner import run_benchmark
from helix.bench.workloads import Smoke
from helix.config import resolve_config


class InterruptedSmoke(Smoke):
    def __init__(self, error):
        super().__init__("cpu")
        self.error = error

    def execute(self, case, context):
        if case.index == 1:
            with context.phase("interrupted"):
                raise self.error("validation interruption")
        return super().execute(case, context)


class NestedSmoke(Smoke):
    def execute(self, case, context):
        with context.phase("outer"):
            return super().execute(case, context)


class EmptySmoke(Smoke):
    def cases(self, config):
        return iter(())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--inspector", type=Path, required=True)
    parser.add_argument("--runs-dir", type=Path, required=True)
    parser.add_argument("--existing-run", type=Path, action="append", default=[])
    args = parser.parse_args()
    inspector = args.inspector.expanduser().resolve(strict=True)
    runs_dir = args.runs_dir.expanduser().resolve()
    reports = []
    with tempfile.TemporaryDirectory(prefix="helix-conformance-") as temporary:
        cwd = Path(temporary)
        config = resolve_config(overrides={"paths.runs_dir": str(runs_dir)}, cwd=cwd, environ={})
        directories = list(args.existing_run)
        for workload, status in [
            (Smoke("cpu"), "succeeded"),
            (InterruptedSmoke(ValueError), "failed"),
            (InterruptedSmoke(KeyboardInterrupt), "cancelled"),
            (NestedSmoke("cpu"), "succeeded"),
            (EmptySmoke("cpu"), "failed"),
        ]:
            directory, summary = run_benchmark(config, workload)
            if summary.status != status:
                raise SystemExit(f"Expected {status}, got {summary.status}: {directory}")
            directories.append(directory)
        for directory in directories:
            directory = directory.expanduser().resolve(strict=True)
            python_report = inspect_run(directory)
            if python_report["integrity"] != "complete":
                raise SystemExit(f"Python rejected run: {python_report}")
            process = subprocess.run(
                [str(inspector), str(directory)], cwd=cwd, capture_output=True, text=True
            )
            expected_exit = 0 if python_report["recorded_status"] == "succeeded" else 1
            if process.returncode != expected_exit:
                raise SystemExit(f"Inspector exit {process.returncode}: {process.stderr}")
            rust_report = json.loads(process.stdout)
            if rust_report != python_report:
                raise SystemExit(
                    f"Inspector mismatch for {directory}:\n"
                    f"Python: {python_report}\nRust: {rust_report}"
                )
            reports.append({"path": str(directory), "status": python_report["recorded_status"]})
    print(json.dumps({"conformance": "passed", "runs": reports}, sort_keys=True))


if __name__ == "__main__":
    main()
