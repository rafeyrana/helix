import json
import shlex
import subprocess
import sys
from pathlib import Path


def run_json(arguments: list[str], *, cwd: Path, env: dict[str, str] | None = None) -> dict:
    try:
        result = subprocess.run(
            arguments, cwd=cwd, env=env, check=True, text=True, capture_output=True
        )
    except subprocess.CalledProcessError as error:
        status = (
            f"signal {-error.returncode}" if error.returncode < 0 else f"exit {error.returncode}"
        )
        print(f"Command failed ({status}): {shlex.join(arguments)}", file=sys.stderr)
        for output in (error.stdout, error.stderr):
            if output:
                print(output.rstrip(), file=sys.stderr)
        code = 128 - error.returncode if error.returncode < 0 else error.returncode
        raise SystemExit(code) from None
    try:
        value = json.loads(result.stdout)
    except json.JSONDecodeError as error:
        print(f"Invalid JSON from {shlex.join(arguments)}: {error}", file=sys.stderr)
        raise SystemExit(1) from None
    if not isinstance(value, dict):
        print(f"Expected a JSON object from {shlex.join(arguments)}", file=sys.stderr)
        raise SystemExit(1)
    return value
