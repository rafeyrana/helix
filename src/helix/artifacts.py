import json
import math
import os
import tempfile
from pathlib import Path

from pydantic import BaseModel


class ArtifactError(OSError):
    pass


def json_bytes(value: dict | BaseModel) -> bytes:
    data = value.model_dump(mode="json") if isinstance(value, BaseModel) else value
    return json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


def atomic_json(path: Path, value: dict | BaseModel) -> None:
    payload = json_bytes(value) + b"\n"
    try:
        descriptor, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    except OSError as error:
        raise ArtifactError(f"{path}: {error}") from error
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(payload)
        os.replace(temporary, path)
    except OSError as error:
        raise ArtifactError(f"{path}: {error}") from error
    finally:
        Path(temporary).unlink(missing_ok=True)


class JsonlWriter:
    def __init__(self, path: Path):
        self.path = path
        self.handle = path.open("xb")

    def write(self, value: dict | BaseModel) -> None:
        try:
            self.handle.write(json_bytes(value) + b"\n")
        except OSError as error:
            raise ArtifactError(f"{self.path}: {error}") from error

    def flush(self) -> None:
        try:
            self.handle.flush()
        except OSError as error:
            raise ArtifactError(f"{self.path}: {error}") from error

    def close(self) -> None:
        try:
            self.handle.close()
        except OSError as error:
            raise ArtifactError(f"{self.path}: {error}") from error


def read_jsonl(path: Path) -> tuple[list[dict], list[dict]]:
    raw = path.read_bytes()
    lines = raw.splitlines(keepends=True)
    rows, diagnostics = [], []
    for number, line in enumerate(lines, 1):
        try:
            row = json.loads(line, parse_constant=_invalid_constant, parse_float=_finite_float)
            if not isinstance(row, dict):
                raise ValueError("Record must be a JSON object")
            rows.append(row)
            if not line.endswith(b"\n"):
                diagnostics.append(
                    {
                        "file": path.name,
                        "line": number,
                        "code": "unterminated_line",
                        "message": "Missing final newline",
                    }
                )
        except (ValueError, UnicodeDecodeError) as error:
            code = (
                "truncated_tail"
                if number == len(lines) and not raw.endswith(b"\n")
                else "corrupt_line"
            )
            diagnostics.append(
                {"file": path.name, "line": number, "code": code, "message": str(error)}
            )
    return rows, diagnostics


def _invalid_constant(value):
    raise ValueError(f"Invalid JSON numeric constant: {value}")


def _finite_float(value):
    parsed = float(value)
    if not math.isfinite(parsed):
        raise ValueError(f"Non-finite JSON number: {value}")
    return parsed


def read_json(path: Path) -> dict:
    data = json.loads(
        path.read_bytes(), parse_constant=_invalid_constant, parse_float=_finite_float
    )
    if not isinstance(data, dict):
        raise ValueError(f"{path.name} must contain a JSON object")
    return data
