import os
import tomllib
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from helix.schemas import DeviceChoice, Record


class StrictConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")


class PathsConfig(StrictConfig):
    runs_dir: str = Field(default="runs", min_length=1)


class BenchmarkConfig(StrictConfig):
    seed: int = Field(default=42, ge=0, strict=True)
    cases: int = Field(default=3, ge=1, strict=True)


class RuntimeConfig(StrictConfig):
    device: DeviceChoice = "cpu"


class HelixConfig(StrictConfig):
    schema_version: Literal[1] = 1
    paths: PathsConfig = Field(default_factory=PathsConfig)
    benchmark: BenchmarkConfig = Field(default_factory=BenchmarkConfig)
    runtime: RuntimeConfig = Field(default_factory=RuntimeConfig)

    @field_validator("schema_version", mode="before")
    @classmethod
    def version_is_integer(cls, value):
        if type(value) is not int:
            raise ValueError("schema_version must be an integer")
        return value


class ConfigurationSnapshot(Record):
    resolved: HelixConfig
    origins: dict[str, str]


@dataclass(frozen=True)
class ResolvedConfig:
    settings: HelixConfig
    origins: dict[str, str]
    cwd: Path

    def snapshot(self) -> dict:
        return {"resolved": self.settings.model_dump(mode="json"), "origins": self.origins}


def resolve_config(
    config_path: Path | None = None,
    overrides: dict | None = None,
    *,
    cwd: Path | None = None,
    environ: Mapping[str, str] | None = None,
) -> ResolvedConfig:
    cwd = (cwd or Path.cwd()).resolve()
    environ = os.environ if environ is None else environ
    data = HelixConfig().model_dump()
    origins = {"schema_version": "default"}
    for group, fields in data.items():
        if isinstance(fields, dict):
            origins.update({f"{group}.{name}": "default" for name in fields})
    candidate = config_path.expanduser() if config_path else cwd / "helix.toml"
    if not candidate.is_absolute():
        candidate = cwd / candidate
    if config_path is not None or candidate.exists():
        with candidate.open("rb") as handle:
            partial = tomllib.load(handle)
        # Validate unknown tables/keys before merging known leaf defaults.
        HelixConfig.model_validate(partial)
        for group, value in partial.items():
            if isinstance(value, dict):
                data[group].update(value)
                origins.update({f"{group}.{name}": f"file:{candidate}" for name in value})
            else:
                data[group] = value
                origins[group] = f"file:{candidate}"
    for variable, group, field in (
        ("HELIX_SEED", "benchmark", "seed"),
        ("HELIX_RUNS_DIR", "paths", "runs_dir"),
        ("HELIX_DEVICE", "runtime", "device"),
    ):
        if variable in environ:
            value = environ[variable]
            if field == "seed":
                try:
                    value = int(value)
                except ValueError as error:
                    raise ValueError(f"{variable} must be an integer") from error
            data[group][field] = value
            origins[f"{group}.{field}"] = f"environment:{variable}"
    for key, value in (overrides or {}).items():
        if value is not None:
            group, field = key.split(".")
            data[group][field] = str(value) if isinstance(value, Path) else value
            origins[key] = "cli"
    settings = HelixConfig.model_validate(data)
    if not settings.paths.runs_dir.strip():
        raise ValueError("paths.runs_dir must not be blank")
    root = Path(settings.paths.runs_dir).expanduser()
    base = candidate.parent if origins["paths.runs_dir"].startswith("file:") else cwd
    settings.paths.runs_dir = str((base / root).resolve())
    return ResolvedConfig(settings=settings, origins=origins, cwd=cwd)
