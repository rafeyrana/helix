import hashlib
import os
from importlib.resources import files
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class ModelFile(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)
    name: str = Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    size_bytes: int = Field(gt=0)


class ModelProfile(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)
    schema_version: Literal[1]
    name: str
    repository: str = Field(pattern=r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$")
    revision: str = Field(pattern=r"^[0-9a-f]{40}$")
    license: str
    context_limit: int = Field(ge=1, le=2048)
    files: tuple[ModelFile, ...]

    @field_validator("schema_version", mode="before")
    @classmethod
    def integer_version(cls, value):
        if type(value) is not int:
            raise ValueError("schema_version must be an integer")
        return value

    @model_validator(mode="after")
    def required_files(self):
        names = [file.name for file in self.files]
        required = {"config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json"}
        if len(names) != len(set(names)) or not required.issubset(names):
            raise ValueError(
                "Model profile requires unique config, tokenizer and safetensors files"
            )
        return self


def reference_profile() -> ModelProfile:
    resource = files("helix").joinpath("model_profiles/smollm2-135m.json")
    return ModelProfile.model_validate_json(resource.read_bytes())


def model_cache() -> Path:
    path = Path(os.environ.get("HELIX_MODEL_CACHE", str(Path.home() / ".cache/helix/models")))
    path = path.expanduser()
    if not path.is_absolute():
        raise ValueError("HELIX_MODEL_CACHE must be an absolute path outside iCloud")
    path = path.resolve()
    if "com~apple~CloudDocs" in path.parts:
        raise ValueError("Model weights must be cached outside iCloud")
    # Hub/native-transfer settings are read at import. Configure their default
    # before importing model dependencies, so auxiliary caches stay here too.
    os.environ.setdefault("HF_HOME", str(path / "hub-runtime"))
    os.environ.setdefault("HF_XET_CACHE", str(path / "xet"))
    return path


def download_snapshot(profile: ModelProfile, cache: Path, *, offline: bool) -> Path:
    try:
        from huggingface_hub import snapshot_download
    except ImportError as error:
        raise RuntimeError(
            "Model dependencies are missing; run setup_environment.sh cpu --models"
        ) from error
    return Path(
        snapshot_download(
            repo_id=profile.repository,
            revision=profile.revision,
            cache_dir=cache,
            allow_patterns=[file.name for file in profile.files],
            local_files_only=offline,
            token=False,
            max_workers=2,
        )
    )


def verify_snapshot(profile: ModelProfile, directory: Path) -> None:
    expected_names = {file.name for file in profile.files}
    if {path.name for path in directory.iterdir()} != expected_names:
        raise ValueError("Snapshot contains missing or unlisted model files")
    for expected in profile.files:
        path = directory / expected.name
        digest = hashlib.sha256()
        size = 0
        with path.open("rb") as handle:
            while chunk := handle.read(1024 * 1024):
                size += len(chunk)
                if size > expected.size_bytes:
                    raise ValueError(f"Model file size differs from manifest: {expected.name}")
                digest.update(chunk)
        if size != expected.size_bytes or digest.hexdigest() != expected.sha256:
            raise ValueError(f"Model file differs from manifest: {expected.name}")
