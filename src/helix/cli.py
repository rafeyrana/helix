import json
from enum import StrEnum
from pathlib import Path
from typing import Annotated

import typer

from helix import __version__
from helix.bench.inspect import inspect_run
from helix.bench.runner import run_benchmark
from helix.bench.workloads import WORKLOADS
from helix.config import resolve_config
from helix.diagnostics import doctor as check_environment

app = typer.Typer(no_args_is_help=True)
bench = typer.Typer(no_args_is_help=True)
config_app = typer.Typer(no_args_is_help=True)
app.add_typer(bench, name="bench")
app.add_typer(config_app, name="config")


class Device(StrEnum):
    cpu = "cpu"
    cuda = "cuda"
    mps = "mps"
    auto = "auto"


def version_callback(value: bool):
    if value:
        typer.echo(__version__)
        raise typer.Exit()


@app.callback()
def main(
    ctx: typer.Context,
    config: Annotated[Path | None, typer.Option(help="TOML configuration file")] = None,
    version: Annotated[
        bool, typer.Option("--version", callback=version_callback, is_eager=True)
    ] = False,
):
    ctx.ensure_object(dict)
    ctx.obj["config_path"] = config


def settings(ctx: typer.Context, **overrides):
    try:
        return resolve_config(ctx.obj["config_path"], overrides)
    except (OSError, ValueError) as error:
        typer.echo(f"Invalid configuration: {error}", err=True)
        raise typer.Exit(2) from error


def emit(data: dict, machine: bool = True):
    if machine:
        typer.echo(json.dumps(data, allow_nan=False, sort_keys=True))
    else:
        for name, value in data.items():
            typer.echo(f"{name}: {json.dumps(value, allow_nan=False)}")


@config_app.command("show")
def config_show(ctx: typer.Context):
    emit(settings(ctx).snapshot())


@app.command()
def doctor(
    ctx: typer.Context,
    json_output: Annotated[bool, typer.Option("--json")] = False,
    probe: Annotated[bool, typer.Option(help="Execute a tensor on the requested device")] = False,
    device: Annotated[Device | None, typer.Option()] = None,
):
    result = check_environment(
        settings(ctx, **{"runtime.device": device}), probe or device is not None
    )
    emit(result, json_output)
    if not result["ok"]:
        raise typer.Exit(1)


@bench.command("list")
def list_workloads():
    for name, factory in WORKLOADS.items():
        typer.echo(f"{name}\t{factory.info.kind}\tversion={factory.info.version}")


@bench.command("run")
def run(
    ctx: typer.Context,
    workload: str,
    seed: Annotated[int | None, typer.Option(min=0)] = None,
    cases: Annotated[int | None, typer.Option(min=1)] = None,
    runs_dir: Annotated[Path | None, typer.Option()] = None,
    device: Annotated[Device | None, typer.Option()] = None,
    json_output: Annotated[bool, typer.Option("--json")] = False,
):
    if workload not in WORKLOADS:
        typer.echo(f"Unknown workload: {workload}", err=True)
        raise typer.Exit(2)
    config = settings(
        ctx,
        **{
            "benchmark.seed": seed,
            "benchmark.cases": cases,
            "paths.runs_dir": runs_dir,
            "runtime.device": device,
        },
    )
    try:
        instance = WORKLOADS[workload](config.settings.runtime.device)
        directory, summary = run_benchmark(config, instance)
    except ValueError as error:
        typer.echo(str(error), err=True)
        raise typer.Exit(2) from error
    except KeyboardInterrupt as error:
        raise typer.Exit(130) from error
    except (OSError, RuntimeError) as error:
        typer.echo(f"Execution failed: {error}", err=True)
        raise typer.Exit(1) from error
    emit(
        {
            "run_id": summary.run_id,
            "status": summary.status,
            "path": str(directory),
            "counts": summary.counts.model_dump(),
            "device": summary.device.model_dump(),
        },
        json_output,
    )
    if summary.status != "succeeded":
        raise typer.Exit(130 if summary.status == "cancelled" else 1)


@bench.command("inspect")
def inspect(
    run_dir: Path,
    json_output: Annotated[bool, typer.Option("--json")] = False,
):
    report = inspect_run(run_dir)
    emit(report, json_output)
    if report["integrity"] != "complete" or report["recorded_status"] != "succeeded":
        raise typer.Exit(1)
