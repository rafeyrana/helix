# Helix

Reproducible experiments for inference engineering.

## Functionality

- Typed configuration and environment/device diagnostics.
- Seeded workloads, named timings, runtime provenance, and versioned JSON/JSONL records.
- CPU/CUDA/MPS tensor validation and read-only run inspection.

Model generation, KV-cache experiments, and request serving are not implemented yet.

## Run

Requires Python 3.12 and uv. Setup keeps the environment outside the source tree:

```bash
bash scripts/setup_environment.sh cpu
```

Activate the environment path printed by setup, then:

```bash
helix bench list
helix bench run smoke --json
python scripts/validate_hardware.py --device cpu
pytest -q
```

On macOS the CPU install also supports MPS; select `--device mps`.
For NVIDIA hosts, install with `cuda` and validate with `--device cuda`.

## Checks

[CI](.github/workflows/ci.yml) tests Linux/macOS with real CPU tensors,
checks a clean wheel installation without Torch, and saves test results and
the verified wheel as build artifacts. The `CI` check succeeds only when all
jobs pass. GPU cases require available hardware; explicit hardware validation
fails if the selected device is unavailable. There is no automated deployment.
