# Helix

Reproducible experiments for inference engineering.

## Functionality

- Typed configuration and environment/device diagnostics.
- Seeded workloads, named timings, runtime provenance, and versioned JSON/JSONL records.
- CPU/CUDA/MPS tensor validation and read-only run inspection.
- A standalone Rust inspector for existing v1 run artifacts.
- Pinned SmolLM2-135M-Instruct generation with verified files, bounded greedy
  output, and separate download/load/warmup/generation records.

Manual decoding, KV-cache experiments, and request serving are not implemented yet.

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

For real model validation (about 270 MB of weights):

```bash
bash scripts/setup_environment.sh cpu --models
# Activate the environment printed by setup.
helix bench run model-smoke --cases 1 --device cpu --json
```

Weights default to `~/.cache/helix/models`; `HELIX_MODEL_CACHE` selects an absolute
directory outside iCloud. Once downloaded, set `HELIX_MODEL_OFFLINE=1` to require
cached files. Each case loads a fresh float32 model with eager attention, checks
the first generated token against a direct forward pass, and generates at most
16 tokens. Timings include validation overhead; they are not serving benchmarks.
CPU and native MPS have been exercised locally. For MPS, start a fresh process
with `PYTORCH_ENABLE_MPS_FALLBACK=0` and select `--device mps`. CUDA model execution
is unqualified until tested on an NVIDIA host.

## Rust inspector

With rustup installed, the repository selects its pinned Rust toolchain:

```bash
export CARGO_TARGET_DIR="${XDG_DATA_HOME:-$HOME/.local/share}/helix/cargo-target"
cargo build --release --locked --bin helix-inspect
"$CARGO_TARGET_DIR/release/helix-inspect" /absolute/path/to/run
```

The inspector checks record schemas, identities, lifecycle events, phase timings,
and summary consistency. It prints JSON and exits 0 only for a complete successful
run. It does not execute models or verify opaque workload outputs. JSONL is read
line by line. Input is limited to 64 MiB cumulatively and 1 MiB per JSON file
or physical JSONL line (including newline). Exceeding either limit or reaching
256 diagnostics stops inspection with `unsupported` and a `resource_limit` diagnostic.
These cap input and retained evidence; they are not a 64 MiB process-memory guarantee.
Counters and duration sums above `u64::MAX` are reported as unsupported; JSON
nesting is limited to 128 levels. The Python CLI remains available.
Rust enforces numeric types, nonnegative counters/device integers, and UTC
RFC3339 timestamp strings; legacy Python coercions are not supported.

## Checks

[CI](.github/workflows/ci.yml) tests Linux/macOS with real CPU tensors,
checks Rust formatting/lints/tests, and compares both inspectors on real runs from
a clean Python wheel installation without Torch. A separate installed-wheel CPU
check downloads the pinned model, then exercises offline generation, output/context
limits, and injected failure/cancellation cleanup. It saves model evidence, test results, the wheel,
and executable-preserving Rust archives. The `CI` check succeeds only when all
jobs pass. GPU cases require available hardware; explicit hardware validation
fails if the selected device is unavailable. There is no automated deployment.
