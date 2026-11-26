# Helix

Experiments for LLM inference engineering: pinned model execution, manual decoding,
KV-cache inspection and reproducible run evidence. Serving is not implemented yet.

## Run

Requires Python 3.12 and uv. Setup keeps dependencies outside the checkout:

```bash
bash scripts/setup_environment.sh cpu --models
# Activate the environment printed by setup.
helix bench list
helix bench run model-smoke --cases 1 --device cpu --json
helix bench run decode-check --cases 1 --device cpu --json
```

Omit `--models` for host/tensor workloads. The macOS CPU environment also supports
MPS: start a fresh process with `PYTORCH_ENABLE_MPS_FALLBACK=0` and select
`--device mps`. Linux NVIDIA hosts use the `cuda` setup option; CUDA model execution
has not been qualified. CPU and native MPS model runs have been tested.

`model-smoke` verifies pinned SmolLM2-135M-Instruct files, loads float32/eager
attention, and generates at most 16 greedy tokens. It checks the first token
against a direct forward pass and every generation step for finite logits.
Each case loads a fresh model; filesystem caches remain warm. Download, load,
warmup and generation are recorded separately. Timings include validation overhead.

`decode-check` compares library generation with manual cached and uncached decoding.
It checks token equality and per-step logits, and records actual KV layer shapes,
dtype, device and logical bytes. The reference loop supports one request with
contiguous left padding; right padding is rejected. Prefill and decode forwards
have separate synchronized spans. Logical KV bytes do not measure allocator usage
or physical residency; these validation runs are not serving throughput benchmarks.

Weights (~270 MB) default to `~/.cache/helix/models`. Set `HELIX_MODEL_CACHE` to an
absolute directory outside iCloud; after download, `HELIX_MODEL_OFFLINE=1` requires
cached files. Run outputs contain model identity, token IDs, text and failure evidence.

## Inspect

```bash
helix bench inspect /absolute/path/to/run --json
export CARGO_TARGET_DIR="${XDG_DATA_HOME:-$HOME/.local/share}/helix/cargo-target"
cargo build --release --locked --bin helix-inspect
"$CARGO_TARGET_DIR/release/helix-inspect" /absolute/path/to/run
```

The repository pins Rust through rustup. Both inspectors check v1 artifact
consistency; they do not execute models or verify opaque outputs. Exit 0 means
complete and successful. Complete failed/cancelled runs exit 1.

Rust limits input to 64 MiB total, 1 MiB per JSON document/physical JSONL line
(including newline), 256 diagnostics and u64 counters/duration sums. Reaching
256 diagnostics or exceeding the byte/u64 limits reports `unsupported`;
JSON nesting beyond depth 128 is a parse
error. These limits do not bound process RSS or I/O time.
Rust requires strict numeric types and UTC RFC3339 timestamps; Python's legacy
coercions are not supported.

## Check

```bash
pytest -q
python scripts/validate_hardware.py --device cpu
```

[CI](.github/workflows/ci.yml) runs Linux/macOS CPU and Rust checks, bare-wheel
installation, inspector parity, and installed-wheel real-model tests for generation,
cached/uncached decoding, limits and failure/cancellation cleanup. Tests requiring an explicitly
prepared checkpoint use `HELIX_TEST_MODEL_CACHE`. Skipped hardware tests are not
hardware qualification. All jobs must pass; there is no automated deployment.
