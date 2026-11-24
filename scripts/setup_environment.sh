#!/usr/bin/env bash
set -euo pipefail

if [[ $# -gt 2 ]] || [[ $# -eq 2 && "$2" != --models ]]; then
    printf 'Usage: bash scripts/setup_environment.sh [cpu|cuda] [--models]\n' >&2
    exit 2
fi
mode="${1:-cpu}"
case "$mode" in
    cpu|cuda) ;;
    -h|--help)
        printf 'Usage: bash scripts/setup_environment.sh [cpu|cuda] [--models]\n'
        printf 'HELIX_RUNTIME_DIR can select an absolute external runtime directory.\n'
        exit 0
        ;;
    *) printf 'Unsupported environment: %s\n' "$mode" >&2; exit 2 ;;
esac

repo="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
uv="${UV_BIN:-uv}"
if ! command -v "$uv" >/dev/null 2>&1; then
    printf 'uv is required and must be on PATH (or set UV_BIN).\n' >&2
    exit 1
fi
if [[ "$mode" == cuda ]] && [[ "$(uname -s)" != Linux || "$(uname -m)" != x86_64 ]]; then
    printf 'The CUDA environment requires Linux x86_64 and an NVIDIA GPU.\n' >&2
    exit 2
fi

# Give each checkout its own editable install outside the source tree.
identity="$(printf '%s' "$repo" | cksum)"
identity="${identity%% *}"
runtime="${HELIX_RUNTIME_DIR:-${XDG_DATA_HOME:-$HOME/.local/share}/helix/$identity}"
case "$runtime" in
    /*) ;;
    *) printf 'HELIX_RUNTIME_DIR must be absolute.\n' >&2; exit 2 ;;
esac
mkdir -p "$runtime"
runtime="$(cd -- "$runtime" && pwd -P)"
case "$runtime/" in
    "$repo/"*) printf 'The runtime must be outside the source checkout.\n' >&2; exit 2 ;;
esac

export UV_PROJECT_ENVIRONMENT="$runtime/venv"
export UV_PYTHON_INSTALL_DIR="$runtime/python"
export UV_CACHE_DIR="$runtime/cache"
python_version="$(tr -d '\r\n' < "$repo/.python-version")"

"$uv" python install "$python_version"
extras=(--extra "$mode")
if [[ "${2:-}" == --models ]]; then
    extras+=(--extra models)
fi
"$uv" sync --project "$repo" --locked "${extras[@]}" --python "$python_version"

printf '\nEnvironment ready. Activate it with:\n'
printf 'source "%s/bin/activate"\n' "$UV_PROJECT_ENVIRONMENT"
printf 'Use the activated helix/python commands, or set UV_PROJECT_ENVIRONMENT for uv.\n'
