#!/usr/bin/env bash
# Scheduler-agnostic, sterile Stage 3 GPU compute-node runner for GEM-Mojo.
#
# Optional environment overrides:
#   ENV_SETUP_CMD               Optional shell snippet to load pixi / CUDA modules
#   MODULAR_NVPTX_COMPILER_PATH Optional path to system CUDA ptxas on driver < 580
#   GRIDS                       Comma-separated presets (default: medium,gdps)
#   ITERS                       Benchmark iterations (default: 5)
#   OUT_DIR                     Output directory (default: gem_mojo/reports/published/gpu_bench)

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
GEM_MOJO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
REPO_ROOT="$(cd "${GEM_MOJO_ROOT}/.." && pwd)"
cd "${REPO_ROOT}"

if [[ -n "${ENV_SETUP_CMD:-}" ]]; then
    set +u
    eval "${ENV_SETUP_CMD}"
    set -u
fi

export PATH="${HOME}/.pixi/bin:${PATH}"
command -v pixi >/dev/null 2>&1 || {
    echo "ERROR: pixi not found on PATH (load pixi in caller environment or set ENV_SETUP_CMD)" >&2
    exit 1
}
if [[ -d "${GEM_MOJO_ROOT}/.pixi/envs/default" && -z "${PIXI_OFFLINE:-}" ]]; then
    export PIXI_OFFLINE=true
    export PIXI_FROZEN=true
    export PIXI_NO_INSTALL=true
fi

GRIDS="${GRIDS:-medium,gdps}"
ITERS="${ITERS:-5}"
OUT_DIR="${OUT_DIR:-${GEM_MOJO_ROOT}/reports/published/gpu_bench}"
export PYTHONUNBUFFERED=1

echo "=== GEM-Mojo Stage 3 GPU Parity & Benchmark Suite ==="
echo "Date (UTC): $(date -u +%Y-%m-%dT%H:%M:%SZ)"
echo "Arch: $(uname -s | tr '[:upper:]' '[:lower:]')-$(uname -m)"
echo "GRIDS=${GRIDS} ITERS=${ITERS}"

echo "=== 1/4 build Mojo extensions (CPU + GPU) ==="
(
    cd "${GEM_MOJO_ROOT}"
    pixi run build-mojo-ext
)

echo "=== 2/4 GPU vs. CPU Mojo parity tests ==="
(
    cd "${GEM_MOJO_ROOT}"
    pixi run pytest tests/test_phase8_gpu_parity.py -v
)

echo "=== 3/4 sterile GPU vs. CPU benchmark ==="
(
    cd "${GEM_MOJO_ROOT}"
    pixi run python scripts/bench_gpu_suite.py \
        --grids "${GRIDS}" \
        --iters "${ITERS}" \
        --out "${OUT_DIR}"
)

echo "=== 4/4 sterility check on generated outputs ==="
python3 "${GEM_MOJO_ROOT}/scripts/check_sterile.py" --paths "${OUT_DIR}"

echo "=== STAGE 3 GPU SUITE PASSED ==="
