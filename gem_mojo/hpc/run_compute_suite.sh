#!/usr/bin/env bash
# Scheduler-agnostic, sterile compute-node runner for GEM-Mojo validation & benchmarks.
#
# Optional environment overrides:
#   ENV_SETUP_CMD   Optional shell snippet to load pixi/toolchain in the caller's environment
#                   (never hardcode site paths in this script).
#   GRID            small|medium|gdps (default: medium)
#   ITERS           benchmark iterations per kernel (default: 5)
#   THREADS         comma-separated OMP_NUM_THREADS sweep (default: 1,4,8,16,32)
#   NCPUS           default worker count (default: 32)
#   OUT_DIR         output directory for benchmark reports (default: gem_mojo/reports/hpc_<stamp>)
#   STERILE         1 (default) omits hostnames, absolute paths, usernames, and job IDs from logs

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
GEM_MOJO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
REPO_ROOT="$(cd "${GEM_MOJO_ROOT}/.." && pwd)"

if [[ ! -d "${REPO_ROOT}/validation" || ! -d "${GEM_MOJO_ROOT}/src" ]]; then
    echo "ERROR: expected repository layout (validation/ and gem_mojo/src/)" >&2
    exit 1
fi
cd "${REPO_ROOT}"

STERILE="${STERILE:-1}"

if [[ -n "${ENV_SETUP_CMD:-}" ]]; then
    # Caller-supplied runtime environment hook (keeps committed script sterile).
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

NCPUS="${NCPUS:-${PBS_NCPUS:-${SLURM_CPUS_PER_TASK:-32}}}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-${NCPUS}}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-${OMP_NUM_THREADS}}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-${OMP_NUM_THREADS}}"
export NUMEXPR_NUM_THREADS="${NUMEXPR_NUM_THREADS:-${OMP_NUM_THREADS}}"
export PYTHONUNBUFFERED=1

GRID="${GRID:-medium}"
ITERS="${ITERS:-5}"
THREADS="${THREADS:-1,4,8,16,32}"
STAMP="$(date -u +%Y%m%dT%H%M%SZ)"
OUT_DIR="${OUT_DIR:-${GEM_MOJO_ROOT}/reports/hpc_${STAMP}}"
mkdir -p "${OUT_DIR}"

echo "=== GEM-Mojo Compute Suite ==="
echo "Date (UTC): $(date -u +%Y-%m-%dT%H:%M:%SZ)"
echo "Arch: $(uname -s | tr '[:upper:]' '[:lower:]')-$(uname -m)"
echo "NCPUS=${NCPUS} OMP_NUM_THREADS=${OMP_NUM_THREADS}"
echo "GRID=${GRID} ITERS=${ITERS} THREADS=${THREADS} STERILE=${STERILE}"
if [[ "${STERILE}" == "0" ]]; then
    echo "Host: $(hostname)"
    echo "Repo: ${REPO_ROOT}"
    echo "OUT_DIR=${OUT_DIR}"
fi

echo "=== 1/5 validation harness (pixi run validate) ==="
(
    cd "${REPO_ROOT}/validation"
    pixi run validate
)

echo "=== 2/5 build Mojo extensions ==="
(
    cd "${GEM_MOJO_ROOT}"
    pixi run build-mojo-ext
)

echo "=== 3/5 gem_mojo Phase 1-7 pytest suite ==="
(
    cd "${GEM_MOJO_ROOT}"
    pixi run test
)

echo "=== 4/5 thread-scaling benchmark ==="
BENCH_FLAGS=(--grid "${GRID}" --threads "${THREADS}" --iters "${ITERS}" --out "${OUT_DIR}")
if [[ "${STERILE}" == "1" ]]; then
    BENCH_FLAGS+=(--sterile)
else
    BENCH_FLAGS+=(--no-sterile)
fi
(
    cd "${GEM_MOJO_ROOT}"
    pixi run python scripts/bench_full_suite.py "${BENCH_FLAGS[@]}"
)

if [[ ! -f "${OUT_DIR}/bench_report.md" || ! -f "${OUT_DIR}/bench_results.json" ]]; then
    echo "ERROR: benchmark scoreboard missing" >&2
    exit 1
fi

echo "=== 5/5 sterility check on generated outputs ==="
python3 "${GEM_MOJO_ROOT}/scripts/check_sterile.py" --paths "${OUT_DIR}"

echo "=== COMPUTE SUITE PASSED ==="
