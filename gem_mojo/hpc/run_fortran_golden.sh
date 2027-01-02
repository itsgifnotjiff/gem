#!/usr/bin/env bash
# Sterile Stage 2 runner: build Fortran GEM 5.2 with -DGEM_VAL_DUMP=ON, run a
# self-contained theoretical case (no external database required), and generate
# a sterile parity scorecard with compare_fortran_golden.py.
#
# Optional environment overrides:
#   COMPILER_SETUP_CMD  Optional shell command to load Fortran/MPI/RPN toolchain
#   ENV_SETUP_CMD       Optional shell command to load pixi
#   THEO_CFG            Theoretical config name (default: THEO_cfgs_bubbleG)
#   BUILD_DIR           CMake build dir (default: build_val_dump)
#   DUMP_DIR            Scratch dir for Fortran golden dumps (default: golden_theo)
#   CANDIDATE_DIR       Optional gem_mojo candidate dump dir to compare immediately
#   OUT_DIR             Output dir for parity report (default: gem_mojo/reports/published/fortran_parity)

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
GEM_MOJO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
REPO_ROOT="$(cd "${GEM_MOJO_ROOT}/.." && pwd)"
cd "${REPO_ROOT}"

if [[ -n "${COMPILER_SETUP_CMD:-}" ]]; then
    set +u
    eval "${COMPILER_SETUP_CMD}"
    set -u
fi
if [[ -n "${ENV_SETUP_CMD:-}" ]]; then
    set +u
    eval "${ENV_SETUP_CMD}"
    set -u
fi

THEO_CFG="${THEO_CFG:-THEO_cfgs_bubbleG}"
BUILD_DIR="${BUILD_DIR:-build_val_dump}"
DUMP_DIR="${DUMP_DIR:-golden_theo}"
OUT_DIR="${OUT_DIR:-${GEM_MOJO_ROOT}/reports/published/fortran_parity}"

echo "=== Stage 2: Fortran GEM 5.2 Golden Dump Build ==="
echo "Config: ${THEO_CFG}"
echo "Arch: $(uname -s | tr '[:upper:]' '[:lower:]')-$(uname -m)"

cmake -S "${REPO_ROOT}" -B "${BUILD_DIR}" -DGEM_VAL_DUMP=ON
cmake --build "${BUILD_DIR}" --target work -- -j "${NCPUS:-16}"

WORK_DIR=""
if [[ -n "${GEM_WORK:-}" && -x "${GEM_WORK}/bin/maingemdm" ]]; then
    WORK_DIR="${GEM_WORK}"
else
    for cand in $(ls -dt "${REPO_ROOT}"/work-* 2>/dev/null || true); do
        if [[ -x "${cand}/bin/maingemdm" ]]; then
            WORK_DIR="${cand}"
            break
        fi
    done
fi
if [[ -z "${WORK_DIR}" || ! -x "${WORK_DIR}/bin/maingemdm" ]]; then
    echo "ERROR: maingemdm binary not found under work-*/bin after build" >&2
    exit 1
fi
WORK_DIR="$(cd "${WORK_DIR}" && pwd)"

mkdir -p "${DUMP_DIR}"
export GEM_VAL_DUMP_DIR="${REPO_ROOT}/${DUMP_DIR}"
export GEM_WORK="${WORK_DIR}"
export GEM_ovbin="${WORK_DIR}/bin"
export PATH="${WORK_DIR}/bin:${REPO_ROOT}/scripts:${PATH}"
if [[ -d "${GEM_MOJO_ROOT}/.pixi/envs/default" && -z "${PIXI_OFFLINE:-}" ]]; then
    export PIXI_OFFLINE=true
    export PIXI_FROZEN=true
    export PIXI_NO_INSTALL=true
fi

echo "=== Running theoretical case (${THEO_CFG}) with GEM_VAL_DUMP_DIR ==="
(
    cd "${WORK_DIR}"
    runmod.sh -dircfg "configurations/${THEO_CFG}" -ptopo 1x1x1
)

if [[ -n "${CANDIDATE_DIR:-}" && -d "${CANDIDATE_DIR}" ]]; then
    echo "=== Comparing Fortran golden vs gem_mojo candidate ==="
    (
        cd "${GEM_MOJO_ROOT}"
        pixi run python scripts/compare_fortran_golden.py \
            --golden "${GEM_VAL_DUMP_DIR}" \
            --candidate "${CANDIDATE_DIR}" \
            --out "${OUT_DIR}"
    )
else
    echo "=== Running gem_mojo on Fortran golden inputs and comparing ==="
    (
        cd "${GEM_MOJO_ROOT}"
        pixi run python scripts/run_mojo_from_golden.py \
            --golden "${GEM_VAL_DUMP_DIR}" \
            --candidate-out "${GEM_VAL_DUMP_DIR}_mojo_cand" \
            --report-out "${OUT_DIR}"
    )
fi
python3 "${GEM_MOJO_ROOT}/scripts/check_sterile.py" --paths "${OUT_DIR}"

echo "=== STAGE 2 COMPLETE ==="
