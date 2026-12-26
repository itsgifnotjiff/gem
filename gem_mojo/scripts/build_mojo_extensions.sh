#!/usr/bin/env bash
# Build Python-loadable Mojo extension (gem_mojo_kernels.so).
# Targets x86-64-v3 (AVX2) by default for portable ECCC HPC compute nodes.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SRC="${ROOT}/src"
MOJO_TARGET_CPU="${MOJO_TARGET_CPU:-x86-64-v3}"

if [[ -z "${CONDA_PREFIX:-}" && -d "${ROOT}/.pixi/envs/default" ]]; then
  export CONDA_PREFIX="${ROOT}/.pixi/envs/default"
fi
if [[ -f "${CONDA_PREFIX:-}/etc/conda/activate.d/10-activate-max.sh" ]]; then
  source "${CONDA_PREFIX}/etc/conda/activate.d/10-activate-max.sh"
fi

MOJO_BIN="${MOJO_BIN:-}"
if [[ -z "${MOJO_BIN}" ]]; then
  if command -v mojo >/dev/null 2>&1; then
    MOJO_BIN="$(command -v mojo)"
  elif [[ -x "${ROOT}/.pixi/envs/default/bin/mojo" ]]; then
    MOJO_BIN="${ROOT}/.pixi/envs/default/bin/mojo"
  fi
fi

if [[ -z "${MOJO_BIN}" || ! -x "${MOJO_BIN}" ]]; then
  echo "build_mojo_extensions: mojo not found (set MOJO_BIN or run pixi install)" >&2
  exit 1
fi

echo "Building Mojo shared lib -> ${SRC}/gem_mojo_kernels.so"
echo "  mojo: $("${MOJO_BIN}" --version 2>/dev/null | head -1 || true)"
echo "  target-cpu: ${MOJO_TARGET_CPU}"

"${MOJO_BIN}" build \
  --target-cpu "${MOJO_TARGET_CPU}" \
  "${SRC}/gem_mojo_kernels/__init__.mojo" \
  --emit shared-lib \
  -o "${SRC}/gem_mojo_kernels.so" \
  -I "${SRC}"

ls -la "${SRC}/gem_mojo_kernels.so"
echo "OK: gem_mojo_kernels.so built (${MOJO_TARGET_CPU})"
