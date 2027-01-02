# `gem_mojo` — Mojo/MAX Dynamical Core for GEM (Phase 0.1 + Phase 1)

Standalone Mojo 1.2 / MAX 26.7 implementation of the GEM 5.2 dynamical core, packaged using the exact ECCC-MSC Pixi + `hatch_mojo_hook.py` architecture established in `aether`, `boreal-io`, and `genphysx`.

## Quickstart (Linux HPC via Pixi)

```bash
cd gem_mojo
pixi install
pixi run build-mojo-ext   # Builds src/gem_mojo_kernels.so (x86-64-v3 AVX2)
pixi run test             # Validates Mojo kernels against validation/gem_val (< 1e-13 L2)
```

## Implemented Scope (Phase 0.1 + Phase 1)
- **Chunk 0.1:** Zero-singleton `DynState` / `Workspace` / `GridConfig` containers, Pixi + Hatch Mojo build hook, `mojo.importer` fallback loader.
- **Chunk 1.1:** Mojo `build_horizontal_metrics` (Arakawa C-grid FD metrics + Coriolis, plus `from_aether_grid` bridge).
- **Chunk 1.2:** Mojo `build_vertical_grid_fislp` (Charney-Phillips $\zeta = \ln \pi^*$ levels & weights).
- **Chunk 1.3:** `build_vertical_operators_fislp` (exact `set_dync` + `set_oprz` tridiagonal operators + eigenmodes).
- **Chunk 4.1 (early):** Parallel + SIMD Mojo `diag_fip_fislp` (upward register-resident recurrence) & `diag_mu_fislp`.

## Sterile Compute-Node Runs & Published Reports

- **Portable compute runner:** `gem_mojo/hpc/run_compute_suite.sh` (scheduler-agnostic, sterile by default; accepts optional runtime `ENV_SETUP_CMD` for site toolchains without hardcoding internal paths).
- **Published sterile results:** [reports/published/README.md](reports/published/README.md) (CPU thread-scaling benchmarks, validation self-tests, and Fortran GEM 5.2 parity scorecards).
- **Pre-push sterility gate:** `pixi run check-sterile` (or `python3 scripts/check_sterile.py --git-diff --paths reports/published hpc scripts ../validation/hpc`).
- **Non-HPC / Laptop contributors (Windows, macOS, Linux):** Run `pixi run -e pydev test` (no MAX/Mojo or HPC required) and see [doc/mojo_dycore/12_external_contributor_guide.md](../doc/mojo_dycore/12_external_contributor_guide.md).
