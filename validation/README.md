# `gem-val` — GEM / GEM-MACH Formalization & Regression Validation Harness

A standalone, zero-dependency (NumPy + pytest) validation harness packaged with **Pixi** for Linux HPC (PBS Pro) and local development. It provides quantitative, colleague-ready proof that rewritten Mojo/MAX components introduce **zero regressions** against Fortran GEM 5.2 and analytical invariants.

## Quickstart (Pixi on Linux HPC / WSL / Windows)

```bash
cd validation

# 1. Run all unit & invariant regression tests
pixi run test

# 2. Run standalone math-spec & column-bus self-tests and generate scorecards
pixi run self-test

# 3. Generate sample PASS & FAIL HTML/Markdown scorecards to share with colleagues
pixi run scorecard-demo
```

## Comparing a Mojo Candidate Against a Fortran GEM Golden Dump

1. Export a golden stage dump from Fortran GEM on HPC using [fortran_hooks/gem_val_dump.F90](fortran_hooks/gem_val_dump.F90) (see [fortran_hooks/README.md](fortran_hooks/README.md)).
2. Run the strict regression gate (exits `0` only if SHA256 integrity, all tolerance gates, and conservation invariants pass):

```bash
pixi run gem-val verify \
  --golden /path/to/golden_rhs \
  --candidate /path/to/mojo_rhs \
  --out reports/rhs_parity
```

## Submitting on PBS Pro Compute Nodes

```bash
cd validation
qsub hpc/run_validation.pbs

# Or with golden vs. candidate parity verification:
qsub -v GOLDEN_DIR=/path/to/golden_rhs,CANDIDATE_DIR=/path/to/mojo_rhs hpc/run_validation.pbs
```

## Future `boreal-io` & `genphysx` Integration

When `boreal-io` and `genphysx` are published, add them to `pixi.toml` and wire `BorealIOAdapter` in [gem_val/schema.py](gem_val/schema.py) — all metrics, tolerance gates, column-bus audits, and HTML/Markdown scorecards work unchanged.
