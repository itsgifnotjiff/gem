# 12 — External / Non-HPC Contributor Guide

This guide enables contributors working on **Windows, macOS, or Linux laptops**—with **no HPC access, no Fortran GEM 5.2 build, no GPU, and no `external/` sibling repositories**—to develop, test, validate, and open clean PRs on `gem_mojo` and `validation/`.

---

## 1. 5-Minute Laptop Setup (Zero HPC / Zero MAX Required)

Every `gem_mojo` Python module ships a full `float64` NumPy reference path alongside the compiled Mojo 1.2 kernels, and `yinyang.py` / `physics_bus.py` include standalone analytical fallbacks when `aether` / `boreal-solar` are not installed.

### Option A — Cross-Platform Pixi (`win-64`, `osx-arm64`, `linux-64`)

```bash
# 1. Run the standalone validation harness
cd validation
pixi run validate

# 2. Run the full gem_mojo test suite using the pure-Python `pydev` environment
cd ../gem_mojo
pixi run -e pydev test
```

### Option B — Standard `pip` / `venv` (No Pixi Required)

```bash
python -m venv .venv
# Activate .venv, then:
pip install -e validation -e "gem_mojo[dev]"
pytest validation/tests gem_mojo/tests -v
```

*(Note: `gem_mojo/scripts/hatch_mojo_hook.py` automatically skips Mojo compilation on editable installs, and GPU parity tests in `test_phase8_gpu_parity.py` automatically skip when no compatible GPU is present.)*

---

## 2. Offline Validation with Committed Canonical Fixtures

You do **not** need Fortran GEM 5.2 or operational FST files to run `gem-val verify` locally. Compact, deterministic, sterile reference fixtures live under `validation/fixtures/canonical/`:

- `synthetic_initial_state/` — 12×6×8 warm-bubble initial state + surface orography (`hyb, u, v, w, t, zd, s, sl, q, fis0`)
- `fislp_bubble_rhs/` — reference `RHS` stage tensors (`ru, rv, rc, rt, rw, rf`)
- `fislp_bubble_bac/` — reference 1-step `BAC` stage tensors (`u, v, w, t, zd, s, q`)

Run the offline fixture regression test or CLI verifier:

```bash
cd validation
pixi run pytest tests/test_canonical_fixtures.py -v
pixi run gem-val verify --golden fixtures/canonical/fislp_bubble_rhs --candidate <your_candidate_dir> --out reports/local_check
```

---

## 3. High-Impact Workstreams Requiring Zero HPC Access

| Workstream | Files / Entry Points | Local Verification |
| :--- | :--- | :--- |
| **Phase 5.3 — Global Canonical Benchmarks** (Williamson Cases 1, 2, 5, 6 & DCMIP 3-1/4-1 on Yin-Yang) | `gem_mojo/src/gem_mojo/driver.py`, `yinyang.py`, `validation/gem_val/canonical/benchmarks.py` | `pytest gem_mojo/tests/test_phase5_driver.py test_phase5_yinyang.py` |
| **Phase 7.2–7.3 — Column Physics (`rpnphy`) & GEM-MACH 3.2 Chemistry** (pure `(nk, ncol)` column-bus operators) | `gem_mojo/src/gem_mojo/physics_bus.py`, `mach_column.py`, `validation/gem_val/column_bus.py` | `pytest gem_mojo/tests/test_phase7_coupling.py test_phase7_mach.py` + `audit_column_operator()` |
| **Phase 3 / 4 / 6 — Solver, FISL-P, FISL-H, Diffusion & Profiling** | `gem_mojo/src/gem_mojo/{solver,fislp,fislh,diffusion,profiling}.py` | `pixi run -e pydev test` + offline canonical fixtures |
| **Mojo 1.2 Kernel Authoring** (following [mojo12_preflight_audit.md](mojo12_preflight_audit.md) idioms) | `gem_mojo/src/gem_mojo_kernels/*.mojo` | Author against Python reference locally; HPC maintainer runs `pixi run build-mojo-ext && pixi run test` |

### What Stays on HPC Nodes
- Live Fortran GEM 5.2 `maingemdm` golden dumps (`gem_mojo/hpc/run_fortran_golden.sh` on RHEL 9 CPU nodes).
- Multi-core CPU thread-scaling benchmarks (`gem_mojo/hpc/run_compute_suite.sh`).
- MAX 26.7 GPU parity & scaling runs (`gem_mojo/hpc/run_gpu_suite.sh` on GPU compute nodes).

---

## 4. Pre-Push Sterility Gate (Required for All PRs)

Before committing or pushing, run the zero-dependency sterility scanner to verify no local paths, usernames, hostnames, or IP addresses enter the repository:

```bash
python3 gem_mojo/scripts/check_sterile.py --git-diff --paths gem_mojo/reports/published validation/fixtures
```
