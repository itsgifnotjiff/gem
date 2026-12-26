# 08 — Parallel Cursor Agent Playbook: Batch 2 (Zero-Conflict Workstreams)

Batch 1 (Phases 3–5: `solver`, `fislp`, `diffusion`, `yinyang`) is integrated and committed at `1b7cb481` on branch `mojo-formalization-validation`.

Batch 2 defines **4 more strictly disjoint parallel Cursor agents (Agents E, F, G, H)** that can all run simultaneously in Cursor Multitask / Worktrees with **zero file overlap**, followed by a 1-minute **Step 2 Post-Merge Integration** prompt.

---

## Batch 2 Parallel Ownership Matrix

| Agent | Workstream | Exclusive Files Owned | Shared Files Touched? |
| :--- | :--- | :--- | :--- |
| **Agent E** | **Mojo 1.2 / MAX 26.7 Pre-Flight Audit & Fixes** | Existing `gem_mojo/src/gem_mojo_kernels/{common,grid_metrics,diagnostics,advection,solver,fislp,diffusion,yinyang}.mojo` + `doc/mojo_dycore/mojo12_preflight_audit.md` | **No** (do NOT touch `__init__.mojo`, `fislh.mojo`, or `*.py`) |
| **Agent F** | **Phase 4.5 / 5.2: End-to-End `dynstep()` + `psadj` Mass Fixer + Canonical Runner** | `gem_mojo/src/gem_mojo/psadj.py`, `gem_mojo/src/gem_mojo/driver.py`, `gem_mojo/tests/test_phase5_driver.py` | **No** (do NOT touch `__init__.py`) |
| **Agent G** | **Phase 6.1–6.2: `FISL-H` Height Coordinate + 15-Point `matvec_hlt`** | `gem_mojo/src/gem_mojo_kernels/fislh.mojo`, `gem_mojo/src/gem_mojo/fislh.py`, `gem_mojo/tests/test_phase6_fislh.py` | **No** (do NOT touch `__init__.mojo` or `__init__.py`) |
| **Agent H** | **Phase 6.3 + 7.1: `boreal-io`/`genphysx`/`aether`/`boreal-solar` Bridge & Column-Bus** | `gem_mojo/src/gem_mojo/io_bridge.py`, `gem_mojo/src/gem_mojo/physics_bus.py`, `gem_mojo/tests/test_phase7_coupling.py` | **No** (do NOT touch `__init__.py`) |

> **Strict Zero-Conflict Rule:** Agents F, G, and H must **ONLY** create their 3 exclusive files and import directly from sibling modules (`from gem_mojo.fislp import ...`, `from gem_mojo.solver import ...`, etc.) rather than top-level `gem_mojo`. Do NOT edit `gem_mojo/src/gem_mojo_kernels/__init__.mojo` or `gem_mojo/src/gem_mojo/__init__.py` during parallel runs. **None of Agents E–H may run `git commit`, `git checkout`, or `git stash`** (leave all edits uncommitted for Step 2 integration).

---

## Step 1: Copy-Pasteable Prompts for 4 Parallel Cursor Agents

### Prompt for Agent E — Static Mojo 1.2 / MAX 26.7 Pre-Flight Audit & Fixes
```text
Read AGENTS.md, .cursor/rules/gem-mojo.mdc, and compare every existing Mojo file in gem_mojo/src/gem_mojo_kernels/{common,grid_metrics,diagnostics,advection,solver,fislp,diffusion,yinyang}.mojo against the verified Mojo 1.2 / MAX 26.7 conventions in external/genphysx/src/genphysx_kernels/{__init__,common,filters}.mojo and external/aether/src/aether_kernels.mojo.
Audit and fix ONLY those 8 existing .mojo files for any Mojo 1.2 compiler traps:
1. Imports (`from std.python import PythonObject`, `from std.python.numpy import from_numpy_array`, `from max.algorithm import parallelize`, `from std.math import ...`, `InlineArray` / `List` / `Span` imports).
2. `from_numpy_array[DType.float64](local_var)` mutability & local `var` rebinding before passing `PythonObject`.
3. `parallelize` closure syntax (`def work(wid: Int) {imm ...}:`), ensuring mutated buffers/Spans and captured scalars follow exact `genphysx_kernels` conventions.
4. Exact argument count and tuple `meta` index alignment between every `py_*` function in those `.mojo` files and its Python caller in `gem_mojo/src/gem_mojo/{grid,advection,solver,fislp,diffusion,yinyang}.py` (read `.py` callers read-only; fix mismatches on the `.mojo` side or report them).
5. Write a concise audit report in doc/mojo_dycore/mojo12_preflight_audit.md listing every issue found and fixed.
Do NOT modify __init__.mojo, fislh.mojo, or any .py file. Do NOT run git commit or git checkout.
```

### Prompt for Agent F — Phase 4.5 / 5.2: End-to-End `dynstep()` + `psadj` + Canonical Runner
```text
Read AGENTS.md, doc/mojo_dycore/01_mathematics_and_discretization.md, doc/mojo_dycore/05_fislp_discrete_spec.md, and src/gemdyn/src/base/{dynstep.F90,tstpdyn.F90,psadj_init_hlt.F90,psadj_hlt.F90,dry_sfc_pressure_hlt_8.F90}.
Implement the unified end-to-end FISL-P dynamical timestep driver and global dry-air mass fixer by creating ONLY these 3 files:
1. gem_mojo/src/gem_mojo/psadj.py:
   - compute_dry_air_mass(s, area_mask, pref=100000.0) in float64 (supporting both LAM (nj, ni) and Yin-Yang (2, nj, ni) area masks).
   - apply_psadj(s, target_mass, area_mask, pref=100000.0) -> corrected s conserving global dry-air mass to < 1e-14.
2. gem_mojo/src/gem_mojo/driver.py:
   - DynStepConfig dataclass (dt, b_a, tstr, hydrostatic, schm_itcn, schm_itnlh, solver_mode="direct"|"fgmres", enable_advection, enable_hzd, hzd_pwr, hzd_lnr, vspng_nk, enable_psadj, is_yinyang).
   - dynstep(state, vgrid, vops, inv_dx, inv_dy, area_mask, config, tracers=None, vsearch=None, yyg_stencils=None, phy_tendencies=None) wiring together gem_mojo.fislp, gem_mojo.advection, gem_mojo.solver, gem_mojo.diffusion, gem_mojo.yinyang, and gem_mojo.psadj.
   - run_forecast(state, n_steps, ...) returning final state + per-step conservation diagnostics.
3. gem_mojo/tests/test_phase5_driver.py:
   - Import directly from gem_mojo.psadj and gem_mojo.driver.
   - Verify psadj dry-air mass conservation < 1e-14 (gated with gem_val.evaluate_stage(StageName.PSADJ.value, ...) & compute_conservation_metrics).
   - Verify multi-step isothermal rest-state invariance (< 1e-12) and multi-step 2D non-hydrostatic warm-bubble buoyant ascent + symmetry using dynstep() with enable_psadj=True and enable_hzd=True (using canonical solve_helmholtz_direct_periodic or gem_mojo.solver.solve_helmholtz_direct).
Do NOT modify gem_mojo/src/gem_mojo/__init__.py or any existing file. Do NOT run git commit or git checkout.
```

### Prompt for Agent G — Phase 6.1–6.2: `FISL-H` Height Coordinate & 15-Point `matvec_hlt`
```text
Read AGENTS.md, doc/mojo_dycore/01_mathematics_and_discretization.md (Section 3.2), and src/gemdyn/src/base/{fislh_hybrid.F90,vertical_metric.F90,fislh_rhs.F90,fislh_pre.F90,fislh_nli.F90,fislh_bac.F90,matvec_hlt.F90,set_dync.F90}.
Implement Phase 6.1–6.2 (FISL-H height-based hybrid coordinate + 15-point implicit metric stencil) by creating ONLY these 3 files:
1. gem_mojo/src/gem_mojo_kernels/fislh.mojo (Mojo 1.2 / MAX 26.7 syntax matching read-only external/genphysx/src/genphysx_kernels/{common,filters}.mojo — do not depend on Agent E's edits to diagnostics.mojo/solver.mojo):
   - py_matvec_hlt_15pt_periodic: fused 15-point 3D Helmholtz stencil from matvec_hlt.F90 in float64 (parallelized over (k, j) respecting _effective_workers()).
   - py_fislh_vertical_metrics: computes terrain-following GVM metrics (mc_Jx, mc_Jy, mc_iJz, mc_logJz, mc_Ix, mc_Iy, mc_Iz) in float64.
2. gem_mojo/src/gem_mojo/fislh.py:
   - FISLHVerticalGrid, FISLHMetrics, and FISLHState dataclasses.
   - build_fislh_vertical_grid(z_m_levels, h_s, h_sl=None, rcoef1=1.0, rcoef2=1.0) & compute_fislh_metrics(...) (calling Mojo kernel with pure-NumPy float64 fallback).
   - matvec_hlt_15pt(vec, stencil15) (calling Mojo kernel with NumPy fallback, pluggable directly into gem_mojo.solver.solve_helmholtz_fgmres!).
   - fislh_rhs() matching fislh_rhs.F90 in float64.
3. gem_mojo/tests/test_phase6_fislh.py:
   - Import directly from gem_mojo.fislh.
   - Verify flat-terrain limit (h_s == 0 -> Jx == Jy == Ix == Iy == 0, iJz == 1/dz) and non-trivial Schär-mountain terrain metrics (positive Jz everywhere, exact finite-difference Jacobian).
   - Verify 15-point matvec_hlt_15pt matches 7-point matvec_p when cross-terms are zero (< 1e-13 via gem_val.evaluate_stage(StageName.SOL.value, ...)) and solves via gem_mojo.solver.solve_helmholtz_fgmres.
   - Verify FISL-H isothermal hydrostatic rest state produces zero fislh_rhs (< 1e-13 via gem_val.evaluate_stage(StageName.RHS.value, ...)).
Do NOT modify gem_mojo/src/gem_mojo_kernels/__init__.mojo, gem_mojo/src/gem_mojo/__init__.py, or any existing file. Do NOT run git commit or git checkout.
```

### Prompt for Agent H — Phase 6.3 + 7.1: Ecosystem Forecast Bridge & Column-Bus Coupling
```text
Read AGENTS.md, doc/mojo_dycore/README.md, doc/mojo_dycore/06_rpnphy_mach_spec.md, validation/gem_val/column_bus.py, external/boreal-io/README.md, external/genphysx/README.md, and external/boreal-solar/README.md.
Implement Phase 6.3 (boreal-io / genphysx / aether forecast I/O bridge) and Phase 7.1 (rpnphy + GEM-MACH 3.2 column-bus coupling with boreal-solar) by creating ONLY these 3 files:
1. gem_mojo/src/gem_mojo/io_bridge.py:
   - load_initial_state_from_fst(fst_path, genphysx_ds=None, vars=None) -> DynState + metadata using `boreal.io.open_fst` (with clean optional-dependency fallback / mockable loader) and `genphysx` ME/MEL -> fis0/sls mapping.
   - export_state_to_fixture(state, manifest_meta, out_dir) -> saves via validation/gem_val/schema.py NpzAdapter so `gem-val verify` can score any forecast run directly.
2. gem_mojo/src/gem_mojo/physics_bus.py:
   - ColumnBusAdapter converting between 3D DynState (nk, nj, ni) and flattened 2D (nk, ncol) validation/gem_val/column_bus.py ColumnBusState.
   - SplitPhysicsCoupler implementing GEM's `Schm_phycpl_S = 'split'` coupling (`phy_cplm`, `phy_cplt`, `b_a`, `b_a_m`) and optional `boreal.solar.solar_position` cos_sza (`CX`) injection (with pure-NumPy analytical fallback when boreal-solar is absent).
   - Reference simplified column operators for end-to-end testing: `kessler_warm_rain_column` (water-conserving microphysics) and `simple_so2_so4_column` (sulfur-conserving GEM-MACH oxidation).
3. gem_mojo/tests/test_phase7_coupling.py:
   - Import directly from gem_mojo.io_bridge and gem_mojo.physics_bus.
   - Gate both `kessler_warm_rain_column` and `simple_so2_so4_column` through `validation/gem_val/column_bus.py :: audit_column_operator()` (proving column-permutation invariance == 0, non-negativity, total water & sulfur conservation < 1e-13).
   - Verify mocked `boreal.io.open_fst` + `genphysx` Dataset -> `DynState` -> `export_state_to_fixture` -> `gem_val.evaluate_stage()` round-trip.
Do NOT modify gem_mojo/src/gem_mojo/__init__.py or any existing file. Do NOT run git commit or git checkout.
```

---

## Step 2: Post-Merge Integration Prompt (Run Once After Merging Agents E–H)
```text
Register py_matvec_hlt_15pt_periodic and py_fislh_vertical_metrics from gem_mojo/src/gem_mojo_kernels/fislh.mojo in gem_mojo/src/gem_mojo_kernels/__init__.mojo, and export the public APIs from gem_mojo/src/gem_mojo/{psadj,driver,fislh,io_bridge,physics_bus}.py in gem_mojo/src/gem_mojo/__init__.py. Verify all imports, signatures, and pytest suites cleanly.
```
