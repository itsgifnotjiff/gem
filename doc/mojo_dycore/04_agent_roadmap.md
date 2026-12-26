# 04 — Chunked Agent Execution Roadmap

This roadmap breaks the Mojo/MAX rewrite of the GEM dynamical core into **discrete, self-contained Work Packages ("Chunks")**. Each chunk has:
- **Goal & Scope**
- **Fortran Reference Files** (in `src/gemdyn/src/base/` and `src/gemdyn/src/canonical/`)
- **Mojo / MAX Contract** (structs, `LayoutTensor` shapes, dtypes, custom ops)
- **Acceptance Criteria** (exact verification test)
- **Parallelism / Dependencies** (which chunks can be delegated to separate agents simultaneously)

---

## Dependency Overview

```
Phase 0 (Scaffolding & Golden Fixtures)
   ├── Chunk 0.1: Repo layout (Pixi + hatch_mojo_hook.py), LayoutTensor state structs
   └── Chunk 0.2: [DONE in validation/] Golden fixture exporter, gem-val CLI & PBS Pro harness
         │
Phase 1 (Grid, Vertical Coordinates & Operators)  [Can run 1.1, 1.2, 1.3 in parallel]
   ├── Chunk 1.1: Horizontal Arakawa C-grid FD metrics (reusing aether.grids Z/U)
   ├── Chunk 1.2: FISL-P Charney-Phillips weights (reusing aether.vertical vgrid/convip)
   └── Chunk 1.3: Vertical elliptic operator & eigen-decomposition (set_oprz, preverln)
         │
Phase 2 (Semi-Lagrangian Advection Engine — ADZ)
   ├── Chunk 2.1: Dynamic 3D Tricubic & Trilinear Lagrange kernels (MAX custom op)
   ├── Chunk 2.2: Trajectory solver & staggered traj interp (reusing aether FindPos pattern)
   └── Chunk 2.3: Tracer advection + quasi-monotone clipping + Bermejo-Conde conservation
         │
Phase 3 (3D Elliptic Helmholtz Solver — SOL)
   ├── Chunk 3.1: 7-point 3D Helmholtz matvec (matvec_p) + LAM boundary conditions
   ├── Chunk 3.2: Direct single-GPU vertical-eigenmode + 2D FFT/Thomas solver (sol_direct)
   └── Chunk 3.3: Iterative 3D FGMRES + Block-Jacobi preconditioner (sol_fgmres, pre_jacobi)
         │
Phase 4 (FISL-P Core Timestep & LAM Validation)
   ├── Chunk 4.1: Diagnostics (diag_fip, diag_mu) & explicit RHS (fislp_rhs)
   ├── Chunk 4.2: Linear elimination (pre) & Nonlinear residual (nli)
   ├── Chunk 4.3: Back-substitution (bac) & full tstpdyn/dynstep loop
   ├── Chunk 4.4: Horizontal diffusion, Smagorinsky & vertical/eq sponge (hzd_main)
   └── Chunk 4.5: LAM Canonical Validation (2D/3D Thermal Bubble + Schär Mountain)
         │
Phase 5 (Global Yin-Yang Grid & Global Canonical Benchmarks)
   ├── Chunk 5.1: Yin-Yang pilot cubic exchange & wind rotation (reusing aether.grids.u/yymask)
   ├── Chunk 5.2: Yin-Yang Helmholtz coupling + global dry-air mass fixer (psadj_hlt)
   └── Chunk 5.3: Global Canonical Validation (Williamson 1, 2, 5, 6 + DCMIP 3-1, 4-1)
         │
Phase 6 (FISL-H Height Coordinate & Ecosystem End-to-End Integration)
   ├── Chunk 6.1: FISL-H vertical coordinate & terrain metric factors (fislh_hybrid, metric)
   ├── Chunk 6.2: FISL-H RHS/PRE/NLI/BAC + 15-point implicit stencil (matvec_hlt)
   └── Chunk 6.3: End-to-end boreal-io + genphysx + aether + suites_sample 24h forecast
         │
Phase 7 (Pluggable Column Physics & GEM-MACH 3.2 Stack)
   ├── Chunk 7.1: Column-bus adapter + boreal-solar (CX/J_N) + genphysx surface fields
   ├── Chunk 7.2: GEM-MACH 3.2 column chemistry/aerosols (ADOM2KPP + CAM2BINS)
   └── Chunk 7.3: Single operational rpnphy stack + boreal-postproc diagnostics
```

---

## Phase 0 — Scaffolding & Golden Verification Harness

### Chunk 0.1: Mojo/MAX Project Skeleton & Zero-Copy State Structs
- **Goal:** Establish the standalone `gem_mojo` package layout following the exact ECCC-MSC ecosystem conventions (`pyproject.toml` with `[tool.pixi.workspace]` on `linux-64`, Python `>=3.12,<3.14`, `max >=26.7.0,<26.8` + `fortiers` + `conda-forge`, `hatchling` + `scripts/hatch_mojo_hook.py`), with explicit `GridConfig`, `HorizontalMetrics`, `VerticalGrid`, `TimeStepParams`, `DynState`, and `Workspace` structs using row-major `(k, j, i)` `LayoutTensor`s.
- **Ecosystem References:** `external/aether/pyproject.toml`, `external/genphysx/pyproject.toml`, `external/aether/scripts/hatch_mojo_hook.py`.
- **Fortran References:** `gmm_vt0.F90`, `gmm_vt1.F90`, `mem_tstp.F90`, `cstv_mod.F90`, `dyn_fisl_options.F90`, `dynkernel_options.F90`.
- **Contract:** Zero global singletons; all kernels take explicit `LayoutTensor` views; support both `DType.float32` and `DType.float64` state buffers with `DType.float64` internal accumulation.
- **Acceptance:** `pixi run test` builds the Mojo extension on CPU and GPU targets; zero-copy round-trip from `xarray.Dataset` / NumPy verified in `pytest`.

### Chunk 0.2: Golden Reference Fixture Generator & Test Harness — `[IMPLEMENTED in validation/]`
- **Status:** Implemented under [validation/](../../validation/README.md) (`gem_val`, `gem_val_dump.F90`, `hpc/run_validation.pbs`, `BorealIOAdapter`).
- **Remaining when Fortran HPC dumps are generated:** Run `gem_val_dump.F90` on a small $24\times 24\times 15$ Fortran GEM job and archive the golden SHA256 fixtures alongside `external/suites_sample` for CI parity gating.

---

## Phase 1 — Grid Geometry, Vertical Coordinates & Linear Operators

### Chunk 1.1: Horizontal Arakawa C-Grid FD Metrics & Coriolis (Reusing `aether.grids`)
- **Goal:** Ingest `Z`/`U` grid coordinates, rotated spherical projections, and overlap masks directly from `aether.grids` (`external/aether/src/aether/grids/{z.py,u.py,yymask.py,_rotated.py}`), and compute GEM's internal Arakawa C-grid finite-difference metrics (`invDXM`, `invDXMu`, `invDYM`, `invDYMv`, $\cos\phi$, $\tan\phi/a$, Coriolis `fcoru`, `fcorv`). **Do not reimplement RPN grid decoding.**
- **Fortran References:** `set_geomh.F90`, `geomh_mod.F90`, `set_coriolis_shallow.F90`, `coriolis_mod.F90`.
- **Contract:** Pure `float64` `HorizontalMetrics` struct constructed either from an `aether` grid or analytical `(ni, nj, dx, dy, x0, y0)` parameters.
- **Acceptance:** All metric arrays match Fortran `set_geomh` and `validation/gem_val/canonical/grid_spec.py` to $< 10^{-13}$ relative $L_2$.

### Chunk 1.2: FISL-P Hybrid Vertical Coordinate & Timestep Constants (Reusing `aether.vertical`)
- **Goal:** Ingest `vgrid` / `convip` hybrid `A, B, C` coefficients from `aether.vertical` (`external/aether/src/aether/vertical/{_convip.py,_levels.py,_zref.py}`), and compute GEM's Charney-Phillips staggered levels (`Ver_z_8%{m,t,x}`), spacings, averaging weights (`Ver_wp*`, `Ver_wm*`, `Ver_wpstar`, `Ver_wmstar`, `Ver_bzz_8`), and `set_params` time-stepping constants ($\tau, \beta, \epsilon, \gamma$). **Do not reimplement `vgd` / `convip` parsing.**
- **Fortran References:** `set_zeta.F90`, `ver_mod.F90`, `set_params.F90`, `set_dync.F90`.
- **Contract:** Pure `float64` `VerticalGrid` and `TimeStepParams` structs.
- **Acceptance:** Every 1D vertical array and scalar constant matches Fortran `set_zeta` + `set_params` to $< 10^{-13}$.

### Chunk 1.3: Vertical Helmholtz Tridiagonal Operators & Eigen-Decomposition
- **Goal:** Assemble the three tridiagonal vertical matrices (`Opr_opszp2_8`, `Opr_opszpl_8`, `Opr_opszpm_8`) with closed-top and open-top BCs, and compute the vertical eigenvalues (`Opr_zeval_8`) and left/right eigenvectors (`Opr_lzevec_8`, `Opr_zevec_8`).
- **Fortran References:** `set_oprz.F90`, `preverln.F90`, `eigen.F90`, `nsyeigl.F90`.
- **Contract:** `VerticalOperators` struct holding tridiagonal diagonals `(3, Nk)` and eigenmatrices `(Nk, Nk)` in `float64`.
- **Acceptance:** $V^{-1} \mathcal{L}_z V = \text{diag}(\Lambda)$ to $< 10^{-12}$, and eigenvalues match Fortran `set_oprz` to $< 10^{-12}$.

---

## Phase 2 — Semi-Lagrangian Advection Engine (`ADZ`)

### Chunk 2.1: Dynamic 3D Trilinear & Tricubic Lagrange Interpolation Kernels
- **Goal:** Implement high-throughput Mojo SIMD + GPU MAX custom ops for time-varying Semi-Lagrangian departure points (distinct from `aether`'s static Parquet-cached CSR regridding):
  1. `trilinear_interp_3d_vec3` (for trajectory wind lookup, matching `tricublin_zyx3_n`).
  2. `tricubic_lagrange_3d_batched` (supporting a stack of 1–3 fields sharing the same departure coordinates `(z_D, y_D, x_D)` on non-uniform vertical levels).
- **Ecosystem / Fortran References:** `turbo_tricublin.c`, `adz_interp_hlt.F90`, `tricublin_f90.inc`; follow `external/aether/src/aether/_mojo/vertical.py` (`FindPos`) for non-uniform vertical lookup ergonomics.
- **Contract:** Input field `(Nk, Nj + 2*hy, Ni + 2*hx)`, departure coords `(3, Nk, Nj, Ni)` in `float64`, output `(Nk, Nj, Ni)`.
- **Acceptance:** Exact cubic polynomial reproduction to machine precision; matches Fortran `adz_tricub_hlt` to $< 10^{-6}$ (f32) / $< 10^{-12}$ (f64).

### Chunk 2.2: Semi-Lagrangian Trajectory Solver & Staggered Interpolation
- **Goal:** Implement wind preparation (`adz_prepareWinds`), $O(1)$ vertical lookup table (`adz_search_m`), fixed-point trajectory iteration (`adz_traject`), and staggered departure point interpolation (`adz_interp_traj` for $U, V, T$ grids).
- **Fortran References:** `adz_prepareWinds.F90`, `adz_traject.F90`, `adz_interp_traj.F90`, `adz_main.F90`, `adz_set.F90`.
- **Contract:** Produces `Adz_pm`, `Adz_pmu`, `Adz_pmv`, `Adz_pt` in `float64` and advects all 6 RHS fields (`rhsu..rhsf`).
- **Acceptance:** Matches Fortran departure coordinates to $< 10^{-12}$ and passes **Williamson Case 1** (solid-body advection) in LAM/periodic test mode.

### Chunk 2.3: Tracer Advection, Quasi-Monotone Clipping & Mass Conservation
- **Goal:** Implement tracer advection stack with cubic-to-linear quasi-monotone clipping (`bicubHQV_lin_mono`) and Bermejo-Conde mass fixer (`Bermejo_Conde.F90`).
- **Fortran References:** `adz_tracers.F90`, `bicubHQV_lin_mono.F90`, `Bermejo_Conde.F90`, `ILMC_LAM.F90`.
- **Contract:** Batched over `N_tr` tracers `(N_tr, Nk, Nj, Ni)` in a single GPU launch.
- **Acceptance:** Passes **DCMIP 1-1 / 1-2** deformational tracer transport with mass conservation error $< 10^{-14}$ and zero unphysical undershoots.

---

## Phase 3 — 3D Elliptic Helmholtz Solver (`SOL`)

### Chunk 3.1: 7-Point 3D Helmholtz Matrix-Vector Product (`matvec_p`)
- **Goal:** Implement the separable 7-point 3D Helmholtz operator $(a^2 \nabla_H^2 + \mathcal{L}_z) P$ as a fused Mojo/MAX custom op in `float64` with LAM Dirichlet/Neumann pilot boundary conditions.
- **Fortran References:** `matvec_p.F90`, `sol_prepabc.F90`.
- **Contract:** Input `P: LayoutTensor[float64, (Nk, Nj+2, Ni+2)]`, output `AP: LayoutTensor[float64, (Nk, Nj, Ni)]`.
- **Acceptance:** Matches Fortran `matvec_p` to $< 10^{-13}$.

### Chunk 3.2: Direct Single-GPU Separable Solver (`sol_direct`)
- **Goal:** Implement the vertical-eigenmode projection + batched 1D FFT in $x$ + batched tridiagonal Thomas solve in $y$ + inverse projection on CPU and GPU.
- **Fortran References:** `sol_direct.F90`, `sol_fft_lam.F90`, `sol_abc.F90`.
- **Contract:** Solves `AP = rhs_sol` directly in `float64` with zero MPI transposes on single-GPU.
- **Acceptance:** Residual $\|A P - \text{rhs}\|_2 / \|\text{rhs}\|_2 < 10^{-12}$; matches Fortran `sol_direct` to $< 10^{-11}$.

### Chunk 3.3: Iterative 3D FGMRES + Tiled Block-Jacobi Preconditioner (`sol_iterative3d`)
- **Goal:** Implement `float64` Flexible GMRES (`sol_fgmres`) with deterministic parallel dot-product reductions and the tiled 3D Additive-Schwarz Block-Jacobi preconditioner (`pre_jacobi_hlt`).
- **Fortran References:** `sol_iterative3d.F90`, `sol_fgmres.F90`, `pre_jacobi_hlt.F90`, `dist_dotproduct.F90`.
- **Contract:** Accepts a generic `matvec` functor (so it works seamlessly for `matvec_p`, Yin-Yang, and later `matvec_hlt` 15-point stencil!).
- **Acceptance:** Converges in the same iteration count ($\pm 1$) as Fortran GEM to residual $< 10^{-10}$, matching `sol_direct` to $< 10^{-10}$.

---

## Phase 4 — FISL-P Core Timestep & LAM Validation

### Chunk 4.1: Diagnostic Relations (`diag_fip`, `diag_mu`) & Explicit RHS (`fislp_rhs`)
- **Goal:** Implement the upward vertical integral `diag_fip`, non-hydrostatic ratio `diag_mu`, and all six explicit RHS equations (`orhsu, orhsv, orhsc, orhst, orhsw, orhsf`) with optional physics tendency injection (`phy_*_tend`, `phy_cplm`, `phy_cplt`) and `Schm_autobar_L` support.
- **Fortran References:** `diag_fip.F90`, `diag_mu.F90`, `fislp_rhs.F90`.
- **Contract:** Column-parallel `(j, i)` kernels for `diag_fip`; fused 3D stencil for `fislp_rhs`.
- **Acceptance:** Matches Fortran `fislp_rhs` outputs to $< 10^{-6}$ (f32) / $< 10^{-13}$ (f64).

### Chunk 4.2: Linear Elimination (`pre`) & Nonlinear Residual (`nli`)
- **Goal:** Implement algebraic elimination `pre` (including lower surface BC and optional `Schm_opentop_L` upper BC) and nonlinear deviation assembly `nli` producing `rhs_sol`.
- **Fortran References:** `pre.F90`, `nli.F90`, `oro_adj.F90`.
- **Contract:** Exact `float64` accumulation before casting to state dtype; `rhs_sol` strictly `float64`.
- **Acceptance:** Matches Fortran `rhs_sol` to $< 10^{-6}$ (f32) / $< 10^{-12}$ (f64).

### Chunk 4.3: Back-Substitution (`bac`) & Full `tstpdyn` / `dynstep` Driver
- **Goal:** Implement `bac` ($P_{\text{top}}, P_{\text{srf}} \to w \to q \text{ recurrence} \to u, v \to s \to \dot{\zeta} \to \phi' \to T$) and wire the full outer Crank-Nicolson (`Schm_itcn`) and inner nonlinear (`Schm_itnlh`) loops.
- **Fortran References:** `bac.F90`, `tstpdyn.F90`, `dynstep.F90`, `firstguess.F90`, `t02t1.F90`.
- **Contract:** Complete, zero-allocation `step_dynamics(state, workspace, grid, params)` MAX graph / Mojo entry point.
- **Acceptance:** 10-step LAM integration matches Fortran GEM to $< 10^{-5}$ (f32) / $< 10^{-11}$ (f64).

### Chunk 4.4: Horizontal Diffusion, Smagorinsky & Sponge Layers (`hzd_main`)
- **Goal:** Implement explicit $\nabla^{2n}$ background diffusion (`hzd_exp`), momentum diffusion between CN iterations (`hzd_momentum`), optional 3D Smagorinsky (`hzd_smago_main`), and top vertical sponge (`Vspng_nk`).
- **Fortran References:** `hzd_main.F90`, `hzd_exp.F90`, `hzd_momentum.F90`, `hzd_smago_main.F90`, `vspng_set.F90`.
- **Acceptance:** Matches Fortran `hzd_main` to $< 10^{-6}$ (f32) / $< 10^{-12}$ (f64); stable over 1000-step integrations.

### Chunk 4.5: LAM Canonical Validation Milestone
- **Goal:** Port initial conditions for the **2D/3D Non-Hydrostatic Thermal Bubble** and **DCMIP Schär Mountain Wave** and validate the complete Mojo LAM dynamical core on CPU and GPU.
- **Fortran References:** `bubble_fislP_data.F90`, `dcmip_Schaer_mountain.F90`.
- **Acceptance:** Quantitative parity with Fortran GEM on $\theta'$ bubble structure, $w_{\max}$, and mountain-wave momentum flux; GPU speedup benchmarked.

---

## Phase 5 — Global Yin-Yang Grid & Global Canonical Benchmarks

### Chunk 5.1: Yin-Yang Pilot Cubic Exchange & Vector Rotation (Reusing `aether.grids.u`)
- **Goal:** Reuse `aether.grids.u`, `yymask.py`, and `_rotated.py` (`external/aether/src/aether/grids/`) for Yin-Yang panel geometry and overlap masks; precompute static Yin↔Yang pilot-strip cubic interpolation stencils and $2\times 2$ vector rotation matrices; implement single-launch GPU gather-scatter ops for `yyg_int_xch_scal`, `yyg_xchng_vec_uv2uv`, and `yyg_blend` on `(2, Nk, Nj, Ni)` tensors.
- **Fortran References:** `yyg_init.F90`, `yyg_initstencils.F90`, `yyg_int_xch_scal.F90`, `yyg_xchng_vec_uv2uv.F90`, `yyg_blend.F90`.
- **Acceptance:** Smooth analytical scalar and vector fields on the sphere exchange between Yin and Yang with $O(\Delta x^4)$ cubic accuracy and match Fortran `yyg_*` to $< 10^{-12}$.

### Chunk 5.2: Yin-Yang Helmholtz Coupling & Global Dry-Air Mass Conservation (`psadj`)
- **Goal:** Wire `yyg_int_xch_scal` inside `sol_fgmres`'s `matvec` (and `yyg_rhs_xchng` for `sol_direct`), and implement global dry-air mass conservation (`psadj_init`, `psadj_hlt`) using `geomh_area_mask_8` and deterministic `float64` reductions.
- **Fortran References:** `yyg_rhs_xchng.F90`, `psadj_init_hlt.F90`, `psadj_hlt.F90`, `dry_sfc_pressure_hlt_8.F90`.
- **Acceptance:** Global dry-air mass conserved to $< 10^{-14}$ over 100+ timesteps; Yin-Yang Helmholtz residual $< 10^{-10}$.

### Chunk 5.3: Global Canonical Validation Milestone
- **Goal:** Run and validate **Williamson Cases 1, 2, 5, 6** (`Schm_autobar_L`) and **DCMIP 3-1 (Gravity Wave) + 4-1 (Baroclinic Wave)** on the global Yin-Yang grid on GPU.
- **Fortran References:** `wil_case1.F90`, `wil_case2.F90`, `wil_case5.F90`, `wil_case6.F90`, `dcmip_gravity_wave.F90`, `dcmip_baroclinic_wave_2012.F90`.
- **Acceptance:** All $L_1, L_2, L_\infty$ error norms and Day-9 baroclinic $p_{s,\min}(t)$ match Fortran GEM and published DCMIP reference curves.

---

## Phase 6 — FISL-H Height Coordinate & Ecosystem Integration

### Chunk 6.1: FISL-H Vertical Hybrid Coordinate & Terrain Metric Factors (`GVM`)
- **Goal:** Implement height-based hybrid coordinate `fislh_hybrid` and static geometric metric factors `mc_Jx_8`, `mc_Jy_8`, `mc_iJz_8`, `mc_logJz_8`, `mc_Ix_8`, `mc_Iy_8`, `mc_Iz_8`.
- **Fortran References:** `fislh_hybrid.F90`, `vertical_metric.F90`, `metric_mod.F90`, `fislh_set_oprz.F90`.
- **Acceptance:** Matches Fortran `GVM` metric tensors to $< 10^{-13}$.

### Chunk 6.2: FISL-H Core (`fislh_rhs/pre/nli/bac`) & 15-Point Implicit Stencil (`matvec_hlt`)
- **Goal:** Implement the FISL-H dynamical core kernels reusing Phases 1–3 (`ADZ`, `FGMRES`, `yyg_*`, `hzd_*`), plus the 15-point implicit metric stencil `matvec_hlt` for `FISLH_LHS_metric_L = .true.`.
- **Fortran References:** `fislh_rhs.F90`, `fislh_pre.F90`, `fislh_nli.F90`, `fislh_bac.F90`, `matvec_hlt.F90`, `matvec3D_init_hlt.F90`.
- **Acceptance:** Passes `bubble_fislH_data` thermal bubble and DCMIP Schär mountain wave with parity against Fortran FISL-H.

### Chunk 6.3: End-to-End `boreal-io` + `genphysx` + `aether` + `suites_sample` 24h Forecast
- **Goal:** Wire zero-copy FST ingestion/export via **`boreal.io.open_fst()` / `write()`**, surface orography (`fis0 = g * ME`, SLEVE `MEL`) via **`genphysx.generate()`**, grid remapping via **`aether.Regridder`**, and validate a 24-hour real-data dry & Kessler-moist forecast seeded from **`external/suites_sample`** against Fortran GEM using `validation/gem_val` + `ci_fstcomp` + `boreal.stat.pair_metrics`.
- **Fortran References:** `gem_run.F90`, `itf_phy_step.F90`, `tt2virt.F90`, `pw_update_GW.F90`, `dcmip_2016_physics.F90`.
- **Acceptance:** End-to-end zero-copy FST → Mojo GPU dycore → FST forecast passes `gem-val verify` and `ci_fstcomp` benchmarks on $Z_{500}$, $T_{850}$, $U_{250}$, and $p_s$.

---

## Phase 7 — Pluggable Column Physics (`rpnphy`) & GEM-MACH 3.2 Stack

*(Leveraging `boreal-solar`, `genphysx`, and `boreal-postproc` so only the core column parameterizations need porting.)*

### Chunk 7.1: Column-Bus Interface + `boreal-solar` & `genphysx` Surface Wiring
- **Goal:** Wire the `(nk, ncol)` column-bus adapter validated by `validation/gem_val/column_bus.py`, feeding `cos_sza` (`CX`) and day/night masks (`J_N`) directly from **`external/boreal-solar`** and static land/vegetation/soil fields (`MG`, `VF`, `J1`, `J2`, `Z0`, `ZP`) from **`external/genphysx`**.
- **Acceptance:** Passes `audit_column_operator()` (zero horizontal leakage, exact column-permutation invariance).

### Chunk 7.2: GEM-MACH 3.2 Column Chemistry & Aerosols (`ADOM2KPP` + `CAM2BINS`)
- **Goal:** Port the single operational GEM-MACH 3.2 column configuration (`share/configurations/GEM-MACH_3p2_cfgs/`: `ADOM2KPP` gas-phase + `CAM2BINS` 2-bin sectional aerosols + dry/wet deposition) into batched GPU/SIMD Mojo column kernels, sharing `gem_mojo`'s batched GPU `adz_tracers` transport.
- **Acceptance:** Passes `audit_column_operator()` (non-negativity, sulfur/nitrogen/carbon conservation) and matches Fortran `mach` column dumps in `gem-val verify --stage MACH_BUS`.

### Chunk 7.3: Single Operational `rpnphy` Stack & `boreal-postproc` Diagnostics
- **Goal:** Port one modern `rpnphy` parameterization set (e.g., P3 microphysics + MoisTKE PBL + CCCMA radiation + SVS/ISBA surface) module-by-module behind the column-bus contract, and delegate all post-processing/derived diagnostics (`thermo`, `pressure`, `vorticity`, `air_quality`) to **`external/boreal-postproc`** instead of porting legacy `out_*` routines.
- **Acceptance:** Each parameterization passes `gem-val verify --stage PHY_BUS` against Fortran column dumps and produces a full coupled 24h GEM-MACH forecast verified via `ci_fstcomp` and `boreal-stat`.
