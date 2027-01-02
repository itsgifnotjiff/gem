# GEM Dynamical Core — Scientific Formalization & Mojo/MAX Rewrite Documentation

> **Target Codebase:** ECCC GEM 5.2 (`master` @ `ea21c260`, `src/gemdyn/`)
> **Objective:** Isolate the GEM dynamical core from legacy Fortran infrastructure (`librmn`, `rpnphy`, `pgsm`, `genphysx`, MPI/GMM scaffolding), formalize its exact continuous and discrete mathematics, and provide a chunked, agent-executable roadmap to reimplement it in **Mojo** (using MAX custom ops, `LayoutTensor`, vectorized SIMD, and zero-copy GPU-ready arrays).

---

## 1. Architectural Vision & Ecosystem Reuse Matrix

GEM's legacy Fortran implementation tightly couples:
- **Dynamical core math** (`src/gemdyn/src/base/`)
- **Physics & air-quality parameterizations** (`src/rpnphy/`, `src/mach/`)
- **Memory, grid/vgrid, surface prep, post-processing & I/O** (`gmm_*`, `out_*`, `inp_*`, `librmn`, `vgd`, `ezscint`, `GenPhysX`)
- **MPI domain decomposition & OpenMP threading** (`rpn_comm_*`, `ptopo`, `HLT_split`)

Most of the supporting stack is **already implemented and benchmarked in Mojo** in the ECCC-MSC Boreal/Aether/GenPhysX ecosystem (cloned locally under `external/`). **`gem_mojo` must NOT reimplement what these libraries already own:**

| Capability | Already Owned By | Local Reference | What `gem_mojo` Owns Instead |
| :--- | :--- | :--- | :--- |
| **FST / BURP I/O & `ci_fstcomp`** | **`boreal-io`** (`boreal.io.open_fst`, `write`, `ci_fstcomp`, ~40–50× vs `librmn`) | `external/boreal-io/` | Thin zero-copy `xarray.Dataset` ↔ `LayoutTensor` bridge |
| **CMC Grids (`Z`, `U` Yin-Yang, rotated) & `yymask`** | **`aether`** (`aether.grids.u`, `z`, `yymask`, `_rotated`, `Regridder`) | `external/aether/` | GEM internal C-grid FD metrics (`invDXMu`, `tyoa`) & runtime Yin-Yang pilot cubic exchange / wind rotation |
| **Vertical `vgrid` / `convip` & 1D `FindPos`** | **`aether`** (`aether.vertical._convip`, `_levels`, `_zref`, Mojo `FindPos`) | `external/aether/` | GEM Charney-Phillips discrete weights (`Ver_wp*`, `Ver_wm*`, `Ver_bzz`) & `set_oprz` eigendecomposition |
| **Surface Prep (`ME`, `MEL`, `MG`, `VF`, `J1`/`J2`, subgrid)** | **`genphysx`** (`generate`, `filter_me`, `GDPS-5.1` / `GEMMESO`) | `external/genphysx/` | Ingest `fis0 = g * ME`, SLEVE `MEL`, and land-surface fields directly from `genphysx` Dataset |
| **Solar Geometry (`cos_sza`/`CX`, `J_N`)** | **`boreal-solar`** (`solar_position`, `attach_solar`) | `external/boreal-solar/` | Feed directly into `rpnphy` radiation & `mach` photolysis |
| **Fast Pair Metrics & `r.diag` Stats** | **`boreal-stat`** (`pair_metrics`, `globavg`, `ke`, ~1100× vs NumPy) | `external/boreal-stat/` | Optional fast path in `validation/gem_val/` |
| **Post-Processing & Diagnostics (`out_*`)** | **`boreal-postproc`** (`thermo`, `pressure`, `vorticity`, `air_quality`) | `external/boreal-postproc/` | Drop legacy `out_*` diagnostic post-processing from `gem_mojo` |
| **Operational FST Sample Fixtures** | **`suites_sample`** (39 curated CMC FST files, `Z` & `U` Yin-Yang) | `external/suites_sample/` | Tier-2 real-data validation inputs |

```
┌───────────────────────────────────────────────────────────────────────────┐
│  ECCC-MSC Mojo Ecosystem (ALREADY BUILT — external/)                      │
│  boreal-io (FST I/O) │ genphysx (ME/MEL/MG/VF) │ aether (Z/U/vgrid/remap) │
│  boreal-solar (CX)   │ boreal-stat (metrics)   │ boreal-postproc (diag)   │
└───────────────────────────────┬───────────────────────────────────────────┘
                                │ Zero-copy xarray / LayoutTensor views
┌───────────────────────────────▼───────────────────────────────────────────┐
│               Isolated Mojo Dynamical Core (gem_mojo)                     │
│  ┌─────────────┐  ┌────────────────┐  ┌───────────────┐                   │
│  │ C-Grid & CP │  │ Dynamic 3D SL  │  │ 3D Helmholtz  │                   │
│  │ FD Metrics  │  │ (Trajectories, │  │ Solver        │                   │
│  │ + YY Halo   │  │  Tricubic SL,  │  │ (FGMRES +     │                   │
│  │ Exchange    │  │  Conservation) │  │  Block-Jacobi)│                   │
│  └─────────────┘  └────────────────┘  └───────────────┘                   │
│  ┌─────────────┐  ┌────────────────┐  ┌───────────────┐                   │
│  │ RHS / PRE / │  │ Diffusion &    │  │ Canonical     │                   │
│  │ NLI / BAC   │  │ Sponge (HZD)   │  │ Test Suite    │                   │
│  └─────────────┘  └────────────────┘  └───────────────┘                   │
│    Packaged via Pixi + hatch_mojo_hook.py (CPU SIMD + MAX GPU Ops)        │
└───────────────────────────────┬───────────────────────────────────────────┘
                                │ Column-bus contract (du/dt, dv/dt, dT/dt, dq/dt)
┌───────────────────────────────▼───────────────────────────────────────────┐
│   Pluggable Column Physics (rpnphy) & GEM-MACH Chemistry/Aerosols (mach)  │
└───────────────────────────────────────────────────────────────────────────┘
```

### Strategic Recommendation: FISL-P vs. FISL-H

GEM 5.2 contains **two** complete dynamical core kernels selected by `Dynamics_Kernel_S` in `src/gemdyn/src/base/dynkernel_options.F90`:
1. **`DYNAMICS_FISL_P`** — Log-hydrostatic-pressure hybrid vertical coordinate $\zeta = \ln \pi^*$ (Girard et al., 2014). Historically operational, supports both hydrostatic and non-hydrostatic modes, simpler horizontal metric (no terrain-following metric cross-terms in the horizontal pressure gradient on $\zeta$-surfaces; instead uses $\nabla_\zeta \phi' + R_d T \nabla_\zeta (Bs + q)$), and separable 7-point 3D Helmholtz operator.
2. **`DYNAMICS_FISL_H`** — Height-based hybrid terrain-following vertical coordinate $\zeta$ (Husain et al., 2019). Better suited for high-resolution non-hydrostatic / convective-scale modeling, cleaner thermodynamic/vertical-velocity formulation, and supports implicit metric terms (`FISLH_LHS_metric_L`) via a 15-point 3D stencil.

**Recommendation:** Formalize **both** (they share 70% of infrastructure: Arakawa C-grid, semi-Lagrangian advection `adz_*`, iterative FGMRES solver `sol_iterative3d`, Yin-Yang exchange `yyg_*`, and horizontal diffusion `hzd_*`), but **implement and validate `FISL-P` first** (especially in `Schm_autobar_L` barotropic / shallow-water mode → hydrostatic → non-hydrostatic), then add `FISL-H` as a second vertical-coordinate backend sharing the same Mojo SL advection, solver, and grid primitives.

---

## 2. Document Map

| Document | Purpose | Audience |
| :--- | :--- | :--- |
| [01_mathematics_and_discretization.md](01_mathematics_and_discretization.md) | Complete continuous & discrete equations, grid staggerings, vertical coordinates (FISL-P & FISL-H), time-stepping algorithm, elliptic elimination, SL advection, diffusion, and physics coupling | Scientists, numerics engineers, agents implementing kernels |
| [02_sticking_points_and_gpu_architecture.md](02_sticking_points_and_gpu_architecture.md) | Hardest scientific, numerical, and Mojo/MAX GPU bottlenecks: precision, elliptic solvers on GPU, SL gather patterns, vertical recurrences, Yin-Yang boundaries, memory layouts | Systems/GPU engineers, agents designing Mojo kernels & MAX ops |
| [03_validation_and_verification.md](03_validation_and_verification.md) | Multi-tier verification protocol: Fortran kernel parity dumps, built-in canonical benchmarks (Williamson, DCMIP, Bubble), tolerances, and regression harness | QA, scientists, agents writing tests |
| [04_agent_roadmap.md](04_agent_roadmap.md) | Self-contained, chunked Work Packages (`Chunk 0.1` → `Chunk 7.3`) with exact Fortran & ecosystem references, tensor contracts, and acceptance tests | Project lead & autonomous coding agents |
| [05_fislp_discrete_spec.md](05_fislp_discrete_spec.md) | Line-by-line discrete `FISL-P` equations, weights, boundary coefficients (`set_dync`), and back-substitution order (backed by `validation/gem_val/canonical/fislp_step.py`) | Numerics engineers, agents writing Mojo dycore kernels |
| [06_rpnphy_mach_spec.md](06_rpnphy_mach_spec.md) | Scoped `GEM-MACH 3.2` `rpnphy` + `mach` operator-splitting order, per-process equations/units/conservation laws, and `boreal-solar`/`genphysx` handoffs | Atmospheric/AQ scientists, agents porting column physics & chemistry |
| [07_parallel_cursor_playbook.md](07_parallel_cursor_playbook.md) | Batch 1 conflict-free parallel Cursor prompts (Phases 3–5) | Project lead & Cursor agents |
| [08_parallel_cursor_batch2.md](08_parallel_cursor_batch2.md) | Batch 2 conflict-free parallel Cursor prompts (Mojo 1.2 audit, `dynstep`/`psadj`, `FISL-H`, coupling) | Project lead & Cursor agents |
| [09_parallel_cursor_batch3.md](09_parallel_cursor_batch3.md) | Batch 3 conflict-free parallel Cursor prompts (profiling, HPC bench, GEM-MACH 3.2, colleague & GPU docs) | Project lead & Cursor agents |
| [mojo12_preflight_audit.md](mojo12_preflight_audit.md) | Static Mojo 1.2 / MAX 26.7 pre-flight audit of all kernel files | Mojo/HPC engineers |
| [10_colleague_onboarding_guide.md](10_colleague_onboarding_guide.md) | Colleague quickstart: Pixi setup, `gem-val` scorecards, canonical runs, `boreal-io` FST ingest, custom column physics/chem | ECCC scientists & collaborators |
| [11_max_gpu_migration_guide.md](11_max_gpu_migration_guide.md) | Blueprint for lifting CPU Mojo 1.2 kernels to MAX GPU `@compiler.register` custom ops (`LayoutTensor`, `DeviceContext`) | GPU/MAX performance engineers |
| [12_external_contributor_guide.md](12_external_contributor_guide.md) | Zero-HPC contributor setup (`pixi run -e pydev test` / `pip`), offline canonical fixtures, and laptop-friendly workstreams | External / non-HPC contributors (Windows, macOS, Linux) |
| [gem_mojo/reports/published/README.md](../../gem_mojo/reports/published/README.md) | Sterile, push-safe compute-node benchmark, validation, and Fortran parity scorecards (gated by `check_sterile.py`) | Collaborators, reviewers, CI |

---

## 3. How to Use This Documentation with Coding Agents

Each chunk in [04_agent_roadmap.md](04_agent_roadmap.md) is designed to be handed directly to an agent in a single prompt:
1. Reference the specific **Chunk ID** (e.g., *"Implement Chunk 2.2: Semi-Lagrangian Trajectory Solver from `doc/mojo_dycore/04_agent_roadmap.md`"*).
2. Point the agent to the exact Fortran source files listed in that chunk and the mathematical specification in [01_mathematics_and_discretization.md](01_mathematics_and_discretization.md).
3. Require the agent to satisfy the **Tensor Contract** and **Acceptance Criteria** (numerical parity against Fortran reference outputs or analytical canonical solutions) before marking the chunk complete.
