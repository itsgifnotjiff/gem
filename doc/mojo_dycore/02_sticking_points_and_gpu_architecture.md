# 02 — Sticking Points, Numerical Pitfalls & Mojo/MAX GPU Architecture

Rewriting GEM's dynamical core in Mojo for unified CPU SIMD + GPU execution (via MAX custom ops and `LayoutTensor`) is very achievable, **provided** you design around a handful of subtle scientific, numerical, and GPU-hardware traps early. This document catalogs every major sticking point and prescribes the recommended Mojo/MAX solution.

---

## 1. Mixed-Precision Traps (`float32` vs `float64`)

### The Sticking Point
GEM's Fortran codebase is **deceptively mixed-precision**:
- Prognostic state arrays (`ut1`, `vt1`, `wt1`, `tt1`, `st1`, `zdt1`, `qt1`) and RHS arrays (`orhsu..orf`) are `real` (**`float32`**) by default.
- **HOWEVER**, all critical geometric metrics (`geomh_*_8`), vertical weights (`Ver_*_8`), thermodynamic constants (`Rgasd_8`, `Cstv_*_8`), SL trajectories (`Adz_wpxyz`, `Adz_pxyzm`), intermediate stencil accumulations in `rhs`/`pre`/`nli`/`bac`, and the **entire 3D elliptic solver** (`rhs_sol`, `lhs_sol`, `Opr_*_8`, `sol_fgmres`, `pre_jacobi_hlt`) are strictly **`float64`**.
- Look at `pre.F90` lines 134–136: *"Avoid mixing double*real additions to real, multiply by double and then putting it back into real... (to avoid roundoff errors)."*
- If you run the elliptic solver (`FGMRES` / vertical eigen-projection) or `diag_fip` hydrostatic integration in pure `float32`, **acoustic/gravity-wave cancellation errors destroy convergence** (the Helmholtz matrix has condition number $\sim 10^4\text{--}10^6$ due to $a^2 \nabla_H^2$ vs $\mathcal{L}_z$ aspect ratio $\Delta x / \Delta z \sim 100$).

### Mojo / MAX Solution
- Parameterize kernels on `[dtype: DType]` for state storage (`DType.float32` or `DType.float64`), **but force `DType.float64` accumulation** inside `RHS`, `PRE`, `NLI`, `BAC`, `diag_fip`, `diag_mu`, `adz_traject`, and the entire `SOL` Helmholtz solver.
- **GPU note:** Consumer GPUs have 1/32 or 1/64 FP64 throughput; datacenter GPUs (A100/H100/B200/MI300X) have 1/2 FP64 throughput. For development on consumer GPUs, keep FP64 for `SOL` and trajectories (they are memory-bandwidth bound anyway on small-to-medium grids), or explore **mixed-precision FGMRES** (FP64 outer Krylov orthogonalization + FP32 inner preconditioner `pre_jacobi_hlt`, which FGMRES mathematically supports because it is *Flexible* GMRES!).

---

## 2. Memory Layout: `(k, j, i)` vs `(i, j, k)` for GPU Coalescing & SIMD

### The Sticking Point
Fortran GEM uses column-major `(i, j, k)` with halos `(l_minx:l_maxx, l_miny:l_maxy, 1:l_nk)`.
- In Fortran, `i` is stride-1 (contiguous), so horizontal SIMD loops over `i` vectorize well, while vertical column operations (`k = 1..Nk`) stride by `ni * nj`.
- In Mojo / MAX / Python (C-order row-major `LayoutTensor`), the **last** dimension is stride-1.
- **Crucial trade-off:**
  - Horizontal stencils (`RHS`, `NLI`, `matvec`, `HZD`, `ADZ`) want `i` contiguous → **`(k, j, i)`** in row-major! That maps 1-to-1 to Fortran's `(i, j, k)` memory layout with **zero-copy** compatibility (just reversed axis order) and gives **perfect coalesced GPU memory reads along `i`**!
  - Vertical column operations (`diag_fip`, `bac` $q$-recurrence, vertical `dgemm` in `pre_jacobi_hlt` / `sol_direct`) loop sequentially in `k` while being embarrassingly parallel across `(j, i)`. With `(k, j, i)` layout, a GPU warp of 32 threads assigned to 32 consecutive `i` indices (`thread_idx.x`) **still gets 100% coalesced loads/stores at every level `k`** as all 32 threads march together from `k=1..Nk`!

### Mojo / MAX Solution
- **Standardize on row-major `(k, j, i)`** (with halo padding in `j` and `i`) for all 3D `LayoutTensor` state fields.
  - Zero-copy interop with Fortran `(i, j, k)` binary dumps and `boreal-io` Xarray datasets (which are typically `(lev, lat, lon)` = `(k, j, i)`!).
  - Coalesced GPU warps AND CPU SIMD (`simd_width_of[dtype]()`) along `i` for **both** horizontal stencils and vertical column sweeps!
  - For vertical matrix multiplies (`Opr_lzevec_8 @ X` in `pre_jacobi_hlt`), `(k, j, i)` is literally a batched `(Nk, Nk) @ (Nk, Nj*Ni)` GEMM — a single call to a MAX/Mojo matmul kernel with zero transpose!

---

## 3. The 3D Elliptic Helmholtz Solver (`SOL`) on GPU

### The Sticking Point
The Helmholtz solve is **30–50% of runtime** and the single hardest component to parallelize efficiently on GPUs:
1. **`DIRECT` solver (`sol_direct.F90`)** relies on global MPI transposes (`sol_transpose.F90`) + 1D FFT in $x$ + tridiagonal solve in $y$ + outer Yin-Yang Schwarz iterations. On a single GPU, 1D batched FFT + parallel tridiagonal solve is actually **very fast**, *except* it only works for separable LHS (`FISL-P` or `FISL-H` with `FISLH_LHS_metric_L = .false.`) and scales poorly across multi-GPU due to all-to-all transposes.
2. **`ITERATIVE_3D` solver (`sol_fgmres.F90` + `pre_jacobi_hlt.F90`)** is much more general (handles `FISLH_LHS_metric_L = .true.` 15-point stencil AND Yin-Yang natively without outer Schwarz loops), **but** has two GPU bottlenecks:
   - **Global dot products** in Arnoldi orthogonalization (`dist_dotproduct.F90`) require device-wide reductions (synchronization points).
   - **Block-Jacobi preconditioner (`pre_jacobi_hlt.F90`)** performs:
     1. Vertical eigenvector projection (`dgemm` over `Nk`)
     2. Horizontal $x$-eigenvector projection (`dgemm` over `Ni_tile`)
     3. Sequential Thomas tridiagonal solve in `j` (`j = 2..Nj`, then `Nj-1..1`)
     4. Inverse $x$-eigenvector projection + inverse vertical projection.
     On a single GPU without domain decomposition, `Ni_tile` can be large (making the `Ni x Ni` dense `dgemm` $O(N_i^2)$ unless tiled into additive-Schwarz blocks of e.g. $32\times 32$ or $64\times 64$!).

### Mojo / MAX Solution
- **Phase 1 (Single-GPU & LAM/Yin-Yang baseline):** Implement **`ITERATIVE_3D` FGMRES** with:
  - Fused 7-point (`matvec_p`) and 15-point (`matvec_hlt`) 3D stencil kernels in Mojo.
  - **Tiled Additive-Schwarz Block-Jacobi preconditioner** (e.g., $32\times 32$ or $64\times 64$ horizontal tiles mapped to GPU thread blocks / shared memory) OR **Vertical-Line Tridiagonal (column-Jacobi / Red-Black) preconditioner** as a simpler first milestone.
  - Batched Arnoldi dot products (or pipelined/fused dot-product reductions) to minimize kernel launch overhead.
- **Bonus for Single-GPU Separable Mode (`FISL-P`):** A direct **vertical-eigenmode + 2D FFT/Thomas** solver on a single GPU requires *no* MPI transpose — just a batched `(Nk, Nk)` GEMM, batched 1D FFT, and batched Thomas solve parallelized over `(k, i)`! Worth implementing as a fast reference/preconditioner.

---

## 4. Semi-Lagrangian Advection (`ADZ`) on GPU

### The Sticking Point
Semi-Lagrangian advection (`adz_traject.F90`, `adz_interp_hlt.F90`, `turbo_tricublin.c`) is the #2 hotspot and has three subtle traps:
1. **Irregular Gather Memory Access:** Each arrival point `(k, j, i)` gathers a $4\times 4\times 4 = 64$-point stencil around its floating-point departure coordinate `(z_D, y_D, x_D)`. Because adjacent arrival points move with similar wind vectors, reads have **good spatial locality** (so GPU L1/L2 texture/read-only cache works well!), *provided* the loop order keeps `(j, i)` threads together.
2. **Non-Uniform Vertical Grid Search (`adz_search_m`):** The vertical coordinate $\zeta$ is stretched. GEM uses a fast uniform lookup table `adz_search_m` + 1-step correction (`if (sig * zm > sig * ver_z_m(kk+1)) kk += 1`) to locate the vertical cell index `kk` in $O(1)$ without binary search divergence. Note that `sig` flips sign between FISL-P ($\zeta = \ln\pi^*$ increases downward) and FISL-H ($z$ decreases downward)!
3. **Wide Halos (`Adz_halox`, `Adz_haloy`):** Because SL allows $\text{CFL} > 1$ (e.g., $\text{CFL} \approx 3\text{--}5$), the extended arrays (`orhsu_ext`, `Adz_uu_ext`) require much wider halos than the standard 2-point stencil halo (`G_halox`). Departure points are clamped to `[Adz_iminposx, Adz_imaxposx]`.
4. **Staggered Departure Points (`adz_interp_traj.F90`):** Trajectories are computed once on mass ($Q$) points (`Adz_pm`) and then interpolated to $U$, $V$, and thermo ($T$) staggered points (`Adz_pmu`, `Adz_pmv`, `Adz_pt`). Missing this staggering offset introduces $O(\Delta x)$ phase errors!

### Mojo / MAX Solution (Distinction vs. `aether`)
- **Why `aether` does not replace `adz_main`:** `external/aether` builds *static* sparse CSR remapping weights between fixed grids (cached in Parquet) for multi-field regridding. Semi-Lagrangian advection has *time-varying* departure points $(x_D, y_D, z_D)$ every timestep, so `gem_mojo` still owns the dynamic 3D tricubic Lagrange kernel.
- **What to reuse from `aether`:** Reuse `aether`'s vertical `FindPos` pattern (`external/aether/src/aether/_mojo/vertical.py`) and GEM's $O(1)$ `adz_search_m` table lookup (zero warp divergence!).
- Implement a dedicated **`tricubic_lagrange_3d`** Mojo kernel using **1D tensor-product cubic Lagrange weights** ($4 + 4 + 4$ weights, $4\times 4$ horizontal contraction → $4$ vertical contraction, matching `turbo_tricublin.c`), batched over 2–3 fields sharing the same departure coordinates `(Adz_pt)` so weights are computed once.

---

## 5. Sequential Vertical Recurrences

### The Sticking Point
Three routines have a strict sequential dependency in $k$:
1. **`diag_fip.F90`**: Upward integration $k = N_k \to 1$ for geopotential perturbation $\phi'$.
2. **`bac.F90` (non-hydrostatic $q$)**: Downward 2-step recurrence $k = k_{0t} \to N_k$ (`F_q(k+1)` depends on `F_q(k)` and `F_q(k-1)`).
3. **Thomas tridiagonal solves** in `pre_jacobi_hlt` / `sol_direct`.

### Mojo / MAX Solution
**Do NOT parallelize over `k` in these kernels.** Instead, launch a 2D GPU grid over `(j, i)` (or CPU parallel loop over `j` with SIMD over `i`), where each thread/SIMD-lane walks sequentially through $k = 1\dots N_k$ (~80 levels) keeping the recurrence state in **registers**. With `(k, j, i)` memory layout, every step `k` achieves 100% coalesced memory access and zero inter-thread synchronization!

---

## 6. Yin-Yang Chimera Grid Exchange & Vector Rotation

### The Sticking Point
Global GEM runs on a **Yin-Yang** overset grid (`yyg_*.F90`), not a single lat-lon grid (which would have a polar singularity):
- Yin and Yang are two separate `(Nk, Nj, Ni)` tensors.
- At every nonlinear Helmholtz iteration (`iln`), every FGMRES `matvec`, and after diffusion/physics, the outer pilot strip of Yin must be filled by cubic interpolation from the interior of Yang (and vice versa).
- For vector fields `(u, v)`, the local unit vectors $(\hat{\mathbf{e}}_\lambda, \hat{\mathbf{e}}_\phi)$ are **rotated** between Yin and Yang (`yyg_xchng_vec_uv2uv.F90`), requiring a $2\times 2$ rotation matrix at every boundary point!

### Mojo / MAX Solution (Reusing `aether.grids.u` & `yymask`)
- **Reuse `external/aether/src/aether/grids/{u.py, yymask.py, _rotated.py}`** for Yin-Yang `U`-grid coordinate decoding, rotated spherical transforms, and overlap area masks (`geomh_area_mask_8`) — do not reimplement RPN `U`/`Z` grid parsing.
- Represent a global Yin-Yang field cleanly as a **batched 4D tensor `(2, Nk, Nj, Ni)`** (axis 0 = `{Yin, Yang}`)!
- Precompute the static Yin↔Yang pilot-strip interpolation indices, cubic Lagrange weights, and $2\times 2$ wind rotation matrices **once at grid initialization** into compact index/weight `LayoutTensor`s (or `aether` CSR weights for scalar pilot exchange).
- Then `yyg_exchange_scalar` and `yyg_exchange_vector` become **pure, single-launch gather-scatter GPU kernels** with zero dynamic branching — and on a single GPU, Yin and Yang live in the same device memory with **zero MPI communication**!

---

## 7. Global Reductions & Conservation (`psadj`, `Bermejo_Conde`, `ILMC`)

### The Sticking Point
- `psadj_hlt.F90` computes global dry-air mass integrals over the sphere (using `geomh_area_mask_8` to avoid double-counting the Yin-Yang overlap!).
- `Bermejo_Conde.F90` computes global positive/negative mass deficit weights for tracer conservation.
- Naive `float32` parallel reductions on GPU are non-associative and drift over thousands of timesteps.

### Mojo / MAX Solution
- Always accumulate global area integrals in **`float64`** (and ideally Kahan/pairwise tree reduction in a deterministic MAX reduction op) so single-GPU vs multi-GPU vs CPU results match to $<10^{-13}$.

---

## 8. Isolating Dynamics from Legacy Infrastructure (`gmm`, `vgd`, `librmn`)

### The Sticking Point
Fortran GEM scatters state across dozens of global module singletons (`gmm_vt0`, `gmm_vt1`, `mem_tstp`, `ver`, `geomh`, `cstv`, `opr`, `sol_mem`).

### Mojo / MAX Solution (Aligned with ECCC-MSC Packaging)
1. **Follow the exact ECCC-MSC Mojo package layout** established in `external/aether`, `external/boreal-io`, and `external/genphysx`:
   - `pyproject.toml` with `[tool.pixi.workspace]` (`linux-64`, Python `>=3.12,<3.14`), Modular channel (`https://conda.modular.com/max` with `max >=26.7.0,<26.8`, or `max-nightly` when tracking `boreal-io`/`aether` dev lockstep) + `fortiers` + `conda-forge`.
   - `hatchling` + `scripts/hatch_mojo_hook.py` to compile prebuilt `.so` Mojo extensions for wheels/conda while supporting `mojo.importer` JIT fallback in editable dev checkouts.
2. **Replace all Fortran global state** with explicit, immutable-where-possible structs passed into pure MAX custom ops / Mojo functions:
   - `GridConfig` / `HorizontalMetrics` (seeded from `aether.grids` `Z`/`U` grids + `yymask`, adding GEM C-grid FD metrics `geomh_*_8`, `Cori_*_8`, and Yin-Yang pilot stencils)
   - `VerticalGrid` (seeded from `aether.vertical` `vgrid`/`convip` $A, B, C$ coefficients, adding `Ver_z_8`, `Ver_dz_8`, `Ver_wp*`, `Ver_wm*`, `Opr_opszp*`, `Opr_zevec_8`, `Opr_lzevec_8`)
   - `TimeStepParams` (`dt`, `bA`, `tau`, `beta`, `Tstr`, `gama`, `epsi`, `Schm_itcn`, `Schm_itnlh`)
   - `DynState` (`u, v, w, T, zd, s, q, sl, fis0` + `tracers`) — all backed by zero-copy `LayoutTensor` buffers ingested from `boreal.io.open_fst()` and `genphysx.generate()` (`fis0 = g * ME`, SLEVE `MEL`).
   - `Workspace` (preallocated scratch buffers `orhs*`, `rhs*`, `nl_*`, `rhs_sol`, `lhs_sol`, `Adz_*` so **zero heap allocations occur during the timestep loop**!).
