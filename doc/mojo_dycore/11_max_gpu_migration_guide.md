# 11 — MAX GPU Migration Blueprint

Technical plan for lifting the **23 CPU Mojo 1.2 kernels** in `gem_mojo/src/gem_mojo_kernels/` onto GPU via MAX custom ops. Current kernels use `from_numpy_array` + `max.algorithm.parallelize`. This document is a **blueprint**: `gem_mojo` does not yet ship GPU entry points, `@compiler.register` ops, or device launches.

Read first: [02_sticking_points_and_gpu_architecture.md](02_sticking_points_and_gpu_architecture.md), [mojo12_preflight_audit.md](mojo12_preflight_audit.md), and the live CPU sources `diagnostics.mojo` / `solver.mojo`.

---

## 1. Current CPU contract (source of truth)

Registered in `gem_mojo/src/gem_mojo_kernels/__init__.mojo` (`PyInit_gem_mojo_kernels`):

| Phase | Kernel (`py_*` / Python name) | Parallel axis today |
| :--- | :--- | :--- |
| 1.1 | `build_horizontal_metrics` | metrics build |
| 1.2 | `build_vertical_grid_fislp` | vertical 1-D |
| 4.1 | `diag_fip_fislp` | `j` rows; sequential `k`; SIMD/`i` |
| 4.1 | `diag_mu_fislp` | `(k, j)` slices |
| 2.1 | `trilinear_vec3_3d` | SL gather |
| 2.1 | `tricubic_batched_3d` | SL gather |
| 2.3 | `tricubic_mono_3d` | SL + monotone clip |
| 2.2 | `adz_traject` | trajectories |
| 2.2 | `adz_interp_traj_uv` | staggered departure |
| 3.1 | `matvec_p_periodic` | `j` rows; dense `L_z` GEMV |
| 3.2 | `thomas_batch_y` | `(k, i)` lines |
| 4.1–4.3 | `fislp_rhs`, `fislp_pre`, `fislp_nli`, `fislp_bac` | FISL-P stages |
| 4.4 | `hzd_del2_periodic`, `hzd_del2n_periodic`, `vspng_apply` | HZD / sponge |
| 5.1 | `yyg_exchange_scalar`, `yyg_exchange_vector_uv`, `yyg_blend_scalar` | Yin-Yang pilots |
| 6.1–6.2 | `matvec_hlt_15pt_periodic`, `fislh_vertical_metrics` | FISL-H |

CPU idioms that GPU ports must preserve:

- Mojo 1.2 imports: `from std.python import PythonObject`, `from std.python.numpy import from_numpy_array`, `from max.algorithm import parallelize`
- `_flat_numpy` then `from_numpy_array[DType.float64]` (Mojo 1.2 borrows a 1-D C-contiguous buffer)
- `parallelize` closures: `def work(wid: Int) {imm ...}:`
- Worker cap: `_effective_workers()` honouring `OMP_NUM_THREADS`
- Layout: C-order `(nk, nj, ni)` with `_idx3(k, j, i, nj, ni) = (k * nj + j) * ni + i`
- Accumulation: `DType.float64` in diagnostics, matvec, RHS/PRE/NLI/BAC, and reductions

`validation/hpc/run_validation.pbs` already comments a GPU `select=` line for later enablement. Batch 3 Step 2 will add `gem_mojo` HPC/bench wiring; this guide does not depend on those files.

---

## 2. Target MAX GPU stack

Architecture docs and the Batch 3 playbook name the GPU custom-op surface as:

- `@compiler.register` — MAX graph custom op
- `LayoutTensor` — row-major device/host tensor view
- `DeviceContext` — device allocation, launch, synchronize

Local ecosystem evidence (read-only `external/`):

| API | Where it appears today |
| :--- | :--- |
| `from max.gpu.host import DeviceContext, DeviceBuffer` | `external/aether/src/aether_mojo/gpu_apply.mojo` (experimental scaffold) |
| `from layout import TileTensor, row_major` | `external/aether` and `external/boreal-postproc` CPU kernels |
| `LayoutTensor` | Named in `doc/mojo_dycore/{README,02,04}`; **no** `.mojo` file in this checkout uses the identifier |
| `@compiler.register` | Named in the Batch 3 playbook; **no** occurrence in this checkout |

Implementers must confirm the installed MAX 26.7 headers before compiling. If the package exposes `TileTensor` rather than `LayoutTensor`, keep the same row-major `(k, j, i)` contract and substitute the type. The examples below follow the playbook names and the **actual CPU kernel arithmetic**.

Host launch sketch (matches the aether `DeviceContext` scaffold):

```mojo
from std.sys.info import has_accelerator
from max.gpu.host import DeviceContext, DeviceBuffer

def with_device() raises:
    if not has_accelerator():
        raise Error("no accelerator")
    var ctx = DeviceContext()
    # enqueue buffers, launch kernel, ctx.synchronize()
```

Custom-op registration sketch (playbook target; not compiled in `gem_mojo` today). Confirm decorator, tensor type, and GPU index symbols against the installed MAX 26.7 headers before building:

```mojo
from layout import LayoutTensor  # or TileTensor + row_major on this MAX build
from max.gpu.host import DeviceContext

@compiler.register("gem_diag_fip_fislp")
struct DiagFipFislp:
    @staticmethod
    def execute(
        fip: LayoutTensor[DType.float64, ...],
        # remaining state / vertical weights
        ctx: DeviceContext,
    ):
        # dispatch CPU parallelize path or GPU kernel
        ...
```

GPU thread indices (`thread_idx`, `block_idx`, `block_dim`) are the standard Mojo device-kernel coordinates. They do not appear in this checkout; the aether GPU scaffold only exercises `DeviceContext` / `DeviceBuffer`.

Keep the existing `py_diag_fip_fislp` / `py_matvec_p_periodic` Python bindings as the CPU path. GPU ops sit beside them; Python callers in `grid.py` and `solver.py` stay unchanged until a later wiring step.

---

## 3. Thread-block mapping for `(k, j, i)` coalesced warps

C-order last axis `i` is stride-1. A warp of 32 threads with consecutive `thread_idx.x` along `i` issues coalesced 256-byte `float64` transactions when `ni` is a multiple of 32 (pad otherwise).

| Kernel class | Do **not** parallelize | GPU grid | Why |
| :--- | :--- | :--- | :--- |
| Horizontal stencils (`matvec_p`, RHS, HZD, ADZ) | — | 3-D: `block=(32, 4, 1)` over `(i, j, k)` | Coalesced `i`; halo/periodic neighbours in registers or L1 |
| Vertical recurrences (`diag_fip`, `bac` $q$, Thomas) | `k` | 2-D: `block=(32, 8)` over `(i, j)`; each thread walks `k` | Recurrence state stays in registers; every `k` still coalesces on `i` |
| Column physics | horizontal neighbours | 1-D over `ncol` | Column bus is already `(nk, ncol)` |
| Yin-Yang exchange | — | 1-D over pilot points | Static gather indices; scalar or $2\times 2$ wind rotate |
| Global reductions (`psadj`) | — | tree reduce in `float64` | Yin-Yang overlap uses `geomh_area_mask_8` |

Recommended launch for `diag_fip` (matches [02 §5](02_sticking_points_and_gpu_architecture.md)):

```
grid  = (ceil(ni / 32), ceil(nj / 8), 1)
block = (32, 8, 1)
thread (i, j) writes fip[nk, j, i] = fis0[j, i]
then for k = nk-1 .. 0: integrate upward in registers
```

Recommended launch for `matvec_p_periodic`:

```
grid  = (ceil(ni / 32), ceil(nj / 4), nk)
block = (32, 4, 1)
thread (i, j, k) reads P at (k, j, i±1), (k, j±1, i) with periodic wrap
                 plus L_z row GEMV over m = 0..nk-1 at column (j, i)
```

The committed `py_matvec_p_periodic` applies **dense** `(nk, nk)` `L_z` (`vops.lz_matrix`), matching the NumPy oracle `np.einsum("km,mji->kji", lz, p)`. Roadmap Chunk 3.1 described a haloed `P: (Nk, Nj+2, Ni+2)` buffer; the live kernel uses periodic wrap on `(nk, nj, ni)` with **no** extra halo. GPU code must follow the live kernel.

---

## 4. Side-by-side: `diag_fip_fislp`

### 4.1 CPU today (`diagnostics.mojo`)

Surface fill plus upward recurrence, parallel over `j`:

```mojo
var nworkers = min(_effective_workers(), max(1, nj))

def row_work(jid: Int) {
    imm fip, imm s, imm sl, imm t, imm q, imm fis0,
    imm dz_t, imm dbdz_t, imm dcdz_t, imm wpstar, imm wmstar,
    imm wp_t, imm wm_t, imm onezero,
    imm nk, imm nj, imm ni, imm nworkers, imm tstr, imm hydrostatic
}:
    var chunk = (nj + nworkers - 1) // nworkers
    var j0 = jid * chunk
    var j1 = min(j0 + chunk, nj)
    var plane = nj * ni
    for j in range(j0, j1):
        var row_off = j * ni
        var srf_base = nk * plane + row_off
        for i in range(ni):
            fip[srf_base + i] = fis0[row_off + i]

        for k_rev in range(nk):
            var k = nk - 1 - k_rev
            var km = k - 1 if k > 0 else 0
            var w1 = RGASD * dz_t[k]
            var db = dbdz_t[k]
            var dc = dcdz_t[k]
            var k_base = k * plane + row_off
            var kp1_base = (k + 1) * plane + row_off
            if hydrostatic:
                for i in range(ni):
                    var metric = Float64(1.0) + db * s[row_off + i] + dc * sl[row_off + i]
                    fip[k_base + i] = fip[kp1_base + i] + w1 * (t[k_base + i] * metric - tstr)
            else:
                var km_base = km * plane + row_off
                var wps = wpstar[k]
                var wms = wmstar[k]
                var wpt = wp_t[k]
                var wmt = wm_t[k] * onezero[k]
                for i in range(ni):
                    var qk = q[k_base + i]
                    var qkp1 = q[kp1_base + i]
                    var qkm = q[km_base + i]
                    var qbar = wps * qkp1 + wms * Float64(0.5) * (qk + qkm)
                    qbar = wpt * qbar + wmt * qk
                    var metric = Float64(1.0) + db * s[row_off + i] + dc * sl[row_off + i]
                    fip[k_base + i] = fip[kp1_base + i] + w1 * (
                        t[k_base + i] * exp(-qbar) * metric - tstr
                    )

parallelize(row_work, nworkers)
```

`meta = (nk, nj, ni, tstr, hydrostatic_int)`. `fip` is `(nk+1, nj, ni)`; `q` is `(nk+1, nj, ni)`; `s`, `sl`, `fis0` are `(nj, ni)`.

### 4.2 GPU target (`@compiler.register` + `LayoutTensor`)

Same arithmetic, one thread per `(j, i)`, sequential `k`. Blueprint only:

```mojo
from layout import LayoutTensor
from max.gpu.host import DeviceContext
from std.math import exp
from gem_mojo_kernels.common import RGASD
# thread_idx / block_idx / block_dim: confirm MAX 26.7 GPU kernel import

fn diag_fip_gpu_kernel(
    fip: LayoutTensor[DType.float64, ...],   # (nk+1, nj, ni)
    s: LayoutTensor[DType.float64, ...],     # (nj, ni)
    sl: LayoutTensor[DType.float64, ...],
    t: LayoutTensor[DType.float64, ...],     # (nk, nj, ni)
    q: LayoutTensor[DType.float64, ...],     # (nk+1, nj, ni)
    fis0: LayoutTensor[DType.float64, ...],
    dz_t: LayoutTensor[DType.float64, ...],
    dbdz_t: LayoutTensor[DType.float64, ...],
    dcdz_t: LayoutTensor[DType.float64, ...],
    wpstar: LayoutTensor[DType.float64, ...],
    wmstar: LayoutTensor[DType.float64, ...],
    wp_t: LayoutTensor[DType.float64, ...],
    wm_t: LayoutTensor[DType.float64, ...],
    onezero: LayoutTensor[DType.float64, ...],
    nk: Int, nj: Int, ni: Int, tstr: Float64, hydrostatic: Bool,
):
    var i = Int(block_idx.x * block_dim.x + thread_idx.x)
    var j = Int(block_idx.y * block_dim.y + thread_idx.y)
    if i >= ni or j >= nj:
        return

    fip[nk, j, i] = fis0[j, i]
    var sj = s[j, i]
    var slj = sl[j, i]

    for k_rev in range(nk):
        var k = nk - 1 - k_rev
        var km = k - 1 if k > 0 else 0
        var w1 = RGASD * dz_t[k]
        var metric = Float64(1.0) + dbdz_t[k] * sj + dcdz_t[k] * slj
        if hydrostatic:
            fip[k, j, i] = fip[k + 1, j, i] + w1 * (t[k, j, i] * metric - tstr)
        else:
            var qbar = wpstar[k] * q[k + 1, j, i] + wmstar[k] * Float64(0.5) * (
                q[k, j, i] + q[km, j, i]
            )
            qbar = wp_t[k] * qbar + (wm_t[k] * onezero[k]) * q[k, j, i]
            fip[k, j, i] = fip[k + 1, j, i] + w1 * (
                t[k, j, i] * exp(-qbar) * metric - tstr
            )

@compiler.register("gem_diag_fip_fislp")
struct DiagFipFislp:
    @staticmethod
    def execute(..., ctx: DeviceContext):
        # CPU: keep py_diag_fip_fislp / parallelize
        # GPU: enqueue diag_fip_gpu_kernel, then ctx.synchronize()
        ...
```

Parity gate: `gem_mojo.grid.diag_fip` vs `gem_val.canonical.grid_spec.diag_fip_fislp`, relative $L_2 < 10^{-13}$ in float64. CPU Mojo vs GPU Mojo: $< 10^{-12}$ ([03_validation_and_verification.md](03_validation_and_verification.md)).

`diag_mu_fislp` is pointwise in `(k, j, i)` (no `k` recurrence) and maps to the same 3-D stencil grid as `matvec_p`.

---

## 5. Side-by-side: `matvec_p_periodic`

### 5.1 CPU today (`solver.mojo`)

```mojo
var idx2 = inv_dx * inv_dx
var idy2 = inv_dy * inv_dy
var nworkers = min(_effective_workers(), max(1, nj))

def row_work(jid: Int) {
    imm ap, imm p, imm lz,
    imm nk, imm nj, imm ni, imm nworkers, imm idx2, imm idy2
}:
    var chunk = (nj + nworkers - 1) // nworkers
    var j0 = jid * chunk
    var j1 = min(j0 + chunk, nj)
    for j in range(j0, j1):
        var jm = nj - 1 if j == 0 else j - 1
        var jp = 0 if j == nj - 1 else j + 1
        for i in range(ni):
            var im = ni - 1 if i == 0 else i - 1
            var ip = 0 if i == ni - 1 else i + 1
            for k in range(nk):
                var pc = p[_idx3(k, j, i, nj, ni)]
                var lap_x = (
                    p[_idx3(k, j, ip, nj, ni)]
                    - Float64(2.0) * pc
                    + p[_idx3(k, j, im, nj, ni)]
                ) * idx2
                var lap_y = (
                    p[_idx3(k, jp, i, nj, ni)]
                    - Float64(2.0) * pc
                    + p[_idx3(k, jm, i, nj, ni)]
                ) * idy2
                var lz_p = Float64(0.0)
                var lz_row = k * nk
                for m in range(nk):
                    lz_p += lz[lz_row + m] * p[_idx3(m, j, i, nj, ni)]
                ap[_idx3(k, j, i, nj, ni)] = lap_x + lap_y + lz_p

parallelize(row_work, nworkers)
```

`meta = (nk, nj, ni, inv_dx, inv_dy)`. Python: `gem_mojo.solver.matvec_p(p, vops_or_lz, inv_dx, inv_dy)`.

### 5.2 GPU target

```mojo
from layout import LayoutTensor
from max.gpu.host import DeviceContext
# thread_idx / block_idx / block_dim: confirm MAX 26.7 GPU kernel import

fn matvec_p_gpu_kernel(
    ap: LayoutTensor[DType.float64, ...],  # (nk, nj, ni)
    p: LayoutTensor[DType.float64, ...],
    lz: LayoutTensor[DType.float64, ...],  # (nk, nk)
    nk: Int, nj: Int, ni: Int,
    idx2: Float64, idy2: Float64,
):
    var i = Int(block_idx.x * block_dim.x + thread_idx.x)
    var j = Int(block_idx.y * block_dim.y + thread_idx.y)
    var k = Int(block_idx.z * block_dim.z + thread_idx.z)
    if i >= ni or j >= nj or k >= nk:
        return

    var im = ni - 1 if i == 0 else i - 1
    var ip = 0 if i == ni - 1 else i + 1
    var jm = nj - 1 if j == 0 else j - 1
    var jp = 0 if j == nj - 1 else j + 1

    var pc = p[k, j, i]
    var lap_x = (p[k, j, ip] - Float64(2.0) * pc + p[k, j, im]) * idx2
    var lap_y = (p[k, jp, i] - Float64(2.0) * pc + p[k, jm, i]) * idy2
    var lz_p = Float64(0.0)
    for m in range(nk):
        lz_p += lz[k, m] * p[m, j, i]
    ap[k, j, i] = lap_x + lap_y + lz_p

@compiler.register("gem_matvec_p_periodic")
struct MatvecPPeriodic:
    @staticmethod
    def execute(..., ctx: DeviceContext):
        # CPU: py_matvec_p_periodic
        # GPU: launch matvec_p_gpu_kernel with block (32, 4, 1)
        ...
```

Shared-memory tile (optional second pass): load a `(TILE_J+2) x (TILE_I+2)` halo of one `k` plane, apply the 5-point Laplacian from shared memory, then add the `L_z` GEMV. Keep the GEMV in float64. For operational `nk ~ 80` the dense GEMV is $O(N_k)$ per point and remains bandwidth-friendly because `p[m, j, i]` for fixed `(j, i)` walks the contiguous-`i` layout with stride `nj*ni`.

Parity gate: `gem_val.evaluate_stage(StageName.SOL.value)` against `apply_helmholtz_operator_periodic`, relative $L_2 < 10^{-13}$.

`matvec_hlt_15pt_periodic` uses the same `(k, j, i)` launch with 15 coefficients packed as `(nk, nj, ni, 15)` (`fislh.py` neighbour order).

---

## 6. Remaining kernels — GPU mapping notes

| Kernel | GPU strategy |
| :--- | :--- |
| `diag_mu_fislp` | Pointwise 3-D; float64 `exp` |
| `fislp_rhs` / `nli` | 3-D stencil; keep float64 accumulators |
| `fislp_pre` | Mix of horizontal divergence and vertical operators; float64 |
| `fislp_bac` | 2-D `(j, i)` launch; downward `q` recurrence in registers |
| `thomas_batch_y` | One thread per `(k, i)`; sequential `j`; cyclic Sherman–Morrison as in CPU |
| `tricubic_*` / `adz_*` | 3-D over arrival `(k, j, i)`; $4\times 4\times 4$ gather; reuse GEM `adz_search_m` $O(1)$ vertical lookup |
| `hzd_del2n` | Repeated 5-point Laplacian; fuse or ping-pong device buffers |
| `vspng_apply` | Top `vspng_nk` levels only |
| `yyg_*` | Gather with precomputed cubic weights; vector path applies $2\times 2$ rotation |
| `fislh_vertical_metrics` | 3-D; periodic `i`/`j` rolls as in the NumPy path |
| Grid metrics (`build_*`) | Cheap; may stay on CPU and upload once |

Single-GPU Helmholtz options ([02 §3](02_sticking_points_and_gpu_architecture.md)):

1. Keep `ITERATIVE_3D` FGMRES; GPU `matvec_p` / `matvec_hlt`; tiled Block-Jacobi or vertical-line preconditioner.
2. Separable FISL-P fast path: vertical eigen-projection + 2-D FFT / Thomas (`solve_helmholtz_direct`) with no MPI transpose.

Arnoldi dots need deterministic float64 device reductions.

---

## 7. FP64 vs mixed-precision FGMRES

GEM stores many prognostic arrays as Fortran `real` (`float32`) but runs metrics, SL trajectories, stencil accumulators, `diag_fip`, and the entire elliptic solver in `float64`. The Helmholtz condition number is $\sim 10^4$–$10^6$ because of the $\Delta x / \Delta z$ aspect ratio.

GPU rules for this rewrite:

| Stage | Device dtype | Notes |
| :--- | :--- | :--- |
| State storage | `float32` or `float64` | Parameterize later; current kernels are float64 throughout |
| `diag_fip`, `diag_mu`, RHS, PRE, NLI, BAC, ADZ trajectories | accumulate `float64` | Same as CPU contract |
| `matvec_p`, `matvec_hlt`, FGMRES outer Krylov | `float64` | Required for residual $< 10^{-10}$ |
| Inner preconditioner (`pre_jacobi_hlt` / Jacobi) | `float32` allowed | FGMRES is *Flexible*; mixed-precision inner solves are valid |
| `psadj`, Bermejo–Conde | `float64` tree reduce | Target CPU/GPU match $< 10^{-13}$ |

Hardware: consumer GPUs often have 1/32–1/64 FP64 throughput; A100/H100-class parts have 1/2. On small and medium grids the solver is typically bandwidth-bound, so full FP64 on datacenter GPUs is the first milestone. Mixed-precision FGMRES (FP64 outer + FP32 inner preconditioner) is the consumer-GPU fallback.

Do **not** run `diag_fip` hydrostatic integration or FGMRES orthogonalization in pure `float32`.

---

## 8. Profiling checklist

Use this list when the first GPU kernels land. CPU microbenchmarks today: `pixi run bench` (`scripts/bench_phase1.py`) and `pixi run bench-adz`.

1. **Correctness before speed.** Gate each GPU kernel with `gem_val.evaluate_stage` against the canonical NumPy oracle and against the CPU Mojo kernel (`float64` $L_2 < 10^{-12}$).
2. **Layout.** Confirm C-contiguous `(nk, nj, ni)` on host and device; reject transposed inputs.
3. **Occupancy.** For `diag_fip`, measure registers per thread (recurrence + `exp`). Drop block size if occupancy collapses.
4. **Coalescing.** Nsight / `rocprof`: global load efficiency along `i` should stay high at every `k`.
5. **Launch overhead.** FGMRES issues one matvec + dots per Arnoldi step. Fuse dots or use a graph capture once the math is stable.
6. **Host ↔ device copies.** Keep `Workspace` buffers resident across the timestep; copy only I/O boundaries.
7. **Reductions.** Compare `psadj` mass on CPU vs GPU to $< 10^{-14}$ relative drift.
8. **Precision ablation.** Record FGMRES iteration count for FP64 vs mixed-precision; require $\pm 1$ iteration versus Fortran `Sol_eps` practice.
9. **Scaling.** Report ms and Mcells/s for `{small, medium}` grids at 1 GPU; compare to CPU `OMP_NUM_THREADS` scaling.
10. **PBS.** Start from `validation/hpc/run_validation.pbs`; enable the commented `ngpus=1` line only after GPU kernels pass the parity gate.

Chrome-trace / `gtmg`-style stage timers are the Batch 3 Agent I workstream. Full thread-scaling scoreboards are Agent J. This GPU guide stays independent of those files.

---

## 9. Implementation order

1. Device copies of `(nk, nj, ni)` float64 buffers + `DeviceContext` smoke test (`has_accelerator()`).
2. `diag_fip` GPU kernel (2-D launch, sequential `k`) — simplest scientific recurrence.
3. `matvec_p_periodic` GPU kernel — unlocks GPU FGMRES.
4. `diag_mu`, `fislp_rhs`, HZD 5-point — same 3-D map.
5. `bac` and `thomas_batch_y` — sequential vertical / `j` recurrences.
6. SL tricubic gather and Yin-Yang pilots.
7. Register MAX custom ops; keep CPU `py_*` bindings as the fallback `target`.

Do not edit `gem_mojo_kernels/__init__.mojo` until a dedicated wiring step registers the new GPU symbols.

---

## 10. Source mismatches to keep visible

These differences are already in the tree; GPU work must follow the live kernels:

1. **`LayoutTensor` vs `TileTensor`.** Docs/playbook say `LayoutTensor`. Local MAX 26.7 kernels use `TileTensor` + `row_major`. Confirm at compile time.
2. **`@compiler.register`.** Required by the Batch 3 playbook; absent from current sources.
3. **`matvec_p` domain.** Roadmap: haloed `(Nk, Nj+2, Ni+2)`. Live kernel: periodic `(nk, nj, ni)`.
4. **`L_z` application.** Live `matvec_p` is a dense `(nk, nk)` GEMV, matching `solver.py` / the canonical oracle.
5. **`from_numpy_array`.** CPU path flattens ND arrays; GPU `LayoutTensor` views should keep ND shapes and the same linear index `_idx3`.
6. **HPC compile pending.** `mojo12_preflight_audit.md` records that `pixi run build-mojo-ext && pixi run test` was not run on the Windows audit host.
