# Mojo 1.2 / MAX 26.7 Pre-Flight Audit

Agent E static audit of `gem_mojo/src/gem_mojo_kernels/{common,grid_metrics,diagnostics,advection,solver,fislp,diffusion,yinyang}.mojo`.

References: Mojo 1.1 removed `alias` and the `InlineArray` alias; Mojo 1.2 `from_numpy_array` borrows a **1-D** C-contiguous buffer as `Span`; local verified kernels in `external/genphysx` and `external/aether` use `comptime`, `from std.math import min, max`, `{imm ...}` captures, and local `var` rebinding before `from_numpy_array`.

Windows host: Mojo/MAX is `linux-64`. This audit is source-level only. `pixi run build-mojo-ext && pixi run test` was **not** run.

## Issues found and fixed

| File | Issue | Fix |
| :--- | :--- | :--- |
| `common.mojo` | `alias` constants (keyword removed in Mojo 1.1) | `comptime EARTH_RADIUS/OMEGA/GRAV/RGASD/CPD/CAPPA/PREF` |
| `common.mojo` | `min`/`max` used without import | `from std.math import max, min` |
| `common.mojo` | no 1-D helper for `from_numpy_array` | added `_flat_numpy(arr)` → `arr.reshape(-1)` |
| `grid_metrics.mojo` | missing `min`/`max` imports; ND buffers passed to 1-D `from_numpy_array` | import `max, min`; rebind via `_flat_numpy` |
| `diagnostics.mojo` | missing `min`/`max`; ND `(nk,nj,ni)` / `(nj,ni)` buffers | import `max, min`; `_flat_numpy` rebind |
| `advection.mojo` | `InlineArray` removed in Mojo 1.1; fill ctor `InlineArray[...](0.0)` invalid for `Array`; missing `min`/`max`; ND buffers | `from std.collections import Array`; `Array[Float64, 4]`; fill via `fill=`; `_flat_numpy` |
| `solver.mojo` | missing `min`/`max`; 3-D / `(nk,nk)` buffers | import `max, min`; `_flat_numpy` |
| `fislp.mojo` | missing `min`/`max`; ND state/RHS buffers | import `max, min`; `_flat_numpy` |
| `diffusion.mojo` | missing `min`/`max`; ND field/geom buffers | import `max, min`; `_flat_numpy` |
| `yinyang.mojo` | `NDArray` type; `InlineArray`; missing `min`/`max`; 4-D field and `(n_pts, 4)` weights | `Span[Float64, origin]` + `Array`; `_flat_numpy` (C-order flatten keeps `p*4` weight indexing) |

Already conforming before this pass (left unchanged except the items above):

- Imports: `from std.python import PythonObject`, `from std.python.numpy import from_numpy_array`, `from max.algorithm import parallelize`
- Local `var *_o = ...` rebind before `from_numpy_array[DType.float64|int32](...)`
- `parallelize` closures use `def work(...) {imm ...}:`
- Worker caps via `_effective_workers()`
- Scalar unpack: `Int(py=meta[i])`, `Float64(py=meta[i])`

## Python caller ↔ `py_*` alignment (read-only)

All live kernel call sites match Mojo arity and required `meta` length:

| Kernel | Mojo args | `meta` read | Caller |
| :--- | ---: | ---: | :--- |
| `py_build_horizontal_metrics` | 14 | 9 | `grid.py` |
| `py_build_vertical_grid_fislp` | 29 | 5 | `grid.py` |
| `py_diag_fip_fislp` | 15 | 5 | `grid.py` |
| `py_diag_mu_fislp` | 12 | 3 | `grid.py` |
| `py_tricubic_batched_3d` | 7 | 6 | `advection.py` |
| `py_tricubic_mono_3d` | 10 | 5 | `advection.py` |
| `py_adz_traject` | 12 | 19 | `advection.py` |
| `py_adz_interp_traj_uv` | 10 | 7 | `advection.py` |
| `py_matvec_p_periodic` | 4 | 5 | `solver.py` |
| `py_thomas_batch_y` | 10 | 4 | `solver.py` |
| `py_fislp_rhs` | 31 | 10 | `fislp.py` |
| `py_fislp_pre` | 19 | 14 | `fislp.py` |
| `py_fislp_nli` | 36 | 12 | `fislp.py` (`meta` tuple length 13) |
| `py_fislp_bac` | 34 | 15 | `fislp.py` |
| `py_hzd_del2_periodic` | 4 | 3 | `diffusion.py` |
| `py_hzd_del2n_periodic` | 6 | 5 | `diffusion.py` |
| `py_vspng_apply` | 6 | 6 | `diffusion.py` |
| `py_yyg_exchange_scalar` | 10 | 4 | `yinyang.py` |
| `py_yyg_exchange_vector_uv` | 15 | 4 | `yinyang.py` |
| `py_yyg_blend_scalar` | 11 | 4 | `yinyang.py` |

Python callers pass N-D C-contiguous arrays. Flattening is done on the Mojo side so Batch 1 `.py` files stay untouched. C-order `reshape(-1)` preserves the linear indexing already used by the kernels.

## Remaining issues (not fixed here)

1. **`py_fislp_nli` `meta[12]` (`hydrostatic_int`)** is documented and supplied by `fislp.py`, but the kernel never reads it. Arity is valid; hydrostatic NLI behaviour is not switched on the Mojo path.
2. **`py_trilinear_vec3_3d`** is registered in `__init__.mojo` and has a complete 10-arg / 5-meta signature, but no Batch 1 Python caller invokes it (`advection.py` uses trajectory + tricubic entry points only).
3. **`_flat_numpy` requires C-contiguous inputs.** Non-contiguous outputs would reshape to a copy and lose in-place writes. Current callers allocate or `ascontiguousarray` their buffers.
4. **HPC compile/test pending.** Confirm on Linux: `cd gem_mojo && pixi run build-mojo-ext && pixi run test`.

## Out of scope

Did not edit `__init__.mojo`, `fislh.mojo`, any `.py` file, tests, or playbooks. Did not commit.
