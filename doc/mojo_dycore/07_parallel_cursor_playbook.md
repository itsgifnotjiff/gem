# 07 — Parallel Cursor Agent Playbook (Zero-Conflict Workstreams)

Phases 0, 1, and 2 are complete on branch `mojo-formalization-validation`. The next four chunks have **completely disjoint file ownership**, so you can launch **up to 4 Cursor agents in parallel** (using Cursor Worktrees / Background Agents / parallel Composer tabs) and merge them cleanly with minimal `__init__.mojo` / `__init__.py` integration!

---

## Parallel Ownership Matrix

| Agent | Roadmap Chunk | Exclusive Mojo File | Exclusive Python File | Exclusive Test File | Oracle / Reference |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Agent A** | **Phase 3** (3D Helmholtz Solver: `matvec_p`, `sol_direct`, `sol_fgmres` + `pre_jacobi`) | `gem_mojo/src/gem_mojo_kernels/solver.mojo` | `gem_mojo/src/gem_mojo/solver.py` | `gem_mojo/tests/test_phase3_solver.py` | `fislp_step.py :: solve_helmholtz_direct_periodic`, `sol_fgmres.F90`, `pre_jacobi_hlt.F90` |
| **Agent B** | **Phase 4.1–4.3** (`FISL-P` Core: `fislp_rhs`, `pre`, `nli`, `bac`, `tstpdyn`) | `gem_mojo/src/gem_mojo_kernels/fislp.mojo` | `gem_mojo/src/gem_mojo/fislp.py` | `gem_mojo/tests/test_phase4_fislp.py` | `05_fislp_discrete_spec.md`, `fislp_step.py`, `fislp_rhs.F90`, `pre.F90`, `nli.F90`, `bac.F90` |
| **Agent C** | **Phase 4.4** (Horizontal Diffusion $\nabla^{2n}$ & Vertical Sponge `HZD`) | `gem_mojo/src/gem_mojo_kernels/diffusion.mojo` | `gem_mojo/src/gem_mojo/diffusion.py` | `gem_mojo/tests/test_phase4_hzd.py` | `hzd_main.F90`, `hzd_exp.F90`, `hzd_exp5p.F90`, `vspng_set.F90` |
| **Agent D** | **Phase 5.1** (Yin-Yang Pilot Cubic Exchange & $2\times 2$ Wind Rotation `YYG`) | `gem_mojo/src/gem_mojo_kernels/yinyang.mojo` | `gem_mojo/src/gem_mojo/yinyang.py` | `gem_mojo/tests/test_phase5_yinyang.py` | `yyg_initstencils.F90`, `yyg_int_xch_scal.F90`, `yyg_xchng_vec_uv2uv.F90`, `external/aether/src/aether/grids/{u.py,yymask.py}` |

> **Merge Hygiene Rule:** Ask each parallel agent to **only** create its 3 assigned files (plus optionally append its registrations at the bottom of `gem_mojo_kernels/__init__.mojo` and `gem_mojo/__init__.py` as a final 3-line edit, which merges trivially).

---

## Copy-Pasteable Prompts for Parallel Cursor Agents

### Prompt for Agent A — Phase 3: 3D Elliptic Helmholtz Solver (`SOL`)
```text
Read AGENTS.md, doc/mojo_dycore/05_fislp_discrete_spec.md (Stage 5), and src/gemdyn/src/base/{matvec_p.F90,sol_direct.F90,sol_fgmres.F90,pre_jacobi_hlt.F90}.
Implement Phase 3 (Chunks 3.1, 3.2, 3.3) exclusively in:
1. gem_mojo/src/gem_mojo_kernels/solver.mojo (Mojo 1.2 / MAX 26.7 syntax matching diagnostics.mojo & advection.mojo):
   - py_matvec_p_periodic: fused 7-point 3D Helmholtz stencil (nabla_H^2 + L_z) P in float64.
   - py_thomas_batch_y: batched tridiagonal Thomas solver parallelized over (k, i).
2. gem_mojo/src/gem_mojo/solver.py:
   - matvec_p(), solve_helmholtz_direct() (vertical eigenmode GEMM + 2D FFT/Thomas), and solve_helmholtz_fgmres() (float64 Flexible GMRES accepting any matvec callable + optional preconditioner).
3. gem_mojo/tests/test_phase3_solver.py:
   - Gate via gem_val.evaluate_stage(StageName.SOL.value) against validation/gem_val/canonical/fislp_step.py :: apply_helmholtz_operator_periodic & solve_helmholtz_direct_periodic (< 1e-12 residual for direct, < 1e-10 for FGMRES).
Register the new functions in gem_mojo_kernels/__init__.mojo and gem_mojo/__init__.py. Do not modify any other files.
```

### Prompt for Agent B — Phase 4.1–4.3: `FISL-P` Core Kernels (`RHS`, `PRE`, `NLI`, `BAC`)
```text
Read AGENTS.md, doc/mojo_dycore/05_fislp_discrete_spec.md, validation/gem_val/canonical/fislp_step.py, and src/gemdyn/src/base/{fislp_rhs.F90,pre.F90,nli.F90,bac.F90}.
Implement Phase 4.1–4.3 exclusively in:
1. gem_mojo/src/gem_mojo_kernels/fislp.mojo (Mojo 1.2 / MAX 26.7 syntax matching diagnostics.mojo):
   - py_fislp_rhs, py_fislp_pre, py_fislp_nli, py_fislp_bac (all float64 internal accumulation, parallelized over j or (k, j), respecting _effective_workers()).
2. gem_mojo/src/gem_mojo/fislp.py:
   - Python wrappers fislp_rhs(), fislp_pre(), fislp_nli(), fislp_bac(), and fislp_tstpdyn() (accepting a pluggable helmholtz_solver callable so Phase 3 plugs in cleanly).
3. gem_mojo/tests/test_phase4_fislp.py:
   - Gate every stage via gem_val.evaluate_stage() against validation/gem_val/canonical/fislp_step.py (< 1e-12 L2), plus isothermal rest-state invariance (< 1e-13) and 5-step 2D non-hydrostatic warm-bubble buoyant ascent & symmetry.
Register the new functions in gem_mojo_kernels/__init__.mojo and gem_mojo/__init__.py. Do not modify any other files.
```

### Prompt for Agent C — Phase 4.4: Horizontal Diffusion & Vertical Sponge (`HZD`)
```text
Read AGENTS.md and src/gemdyn/src/base/{hzd_main.F90,hzd_exp.F90,hzd_exp5p.F90,vspng_set.F90}.
Implement Phase 4.4 exclusively in:
1. gem_mojo/src/gem_mojo_kernels/diffusion.mojo (Mojo 1.2 / MAX 26.7 syntax matching advection.mojo):
   - py_hzd_del2_periodic: explicit 5-point spherical/Cartesian Laplacian step in float64.
   - py_hzd_del2n_periodic: iterated nabla^(2n) background diffusion (del^2, del^4, del^6) with damping coefficient Hzd_lnr.
   - py_vspng_apply: top-of-model vertical sponge over top Vspng_nk levels.
2. gem_mojo/src/gem_mojo/diffusion.py:
   - Python wrappers apply_horizontal_diffusion() and apply_vertical_sponge().
3. gem_mojo/tests/test_phase4_hzd.py:
   - Verify exact damping factor (1 - c * k^(2n)) on single Fourier modes, conservation of global mean (< 1e-14), and zero effect below Vspng_nk for vertical sponge.
Register the new functions in gem_mojo_kernels/__init__.mojo and gem_mojo/__init__.py. Do not modify any other files.
```

### Prompt for Agent D — Phase 5.1: Yin-Yang Pilot Exchange & Wind Rotation (`YYG`)
```text
Read AGENTS.md, doc/mojo_dycore/02_sticking_points_and_gpu_architecture.md (Section 6), src/gemdyn/src/base/{yyg_initstencils.F90,yyg_int_xch_scal.F90,yyg_xchng_vec_uv2uv.F90,yyg_blend.F90}, and external/aether/src/aether/grids/{u.py,yymask.py,_rotated.py}.
Implement Phase 5.1 exclusively in:
1. gem_mojo/src/gem_mojo_kernels/yinyang.mojo (Mojo 1.2 / MAX 26.7 syntax matching advection.mojo):
   - py_yyg_exchange_scalar: single-launch gather-scatter bicubic Lagrange pilot exchange on batched (2, nk, nj, ni) Yin-Yang tensors using precomputed static stencil indices & weights.
   - py_yyg_exchange_vector_uv: bicubic pilot exchange + 2x2 local tangent-frame rotation matrix for (u, v) winds.
2. gem_mojo/src/gem_mojo/yinyang.py:
   - YinYangStencils dataclass + build_yinyang_stencils() (reusing rotated-sphere math from aether), yyg_exchange_scalar(), yyg_exchange_vector_uv(), and yyg_blend().
3. gem_mojo/tests/test_phase5_yinyang.py:
   - Verify O(dx^4) accuracy on smooth spherical harmonics (scalars) and solid-body rotation winds (vectors) across the Yin-Yang boundary, plus exact energy/norm preservation under 2x2 vector rotation.
Register the new functions in gem_mojo_kernels/__init__.mojo and gem_mojo/__init__.py. Do not modify any other files.
```
