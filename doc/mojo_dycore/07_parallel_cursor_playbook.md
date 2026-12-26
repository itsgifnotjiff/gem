# 07 — Parallel Cursor Agent Playbook (100% Conflict-Free Workstreams)

Phases 0, 1, and 2 are complete on branch `mojo-formalization-validation`. The next four chunks have **strictly disjoint file ownership** — none of the four parallel agents touch `gem_mojo/src/gem_mojo_kernels/__init__.mojo` or `gem_mojo/src/gem_mojo/__init__.py` — so you can launch all 4 Cursor agents simultaneously with **zero merge conflicts**, then run the 1-minute Post-Merge Integration prompt once all 4 branches merge.

---

## Parallel Ownership Matrix

| Agent | Roadmap Chunk | Exclusive Mojo File | Exclusive Python File | Exclusive Test File | Validation Gate |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Agent A** | **Phase 3** (3D Helmholtz Solver: `matvec_p`, `sol_direct`, `sol_fgmres` + `pre_jacobi`) | `gem_mojo/src/gem_mojo_kernels/solver.mojo` | `gem_mojo/src/gem_mojo/solver.py` | `gem_mojo/tests/test_phase3_solver.py` | `gem_val.evaluate_stage(StageName.SOL.value)` |
| **Agent B** | **Phase 4.1–4.3** (`FISL-P` Core: `fislp_rhs`, `pre`, `nli`, `bac`, `tstpdyn`) | `gem_mojo/src/gem_mojo_kernels/fislp.mojo` | `gem_mojo/src/gem_mojo/fislp.py` | `gem_mojo/tests/test_phase4_fislp.py` | `gem_val.evaluate_stage` (`RHS`, `PRE`, `NLI`, `BAC`) |
| **Agent C** | **Phase 4.4** (Horizontal Diffusion $\nabla^{2n}$ & Vertical Sponge `HZD`) | `gem_mojo/src/gem_mojo_kernels/diffusion.mojo` | `gem_mojo/src/gem_mojo/diffusion.py` | `gem_mojo/tests/test_phase4_hzd.py` | `gem_val.evaluate_stage(StageName.HZD.value)` |
| **Agent D** | **Phase 5.1** (Yin-Yang Pilot Cubic Exchange & $2\times 2$ Wind Rotation `YYG`) | `gem_mojo/src/gem_mojo_kernels/yinyang.mojo` | `gem_mojo/src/gem_mojo/yinyang.py` | `gem_mojo/tests/test_phase5_yinyang.py` | `gem_val.evaluate_stage(StageName.YYG.value)` |

> **Strict Zero-Conflict Rule:** Agents A–D must **ONLY** create their 3 assigned files. **Do NOT edit** `gem_mojo/src/gem_mojo_kernels/__init__.mojo` or `gem_mojo/src/gem_mojo/__init__.py` during parallel runs. In tests, import directly from your own module (e.g., `from gem_mojo.solver import ...`), not from top-level `gem_mojo`.
> **Platform Note:** `gem_mojo` targets `linux-64` (Modular MAX/Mojo on HPC). On Windows, author and statically check code/tests; run `cd gem_mojo && pixi run build-mojo-ext && pixi run test` on your Linux HPC compute node after merging.

---

## Step 1: Copy-Pasteable Prompts for 4 Parallel Cursor Agents

### Prompt for Agent A — Phase 3: 3D Elliptic Helmholtz Solver (`SOL`)
```text
Read AGENTS.md, doc/mojo_dycore/05_fislp_discrete_spec.md (Stage 5), and src/gemdyn/src/base/{matvec_p.F90,sol_direct.F90,sol_fgmres.F90,pre_jacobi_hlt.F90}.
Implement Phase 3 (Chunks 3.1, 3.2, 3.3) by creating ONLY these 3 files:
1. gem_mojo/src/gem_mojo_kernels/solver.mojo (Mojo 1.2 / MAX 26.7 syntax matching gem_mojo/src/gem_mojo_kernels/diagnostics.mojo & advection.mojo):
   - py_matvec_p_periodic: fused 7-point 3D Helmholtz stencil (nabla_H^2 + L_z) P in float64.
   - py_thomas_batch_y: batched tridiagonal Thomas solver parallelized over (k, i).
2. gem_mojo/src/gem_mojo/solver.py:
   - matvec_p(), solve_helmholtz_direct() (vertical eigenmode GEMM + 2D FFT/Thomas), and solve_helmholtz_fgmres() (float64 Flexible GMRES accepting any matvec callable + optional preconditioner).
3. gem_mojo/tests/test_phase3_solver.py:
   - Import directly from `gem_mojo.solver` and gate via gem_val.evaluate_stage(StageName.SOL.value, ...) against validation/gem_val/canonical/fislp_step.py :: apply_helmholtz_operator_periodic & solve_helmholtz_direct_periodic (< 1e-12 residual for direct, < 1e-10 for FGMRES).
Do NOT modify gem_mojo/src/gem_mojo_kernels/__init__.mojo, gem_mojo/src/gem_mojo/__init__.py, or any other existing file (registration happens in Step 2 after parallel merge).
```

### Prompt for Agent B — Phase 4.1–4.3: `FISL-P` Core Kernels (`RHS`, `PRE`, `NLI`, `BAC`)
```text
Read AGENTS.md, doc/mojo_dycore/05_fislp_discrete_spec.md, validation/gem_val/canonical/fislp_step.py, and src/gemdyn/src/base/{fislp_rhs.F90,pre.F90,nli.F90,bac.F90}.
Implement Phase 4.1–4.3 by creating ONLY these 3 files:
1. gem_mojo/src/gem_mojo_kernels/fislp.mojo (Mojo 1.2 / MAX 26.7 syntax matching gem_mojo/src/gem_mojo_kernels/diagnostics.mojo):
   - py_fislp_rhs, py_fislp_pre, py_fislp_nli, py_fislp_bac (all float64 internal accumulation, parallelized over j or (k, j), respecting _effective_workers()).
2. gem_mojo/src/gem_mojo/fislp.py:
   - Python wrappers fislp_rhs(), fislp_pre(), fislp_nli(), fislp_bac(), and fislp_tstpdyn() (accepting a pluggable helmholtz_solver callable so Phase 3 plugs in cleanly).
3. gem_mojo/tests/test_phase4_fislp.py:
   - Import directly from `gem_mojo.fislp`.
   - Gate each stage separately via `gem_val.evaluate_stage(StageName.RHS.value, ...)`, `StageName.PRE.value`, `StageName.NLI.value`, and `StageName.BAC.value` against `validation/gem_val/canonical/fislp_step.py` (< 1e-12 L2).
   - For the isothermal rest-state invariance (< 1e-13) and 5-step 2D non-hydrostatic warm-bubble tests, pass `validation/gem_val/canonical/fislp_step.py :: solve_helmholtz_direct_periodic` as the `helmholtz_solver` callable so this branch is 100% independent of Agent A.
Do NOT modify gem_mojo/src/gem_mojo_kernels/__init__.mojo, gem_mojo/src/gem_mojo/__init__.py, or any other existing file (registration happens in Step 2 after parallel merge).
```

### Prompt for Agent C — Phase 4.4: Horizontal Diffusion & Vertical Sponge (`HZD`)
```text
Read AGENTS.md and src/gemdyn/src/base/{hzd_main.F90,hzd_exp.F90,hzd_exp5p.F90,vspng_set.F90}.
Implement Phase 4.4 by creating ONLY these 3 files:
1. gem_mojo/src/gem_mojo_kernels/diffusion.mojo (Mojo 1.2 / MAX 26.7 syntax matching gem_mojo/src/gem_mojo_kernels/advection.mojo):
   - py_hzd_del2_periodic: explicit 5-point spherical/Cartesian Laplacian step in float64.
   - py_hzd_del2n_periodic: iterated nabla^(2n) background diffusion (del^2, del^4, del^6) with damping coefficient Hzd_lnr.
   - py_vspng_apply: top-of-model vertical sponge over top Vspng_nk levels.
2. gem_mojo/src/gem_mojo/diffusion.py:
   - Python wrappers apply_horizontal_diffusion() and apply_vertical_sponge().
3. gem_mojo/tests/test_phase4_hzd.py:
   - Import directly from `gem_mojo.diffusion` and gate via gem_val.evaluate_stage(StageName.HZD.value, ...) (which enforces L2 < 1e-12 and Lmass_rel < 1e-14) against analytical Fourier mode damping (1 - c * k^(2n)), and verify zero effect below Vspng_nk for vertical sponge.
Do NOT modify gem_mojo/src/gem_mojo_kernels/__init__.mojo, gem_mojo/src/gem_mojo/__init__.py, or any other existing file (registration happens in Step 2 after parallel merge).
```

### Prompt for Agent D — Phase 5.1: Yin-Yang Pilot Exchange & Wind Rotation (`YYG`)
```text
Read AGENTS.md, doc/mojo_dycore/02_sticking_points_and_gpu_architecture.md (Section 6), src/gemdyn/src/base/{yyg_initstencils.F90,yyg_int_xch_scal.F90,yyg_xchng_vec_uv2uv.F90,yyg_blend.F90}, and external/aether/src/aether/grids/{u.py,yymask.py,_rotated.py}.
Implement Phase 5.1 by creating ONLY these 3 files:
1. gem_mojo/src/gem_mojo_kernels/yinyang.mojo (Mojo 1.2 / MAX 26.7 syntax matching gem_mojo/src/gem_mojo_kernels/advection.mojo):
   - py_yyg_exchange_scalar: single-launch gather-scatter bicubic Lagrange pilot exchange on batched (2, nk, nj, ni) Yin-Yang tensors using precomputed static stencil indices & weights.
   - py_yyg_exchange_vector_uv: bicubic pilot exchange + 2x2 local tangent-frame rotation matrix for (u, v) winds.
2. gem_mojo/src/gem_mojo/yinyang.py:
   - YinYangStencils dataclass + build_yinyang_stencils() (reusing rotated-sphere math from aether), yyg_exchange_scalar(), yyg_exchange_vector_uv(), and yyg_blend().
3. gem_mojo/tests/test_phase5_yinyang.py:
   - Import directly from `gem_mojo.yinyang` and gate via gem_val.evaluate_stage(StageName.YYG.value, ...) against analytical spherical harmonics (scalars) and solid-body rotation winds (vectors) across the Yin-Yang boundary, plus exact vector norm preservation under 2x2 rotation.
Do NOT modify gem_mojo/src/gem_mojo_kernels/__init__.mojo, gem_mojo/src/gem_mojo/__init__.py, or any other existing file (registration happens in Step 2 after parallel merge).
```

---

## Step 2: Post-Merge Integration Prompt (Run Once After Merging Agents A–D)
```text
Register all newly added Phase 3–5 Mojo functions from gem_mojo/src/gem_mojo_kernels/{solver,fislp,diffusion,yinyang}.mojo in gem_mojo/src/gem_mojo_kernels/__init__.mojo, and export their Python APIs from gem_mojo/src/gem_mojo/{solver,fislp,diffusion,yinyang}.py in gem_mojo/src/gem_mojo/__init__.py. Verify all imports, function names, and signatures match cleanly.
```
