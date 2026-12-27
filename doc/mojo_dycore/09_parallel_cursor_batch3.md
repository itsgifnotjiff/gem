# 09 — Parallel Cursor Agent Playbook: Batch 3 (Profiling, HPC Bench, GEM-MACH 3.2 & Colleague Docs)

Batch 2 (`f76c271b`) integrated all 23 Mojo 1.2 kernels, `dynstep()`/`psadj`, `FISL-H`, `io_bridge`, and `physics_bus`.

Batch 3 defines **4 strictly conflict-free parallel Cursor agents (Agents I, J, K, L)** focused on **observability/profiling, HPC scaling benchmarks, Phase 7.2 GEM-MACH 3.2 column operators, and colleague-facing documentation + MAX GPU custom-op blueprints**.

---

## Batch 3 Parallel Ownership Matrix

| Agent | Workstream | Exclusive Files Created | Shared Files Touched? |
| :--- | :--- | :--- | :--- |
| **Agent I** | **Structured Profiling, `gtmg`/`blocstat` Telemetry & Chrome Trace Export** | `gem_mojo/src/gem_mojo/profiling.py`, `gem_mojo/tests/test_profiling.py` | **No** |
| **Agent J** | **HPC PBS Pro Orchestration & Full Thread-Scaling Benchmark Suite** | `gem_mojo/hpc/run_hpc_full.pbs`, `gem_mojo/scripts/bench_full_suite.py`, `gem_mojo/tests/test_bench_smoke.py` | **No** |
| **Agent K** | **Phase 7.2: `GEM-MACH 3.2` Column Chemistry, 2-Bin Aerosol & Implicit Vertical Chem Diffusion** | `gem_mojo/src/gem_mojo/mach_column.py`, `gem_mojo/tests/test_phase7_mach.py` | **No** |
| **Agent L** | **Colleague Onboarding Guide, API Reference & MAX GPU Custom-Op Migration Blueprint** | `doc/mojo_dycore/10_colleague_onboarding_guide.md`, `doc/mojo_dycore/11_max_gpu_migration_guide.md`, `gem_mojo/docs/quickstart.md` | **No** |

> **Strict Zero-Conflict Rule:** Agents I–L must **ONLY** create their assigned files, import directly from sibling modules (never edit `gem_mojo/src/gem_mojo/__init__.py` or `gem_mojo/src/gem_mojo_kernels/__init__.mojo`), and **MUST NOT run `git commit`, `git checkout`, or `git stash`**.

---

## Step 1: Copy-Pasteable Prompts for 4 Parallel Cursor Agents

### Prompt for Agent I — Structured Profiling, `gtmg` Timers & `blocstat` Telemetry
```text
Read AGENTS.md, src/gemdyn/src/base/blocstat.F90 (or statfld.F90), and gem_mojo/src/gem_mojo/{driver.py,state.py}.
Build GEM-grade structured profiling, timing, and field telemetry (matching GEM's gtmg timers + blocstat diagnostics) by creating ONLY these 2 files:
1. gem_mojo/src/gem_mojo/profiling.py:
   - StageTimer / StepProfiler context manager recording per-stage wall-clock latency (ms), call count, cells/sec throughput, and optional bytes-moved GB/s across stages (DYNSTEP, RHS, ADZ, PRE, NLI, SOL, BAC, HZD, YYG, PSADJ, PHY_BUS, MACH_BUS).
   - FieldSnapshot & blocstat_summary(state_dict, step) computing float64 min, max, mean, std, L2 norm, and NaN/Inf count for every prognostic field (raising or flagging immediately on any non-finite value).
   - Exporters: to_markdown_table(), to_json(), and export_chrome_trace(path) (standard Chrome Trace Event JSON format viewable in Perfetto / chrome://tracing).
   - Structured Python `logging` helper (`configure_gem_logger(level, json_lines_path=None)`) for clean HPC PBS log files.
2. gem_mojo/tests/test_profiling.py:
   - Import directly from gem_mojo.profiling.
   - Verify nested stage timing aggregation, throughput calculation, blocstat_summary NaN/Inf detection, valid JSON/Markdown export, and valid Chrome trace event output (temp file).
Do NOT modify gem_mojo/src/gem_mojo/__init__.py or any existing file. Do NOT run git commit or git checkout.
```

### Prompt for Agent J — HPC PBS Pro Orchestration & Thread-Scaling Benchmark Suite
```text
Read AGENTS.md, validation/hpc/run_validation.pbs, gem_mojo/pyproject.toml, and gem_mojo/scripts/{bench_phase1.py,bench_phase2.py}.
Build the end-to-end Linux HPC PBS Pro validation + thread-scaling benchmark suite by creating ONLY these 3 files:
1. gem_mojo/hpc/run_hpc_full.pbs:
   - PBS Pro batch script (#PBS -N gem_mojo_hpc_full, configurable CPU/GPU select lines) that:
     a) Runs `cd validation && pixi run validate`
     b) Builds `cd gem_mojo && pixi run build-mojo-ext`
     c) Runs `pixi run test` across all Phase 1–7 test suites
     d) Runs `pixi run python scripts/bench_full_suite.py --threads 1,4,8,16,32 --out <timestamped_dir>`
     e) Exits non-zero if any validation or parity gate fails.
2. gem_mojo/scripts/bench_full_suite.py:
   - CLI benchmark runner (--grid small|medium|gdps, --threads 1,4,8, --iters N, --out dir) benchmarking all available Phase 1–6 kernels (diag_fip, diag_mu, tricubic_batched_3d, matvec_p, solve_helmholtz_direct, fislp_rhs, apply_horizontal_diffusion, yyg_exchange_scalar, matvec_hlt_15pt) with clean NumPy fallback when Mojo is unavailable.
   - Emits a standalone Markdown + JSON benchmark scoreboard (`bench_report.md`, `bench_results.json`) with per-kernel ms, Mcells/s, and speedup vs NumPy.
3. gem_mojo/tests/test_bench_smoke.py:
   - Runs bench_full_suite.py in `--grid small --iters 1` mode into `tmp_path` and verifies both `bench_report.md` and `bench_results.json` are generated with finite positive timings.
Do NOT modify gem_mojo/pyproject.toml or any existing file. Do NOT run git commit or git checkout.
```

### Prompt for Agent K — Phase 7.2: `GEM-MACH 3.2` Column Chemistry, 2-Bin Aerosol & Vertical Diffusion
```text
Read AGENTS.md, doc/mojo_dycore/06_rpnphy_mach_spec.md, validation/gem_val/column_bus.py, and src/mach/src/base/{mach_main.F90,mach_diff_prep.F90,mach_gas_drydep_main.F90,mach_cam_main.F90}.
Implement a clean, scientifically faithful Phase 7.2 GEM-MACH 3.2 column operator suite (in float64 NumPy, structured for direct Mojo/GPU column batching over (nk, ncol)) by creating ONLY these 2 files:
1. gem_mojo/src/gem_mojo/mach_column.py:
   - MachColumnConfig dataclass (nk_start, bin_edges_um=(0.005, 1.28, 5.12), enable_drydep, enable_vdiff, enable_gas_chem, enable_aerosol).
   - implicit_vertical_chem_diffusion(c, kh, dz, dt, sfc_emis_flux=None, drydep_vel=None) — unconditionally stable tridiagonal Thomas solver per column conserving total mass + surface fluxes to < 1e-13.
   - compute_gas_drydep_velocity(ustar, t_sfc, cos_sza, land_frac) — simplified ROBICHAUD3-style resistance model (strictly v_d >= 0).
   - gas_phase_rosenbrock_step(tracers, t, p, cos_sza, dt) — 2-stage L-stable Rosenbrock ODE step for a stiff photochemical core (NO, NO2, O3, SO2, H2SO4) conserving total nitrogen (NO + NO2) and total sulfur (SO2 + H2SO4) to < 1e-13 with strict non-negativity.
   - cam2bins_aerosol_step(tracers, t, rh, dt) — 2-bin (fine/coarse) condensation + coagulation transfer conserving total sulfate mass (H2SO4_g + SO4_fine + SO4_coarse) to < 1e-13.
   - mach_column_operator(state: ColumnBusState, dt: float, config=None) -> ColumnBusTendencies combining drydep + vertical diffusion + gas Rosenbrock + CAM2BINS in the exact mach_main.F90 operator-splitting order.
2. gem_mojo/tests/test_phase7_mach.py:
   - Import directly from gem_mojo.mach_column.
   - Gate `mach_column_operator` through `validation/gem_val/column_bus.py :: audit_column_operator()` proving column-permutation invariance == 0, strict non-negativity, and exact nitrogen (NO+NO2) + sulfur (SO2+H2SO4+SO4_fine+SO4_coarse) mass conservation (< 1e-13).
   - Verify implicit_vertical_chem_diffusion conserves mass to < 1e-14 with zero flux and decreases column mass monotonically with positive drydep_vel.
Do NOT modify gem_mojo/src/gem_mojo/__init__.py or any existing file. Do NOT run git commit or git checkout.
```

### Prompt for Agent L — Colleague Onboarding Guide & MAX GPU Custom-Op Migration Blueprint
```text
Read AGENTS.md, doc/mojo_dycore/README.md, doc/mojo_dycore/02_sticking_points_and_gpu_architecture.md, doc/mojo_dycore/mojo12_preflight_audit.md, and gem_mojo/src/gem_mojo/{driver.py,io_bridge.py,physics_bus.py,fislh.py}.
Write clear, colleague-ready scientific & engineering documentation by creating ONLY these 3 files:
1. doc/mojo_dycore/10_colleague_onboarding_guide.md:
   - Quickstart for ECCC atmospheric/AQ scientists: how to install with Pixi on Linux HPC, run `gem-val` scorecards, run a 10-line canonical experiment (Thermal Bubble / Schär Mountain / Williamson 2), ingest a `suites_sample` FST via `io_bridge.py` (`boreal-io` + `genphysx`), and plug in a custom `rpnphy` or `mach` column operator with `audit_column_operator()`.
   - Include concrete, copy-pasteable Python examples using the exact APIs currently in `gem_mojo/src/gem_mojo/`.
2. doc/mojo_dycore/11_max_gpu_migration_guide.md:
   - Technical blueprint for lifting our 23 CPU Mojo 1.2 kernels in `gem_mojo/src/gem_mojo_kernels/` onto GPU via MAX custom ops (`@compiler.register`, `LayoutTensor`, `DeviceContext`, thread-block mapping for `(k, j, i)` coalesced warps).
   - Include a concrete side-by-side before/after code example converting `diag_fip_fislp` and `matvec_p_periodic` from `max.algorithm.parallelize` (CPU) to a MAX GPU kernel, plus GPU FP64 vs mixed-precision FGMRES notes and profiling checklist.
3. gem_mojo/docs/quickstart.md:
   - Short, developer-focused quickstart linking the validation harness, HPC PBS scripts, and API modules.
Do NOT modify any existing file. Do NOT run git commit or git checkout.
```

---

## Step 2: Post-Merge Integration Prompt (Run Once After Merging Agents I–L)
```text
Export the public APIs from gem_mojo/src/gem_mojo/{profiling,mach_column}.py in gem_mojo/src/gem_mojo/__init__.py, add `bench-full` and `hpc-validate` tasks to gem_mojo/pyproject.toml, and link docs 09, 10, 11 in doc/mojo_dycore/README.md. Verify all imports cleanly.
```
