# GEM / GEM-MACH Mojo Rewrite — Agent Instructions

This repository contains ECCC GEM 5.2 (`src/gemdyn`, `src/rpnphy`, `src/mach`), its formalized mathematical/scientific specifications (`doc/mojo_dycore/`), a Pixi-packaged regression validation harness (`validation/`), the Mojo 1.2 / MAX 26.7 dynamical core (`gem_mojo/`), and untracked local copies of the ECCC-MSC Boreal/Aether/GenPhysX ecosystem (`external/`).

## Quick Orientation for Any Agent
1. **Architecture & Ecosystem Reuse:** Read [doc/mojo_dycore/README.md](doc/mojo_dycore/README.md). Do **not** reimplement FST I/O (`external/boreal-io`), RPN grid/`vgrid`/`convip` decoding (`external/aether`), surface prep (`external/genphysx`), solar geometry (`external/boreal-solar`), or post-processing (`external/boreal-postproc`).
2. **Exact Discrete Specs:**
   - Dycore `FISL-P`: [doc/mojo_dycore/05_fislp_discrete_spec.md](doc/mojo_dycore/05_fislp_discrete_spec.md) + executable oracle [validation/gem_val/canonical/fislp_step.py](validation/gem_val/canonical/fislp_step.py)
   - Physics & GEM-MACH 3.2: [doc/mojo_dycore/06_rpnphy_mach_spec.md](doc/mojo_dycore/06_rpnphy_mach_spec.md)
3. **Parallel Chunk Playbook:** See [doc/mojo_dycore/07_parallel_cursor_playbook.md](doc/mojo_dycore/07_parallel_cursor_playbook.md) for conflict-free parallel workstreams (Phase 3 Solver, Phase 4 FISL-P, Phase 4 HZD Diffusion, Phase 5 Yin-Yang).
4. **Mojo 1.2 / MAX 26.7 Conventions:** Follow the exact patterns in `gem_mojo/src/gem_mojo_kernels/` (`from std.python import PythonObject`, `PythonModuleBuilder`, `from_numpy_array`, `max.algorithm.parallelize`, `def work(wid: Int) {imm ...}:`, `_effective_workers()`).
5. **Validation Gate:** Every new kernel must pass `gem_val.evaluate_stage()` in `gem_mojo/tests/`. Note that `gem_mojo` targets `linux-64` (Modular MAX/Mojo on Linux HPC), so on Windows author code/tests locally and run `cd gem_mojo && pixi run build-mojo-ext && pixi run test` on the Linux HPC compute node.
