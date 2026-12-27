# `gem_mojo` quickstart

Developer one-pager for the Mojo 1.2 / MAX 26.7 GEM dynamical core. Full colleague walkthrough: [`doc/mojo_dycore/10_colleague_onboarding_guide.md`](../../doc/mojo_dycore/10_colleague_onboarding_guide.md). GPU lift: [`doc/mojo_dycore/11_max_gpu_migration_guide.md`](../../doc/mojo_dycore/11_max_gpu_migration_guide.md).

`gem_mojo` Pixi targets **`linux-64`**. On Windows, run `validation/` scorecards and NumPy fallbacks; compile Mojo on a Linux HPC node.

---

## Build and test (Linux HPC)

```bash
export PATH="${HOME}/.pixi/bin:${PATH}"
export OMP_NUM_THREADS=8

cd validation
pixi install
pixi run test
pixi run self-test
pixi run gem-val verify --golden <golden_dir> --candidate <cand_dir> --out reports/parity

cd ../gem_mojo
pixi install
pixi run build-mojo-ext     # src/gem_mojo_kernels.so, x86-64-v3
pixi run test
pixi run bench              # Phase 1 diag_fip / diag_mu
pixi run bench-adz          # Phase 2 advection
```

PBS regression of the validation harness:

```bash
cd validation
qsub hpc/run_validation.pbs
qsub -v GOLDEN_DIR=/path/to/golden,CANDIDATE_DIR=/path/to/cand hpc/run_validation.pbs
```

Batch 3 Step 2 will add `gem_mojo` HPC/bench wiring after the parallel agents merge.

---

## Layout and precision

| Rank | Shape |
| :--- | :--- |
| 3D LAM | `(nk, nj, ni)` C-order, `i` contiguous |
| Yin-Yang | `(2, nk, nj, ni)` |
| Surface | `(nj, ni)` |
| Column bus | `(nk, ncol)` |

Accumulate Helmholtz, `diag_fip` / `diag_mu`, `psadj`, and conservation checks in `float64`. Pass explicit `DynState` / grid structs; no module singletons.

---

## API modules

| Import | Use |
| :--- | :--- |
| `gem_mojo.state.DynState` | Prognostic state + tracers |
| `gem_mojo.grid` | Metrics, FISL-P vertical grid, `diag_fip`, `diag_mu` (needs Mojo) |
| `gem_mojo.solver` | `matvec_p`, `solve_helmholtz_direct`, `solve_helmholtz_fgmres` |
| `gem_mojo.fislp` | RHS / PRE / NLI / BAC, `fislp_tstpdyn` |
| `gem_mojo.driver` | `DynStepConfig`, `dynstep`, `run_forecast` |
| `gem_mojo.fislh` | Height coordinate, GVM metrics, 15-point `matvec_hlt_15pt` |
| `gem_mojo.io_bridge` | FST + genphysx → `DynState`; NPZ fixture export |
| `gem_mojo.physics_bus` | Column-bus pack/unpack, split coupling, Kessler / SO2–SO4 |
| `gem_mojo._mojo.mojo_available` | Extension loaded? |

NumPy oracles (no Mojo): `gem_val.canonical.grid_spec`, `gem_val.canonical.fislp_step`, `gem_val.canonical.benchmarks`.

---

## Canonical smoke (thermal bubble)

```python
import numpy as np
from gem_val.canonical import make_thermal_bubble
from gem_val.canonical.grid_spec import build_vertical_grid_fislp, build_vertical_operators_fislp
from gem_mojo.fislp import FISLPState
from gem_mojo.driver import DynStepConfig, run_forecast

bub = make_thermal_bubble(ni=41, nj=1, nk=20)
vg = build_vertical_grid_fislp(np.geomspace(1e-2, 0.99, bub.nk))
vops = build_vertical_operators_fislp(vg, dt=10.0)
st = FISLPState(
    u=bub.fields["u"], v=bub.fields["v"], w=bub.fields["w"], t=bub.fields["t"],
    zd=np.zeros_like(bub.fields["t"]), s=np.ascontiguousarray(bub.fields["s"]),
    sl=np.zeros((bub.nj, bub.ni)), q=np.zeros((bub.nk + 1, bub.nj, bub.ni)),
    fis0=bub.fields["fis0"],
)
cfg = DynStepConfig(dt=10.0, enable_advection=False)
st, diags = run_forecast(st, 3, vg, vops, 0.1, 0.1, bub.area_mask, cfg)
print(diags[-1])
```

Schär ICs: `make_dcmip_schar_mountain`. Williamson 2 ICs: `make_williamson_case2` (balance check; `dynstep` is 3D FISL-P).

---

## FST ingest

```python
from boreal.io import open_fst
from gem_mojo.io_bridge import load_initial_state_from_fst

def open_fst_nomvar(path, vars=None, chunks=False):
    return open_fst(path, vars=vars, chunks=chunks, open_data_mapping=False)

bundle = load_initial_state_from_fst(
    "external/suites_sample/<file>.fst",
    open_fst_fn=open_fst_nomvar,
    chunks=False,
)
```

`io_bridge` looks up raw nomvars (`TT`, `UU`, `P0`, …). Surface `ME`/`MEL` fill `fis0`/`sl` when the FST lacks `FIS0`/`SLS`.

---

## Column operator gate

```python
from gem_val.column_bus import audit_column_operator
from gem_mojo.physics_bus import kessler_warm_rain_column, simple_so2_so4_column

# audit_column_operator(op, ColumnBusState, dt, non_negative_tracers=..., conserved_tracer_groups=...)
```

Require `column_independence_max_diff == 0` before GPU column batching. Couple with `SplitPhysicsCoupler` (`Schm_phycpl_S='split'`).

---

## Validation gate for new kernels

```python
from gem_val import StageName, evaluate_stage
assert evaluate_stage(StageName.SOL.value, cand, ref).passed
```

Every Mojo kernel needs a `gem_mojo/tests/` parity test against `validation/gem_val/canonical/` or a Fortran golden dump.
