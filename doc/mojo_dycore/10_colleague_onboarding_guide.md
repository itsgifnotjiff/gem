# 10 — Colleague Onboarding Guide

Audience: ECCC atmospheric and air-quality scientists who need to install `gem_mojo`, run `gem-val` scorecards, execute canonical dynamical-core experiments, ingest a CMC FST analysis, and plug in a column physics or GEM-MACH operator.

This guide quotes the APIs currently committed in `gem_mojo/src/gem_mojo/` and `validation/gem_val/`. Mojo 1.2 / MAX 26.7 kernels compile on **Linux HPC (`linux-64`)**. On Windows, author and inspect Python; run the Mojo build on a Linux compute node.

Companion documents:

| Document | Role |
| :--- | :--- |
| [README.md](README.md) | Architecture and ecosystem reuse |
| [03_validation_and_verification.md](03_validation_and_verification.md) | Tolerances and canonical cases |
| [05_fislp_discrete_spec.md](05_fislp_discrete_spec.md) | FISL-P discrete equations |
| [06_rpnphy_mach_spec.md](06_rpnphy_mach_spec.md) | Column physics / GEM-MACH 3.2 |
| [11_max_gpu_migration_guide.md](11_max_gpu_migration_guide.md) | CPU → MAX GPU kernel lift |
| [`gem_mojo/docs/quickstart.md`](../../gem_mojo/docs/quickstart.md) | Developer one-pager |

---

## 1. What you own vs what the ecosystem already owns

`gem_mojo` implements the isolated GEM dynamical core (FISL-P first, FISL-H second) plus thin bridges. Supporting libraries stay in the local `external/` checkouts:

| Capability | Package | Entry point used by `gem_mojo` |
| :--- | :--- | :--- |
| FST I/O | `boreal-io` | `boreal.io.open_fst` |
| CMC grids / `vgrid` / remapping | `aether` | `aether.Regridder` (optional) |
| Surface fields `ME`, `MEL`, `MG`, `VF`, `J1`/`J2` | `genphysx` | `genphysx.generate` |
| Solar geometry `CX` / `J_N` | `boreal-solar` | `boreal.solar.solar_position` |
| Regression gates and scorecards | `validation/` | `gem-val`, `gem_val.evaluate_stage` |

Canonical C-order layouts:

- 3D LAM: `(nk, nj, ni)` — `i` contiguous
- 3D Yin-Yang: `(2, nk, nj, ni)` (`0=Yin`, `1=Yang`)
- 2D surface: `(nj, ni)`
- Column bus: `(nk, ncol)` with `ncol = n_panel * nj * ni`

All Helmholtz, `diag_fip`, `diag_mu`, `psadj`, and column-bus conservation checks accumulate in `float64`.

---

## 2. Install with Pixi on Linux HPC

`gem_mojo/pyproject.toml` targets `linux-64`, Python `>=3.12,<3.14`, and `max >=26.7.0,<26.8`.

```bash
# Pixi (once per account)
curl -fsSL https://pixi.sh/install.sh | bash
export PATH="${HOME}/.pixi/bin:${PATH}"

# Validation harness (also runs on win-64)
cd validation
pixi install
pixi run test
pixi run self-test

# Dynamical core (Linux HPC)
cd ../gem_mojo
pixi install
pixi run build-mojo-ext    # writes src/gem_mojo_kernels.so (x86-64-v3 AVX2)
pixi run test
```

Set OpenMP / PBS thread caps before a job:

```bash
export OMP_NUM_THREADS=8
```

Mojo kernels cap workers with `_effective_workers()` in `gem_mojo_kernels.common`, which honours `OMP_NUM_THREADS`.

PBS Pro regression of the validation harness (already committed):

```bash
cd validation
qsub hpc/run_validation.pbs
# Optional golden vs candidate:
qsub -v GOLDEN_DIR=/path/to/golden,CANDIDATE_DIR=/path/to/candidate hpc/run_validation.pbs
```

Batch 3 Step 2 will add `gem_mojo` HPC/bench wiring after the parallel agents merge. Until then, use `validation/hpc/run_validation.pbs` plus the commands above.

Windows note: `gem_mojo` Pixi is `linux-64` only. `validation/pixi.toml` supports `win-64` for scorecards and NumPy oracles. Several `gem_mojo` Python modules (`fislp`, `solver`, `driver`, `fislh`) fall back to float64 NumPy when the Mojo extension is absent. `gem_mojo.grid.build_*` and `diag_fip` / `diag_mu` call `get_kernels()` and require the Linux Mojo build.

---

## 3. Run `gem-val` scorecards

From `validation/` after `pixi install`:

```bash
pixi run test
pixi run self-test                 # math spec + column-bus + canonical sanity
pixi run scorecard-demo            # sample PASS and FAIL HTML/Markdown
pixi run gem-val verify \
  --golden /path/to/golden_rhs \
  --candidate /path/to/mojo_rhs \
  --out reports/rhs_parity
```

`gem-val self-test` writes `reports/self_test/` and exits non-zero on any gate failure. `gem-val verify` requires SHA256 fixture integrity plus stage tolerances from `gem_val.gates`.

Stage names used by tests: `GRID`, `RHS`, `ADZ`, `PRE`, `NLI`, `SOL`, `BAC`, `HZD`, `YYG`, `PSADJ`, `TRACERS`, `PHY_BUS`, `MACH_BUS`, `CANONICAL`.

Python gate used by every `gem_mojo` kernel test:

```python
from gem_val import StageName, evaluate_stage

report = evaluate_stage(
    StageName.SOL.value,
    candidate_arrays={"lhs_sol": cand},
    reference_arrays={"lhs_sol": ref},
)
assert report.passed, report
```

Export a `DynState` as a drop-in fixture:

```python
from gem_mojo.io_bridge import export_state_to_fixture

export_state_to_fixture(state, {"stage": "CANONICAL", "dt": 300.0, "step": 0}, "reports/mojo_t0")
```

---

## 4. Canonical experiments (Thermal Bubble, Schär Mountain, Williamson 2)

Initial conditions live in `validation/gem_val/canonical/benchmarks.py`. Grid operators for Windows and for tests that must run without Mojo live in `validation/gem_val/canonical/grid_spec.py`.

### 4.1 Ten-line thermal-bubble smoke run

```python
import numpy as np
from gem_val.canonical import make_thermal_bubble
from gem_val.canonical.grid_spec import build_vertical_grid_fislp, build_vertical_operators_fislp
from gem_mojo.fislp import FISLPState
from gem_mojo.driver import DynStepConfig, run_forecast

bub = make_thermal_bubble(ni=41, nj=1, nk=20, dx_m=10.0, dz_m=100.0)
vg = build_vertical_grid_fislp(np.geomspace(1e-2, 0.99, bub.nk))
vops = build_vertical_operators_fislp(vg, dt=10.0, b_a=0.6, hydrostatic=False)
st = FISLPState(u=bub.fields["u"], v=bub.fields["v"], w=bub.fields["w"], t=bub.fields["t"],
                zd=np.zeros_like(bub.fields["t"]), s=np.ascontiguousarray(bub.fields["s"]),
                sl=np.zeros((bub.nj, bub.ni)), q=np.zeros((bub.nk + 1, bub.nj, bub.ni)),
                fis0=bub.fields["fis0"])
cfg = DynStepConfig(dt=10.0, hydrostatic=False, enable_advection=False, enable_hzd=False)
st, diags = run_forecast(st, 5, vg, vops, 1.0 / 10.0, 1.0 / 10.0, bub.area_mask, cfg)
print(diags[-1].t_min, diags[-1].t_max, diags[-1].max_abs_w)
```

`make_thermal_bubble` stores a hydrostatically balanced Exner temperature for a Gaussian $\theta'$ bubble (`THEO_cfgs_bubbleG`). Vertical index `k=0` is the model top.

### 4.2 Schär mountain wave

```python
from gem_val.canonical import make_dcmip_schar_mountain

sch = make_dcmip_schar_mountain(ni=80, nj=1, nk=30, dx_m=500.0, u0=10.0, t0=288.0)
# sch.fields: u, v, w, t, s, fis0, zeta
# fis0 = g * h_s with Schär profile h0=250 m, a=5 km, lambda=4 km
```

Build `FISLPState` the same way as the bubble (`s` and `fis0` are already `(nj, ni)`). Use `inv_dx = inv_dy = 1/500`. Quantitative acceptance for a full mountain-wave run is $w$ structure and momentum flux versus Fortran GEM (`dcmip_Schaer_mountain.F90`); the generator supplies the initial state.

### 4.3 Williamson Case 2 (steady geostrophic)

```python
from gem_val.canonical import make_williamson_case2
from gem_val import StageName, evaluate_stage

w2 = make_williamson_case2(ni=64, nj=32, alpha_rad=0.0)
rep = evaluate_stage(
    StageName.CANONICAL.value,
    {"wil2_phi": w2.fields["phi"]},
    {"wil2_phi": w2.fields["phi_exact"]},
    area_mask=w2.area_mask,
)
assert rep.passed
```

Williamson 2 is a shallow-water / barotropic (`Schm_autobar_L`) case on the sphere: $u_0 = 2\pi a / (12\,\mathrm{d})$, $gh_0 = 2.94\times 10^4\,\mathrm{m}^2\mathrm{s}^{-2}$. The generator returns `u`, `v`, `phi`, and `phi_exact` at `nk=1`. The committed `dynstep` driver is a 3D FISL-P timestep (`DynStepConfig` has no autobar switch). Use Williamson 2 today as an initial-condition and balance check; a 5-day shallow-water integration is the Phase 5.3 milestone in [04_agent_roadmap.md](04_agent_roadmap.md).

`gem-val self-test` already compares Williamson 2 `phi` to `phi_exact` and the thermal-bubble $\theta$ field to itself as a CANONICAL sanity gate.

### 4.4 One FISL-P inner step against the NumPy oracle

```python
from gem_mojo.fislp import fislp_tstpdyn
from gem_val.canonical.fislp_step import solve_helmholtz_direct_periodic

st0 = fislp_tstpdyn(st, vg, vops, inv_dx=1e-3, inv_dy=1e-3,
                    helmholtz_solver=solve_helmholtz_direct_periodic)
```

`dynstep` / `run_forecast` add the outer Crank–Nicolson loop, optional HZD, `psadj`, and Yin-Yang blend. Default `enable_advection=False` keeps the Eulerian limit. When advection is requested and Mojo is unavailable, `driver.py` keeps the Eulerian RHS.

---

## 5. Ingest a `suites_sample` FST via `io_bridge`

`io_bridge.py` maps a `boreal-io` Dataset plus optional `genphysx` surface onto `DynState`. FST decode stays in `boreal.io.open_fst`. Orography mapping:

- `fis0` from `FIS0`, else `GZ`, else `g * ME` with `g = 9.80616`
- `sl` from `SLS`, else `MEL`, else `ME`, else `fis0 / g`
- `s = ln(P0 / p_ref)` with `p_ref = 1e5` Pa when `S` is absent

Expected sample path (untracked local checkout): `external/suites_sample/`.

```python
from boreal.io import open_fst
from genphysx import generate
from gem_mojo.io_bridge import load_initial_state_from_fst, export_state_to_fixture

def open_fst_nomvar(path, vars=None, chunks=False):
    # io_bridge looks up raw FST nomvars (TT, UU, VV, P0, ...).
    # boreal.io.open_fst defaults to open-data renaming (TT -> AirTemp).
    return open_fst(path, vars=vars, chunks=chunks, open_data_mapping=False)

fst_path = "external/suites_sample/<analysis>.fst"   # replace with a real file
gridfile = "external/suites_sample/<grid_descriptor>"
sfc = generate(gridfile)                             # ME, MEL, MG, VF, J1, J2, ...

bundle = load_initial_state_from_fst(
    fst_path,
    genphysx_ds=sfc,
    open_fst_fn=open_fst_nomvar,
    chunks=False,
)
state = bundle.state          # DynState, C-order (nk, nj, ni)
print(bundle.metadata["nk"], bundle.metadata["nj"], bundle.metadata["ni"])
print(bundle.metadata["fis0_from_me"], bundle.metadata["tracers"])

export_state_to_fixture(state, {"stage": "CANONICAL", "step": 0}, "reports/fst_t0")
```

If `boreal-io` is not installed, `load_initial_state_from_fst` raises `ImportError` unless you pass `open_fst_fn`. Tests mock that callable (`gem_mojo/tests/test_phase7_coupling.py`).

Optional remapping: `try_import_aether_regridder()` returns `aether.Regridder` when `aether` imports. Pass the instance as `regridder=` to `load_initial_state_from_fst`.

`DynState.from_xarray(ds)` is a second ingest path that reads `TT`/`UU`/`VV`/`S`/`FIS0` (or `ME`) directly from a Dataset already in memory.

---

## 6. Plug in a custom `rpnphy` or `mach` column operator

The column-bus contract is `validation/gem_val/column_bus.py`:

- Input `ColumnBusState`: `u, v, t, hu, p_m, dp` shaped `(nk, ncol)` plus `tracers`
- Output `ColumnBusTendencies`: `du_dt, dv_dt, dt_dt, dhu_dt, dtracers_dt`
- Gate: `audit_column_operator(...)` checks finiteness, column-permutation invariance, non-negativity, and optional mass / element conservation

Reference operators already in `physics_bus.py`: `kessler_warm_rain_column`, `simple_so2_so4_column`. Coupling uses GEM `Schm_phycpl_S` (`split` → `phy_cplm = phy_cplt = 1`).

### 6.1 Write and audit an operator

```python
import numpy as np
from gem_val.column_bus import ColumnBusState, ColumnBusTendencies, audit_column_operator

def my_so2_oxidation(state: ColumnBusState, dt: float) -> ColumnBusTendencies:
    so2 = np.maximum(state.tracers["SO2"], 0.0)
    so4 = np.maximum(state.tracers["SO4"], 0.0)
    rate = 1.0e-5
    decay = np.exp(-rate * dt)
    so2_new = so2 * decay
    so4_new = so4 + (so2 - so2_new)
    inv_dt = 1.0 / dt
    dtr = {name: np.zeros_like(arr) for name, arr in state.tracers.items()}
    dtr["SO2"] = (so2_new - so2) * inv_dt
    dtr["SO4"] = (so4_new - so4) * inv_dt
    z = np.zeros_like(state.t)
    return ColumnBusTendencies(du_dt=z, dv_dt=z, dt_dt=z, dhu_dt=z, dtracers_dt=dtr)

nk, ncol = 12, 24
p_m = np.linspace(8000.0, 95000.0, nk)[:, None] * np.ones((1, ncol))
bus = ColumnBusState(
    u=np.zeros((nk, ncol)), v=np.zeros((nk, ncol)),
    t=np.full((nk, ncol), 270.0), hu=np.full((nk, ncol), 2.0e-3),
    p_m=p_m, dp=np.full((nk, ncol), 6500.0),
    tracers={"SO2": np.full((nk, ncol), 1.2e-8), "SO4": np.full((nk, ncol), 3.0e-9)},
)
report = audit_column_operator(
    my_so2_oxidation, bus, dt=300.0,
    non_negative_tracers=("SO2", "SO4"),
    conserved_tracer_groups={"total_sulfur": ("SO2", "SO4")},
    perm_tol=1e-13, mass_tol=1e-13,
)
assert report.passed, report.reasons
assert report.column_independence_max_diff == 0.0
```

Column independence (`column_independence_max_diff == 0`) is mandatory before GPU batching over `(j, i)`.

### 6.2 Couple through `SplitPhysicsCoupler`

```python
import numpy as np
from gem_mojo.state import DynState
from gem_mojo.physics_bus import SplitPhysicsCoupler, kessler_warm_rain_column

nk, nj, ni = 8, 4, 5
state = DynState.zeros(nk, nj, ni, tstr=270.0)
state.tracers = {
    "HU": np.full((nk, nj, ni), 4.0e-3),
    "QC": np.full((nk, nj, ni), 8.0e-4),
    "QR": np.full((nk, nj, ni), 1.0e-4),
    "SO2": np.full((nk, nj, ni), 1.0e-8),
    "SO4": np.full((nk, nj, ni), 2.0e-9),
}
p_m = np.linspace(10000.0, 90000.0, nk)[:, None, None] * np.ones((1, nj, ni))
dp = np.full((nk, nj, ni), 8000.0)

coupler = SplitPhysicsCoupler(
    schm_phycpl="split",
    physics_operator=kessler_warm_rain_column,
    chemistry_operator=my_so2_oxidation,   # or simple_so2_so4_column
    lat=np.linspace(40.0, 50.0, nj),
    lon=np.linspace(-80.0, -70.0, ni),
    valid_time="2026-06-21T16:00:00Z",
)
result = coupler.apply(state, dt=60.0, p_m=p_m, dp=dp)
# result.phy_uu_tend, phy_vv_tend, phy_tv_tend, phy_cplm, phy_cplt
# result.cos_sza from boreal-solar when installed, else numpy-analytical
```

`SplitPhysicsCoupler.apply` packs 3D fields with `ColumnBusAdapter`, runs physics then optional chemistry, and writes split-coupled state plus RHS weights `((1 - phy_cplm) / b_a_m) * du_dt`. Pass those tendencies into `dynstep(..., phy_tendencies=...)` using keys `u`/`uu`, `v`/`vv`, `t`/`tv`, and optional `cpl_m` / `cpl_t`.

Phase 7.2 GEM-MACH 3.2 column chemistry (ADOM2KPP + CAM2BINS) is the Batch 3 Agent K workstream. Until that module is merged, audit custom operators with the same `audit_column_operator` contract used by `kessler_warm_rain_column` and `simple_so2_so4_column`.

---

## 7. Public Python modules (committed)

Import from the package after Batch 2 Step 2 registration, or from the sibling module on a worktree:

| Module | Key symbols |
| :--- | :--- |
| `gem_mojo.state` | `DynState`, `Workspace`, `GridConfig`, `VerticalGrid`, `VerticalOperators` |
| `gem_mojo.grid` | `build_horizontal_metrics`, `build_vertical_grid_fislp`, `diag_fip`, `diag_mu` (Mojo) |
| `gem_mojo.solver` | `matvec_p`, `solve_helmholtz_direct`, `solve_helmholtz_fgmres` |
| `gem_mojo.fislp` | `FISLPState`, `fislp_rhs/pre/nli/bac`, `fislp_tstpdyn` |
| `gem_mojo.driver` | `DynStepConfig`, `dynstep`, `run_forecast` |
| `gem_mojo.fislh` | `build_fislh_vertical_grid`, `compute_fislh_metrics`, `matvec_hlt_15pt`, `fislh_rhs` |
| `gem_mojo.io_bridge` | `load_initial_state_from_fst`, `export_state_to_fixture` |
| `gem_mojo.physics_bus` | `ColumnBusAdapter`, `SplitPhysicsCoupler`, Kessler / SO2–SO4 operators |
| `gem_mojo._mojo` | `mojo_available()` |

Helmholtz modes on `DynStepConfig.solver_mode`: `"direct"` (default, FFT path) or `"fgmres"`.

---

## 8. Suggested first-day checklist

1. `cd validation && pixi run test && pixi run self-test` — confirm scorecards PASS.
2. Run the thermal-bubble snippet in §4.1 and confirm finite `t_min` / `t_max` / `max_abs_w`.
3. On Linux HPC: `cd gem_mojo && pixi install && pixi run build-mojo-ext && pixi run test`.
4. Audit your column operator with `audit_column_operator` before coupling it.
5. When `external/suites_sample` and `boreal-io` are available, ingest one FST with `open_data_mapping=False` and export a `gem-val` fixture.
6. Submit `qsub validation/hpc/run_validation.pbs` for the PBS regression log.

Questions about discrete FISL-P algebra belong in [05_fislp_discrete_spec.md](05_fislp_discrete_spec.md). GPU lift of the 23 CPU kernels belongs in [11_max_gpu_migration_guide.md](11_max_gpu_migration_guide.md).
