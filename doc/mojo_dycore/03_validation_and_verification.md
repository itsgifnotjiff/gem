# 03 — Validation & Verification Strategy

Rewriting a production atmospheric dynamical core requires **strict, quantitative, multi-tier verification** so numerical bugs never hide behind chaotic atmospheric divergence. Fortunately, GEM 5.2 already ships with an extensive canonical test suite in `src/gemdyn/src/canonical/` and `src/gemdyn/src/base/bubble_*.F90`.

---

## 1. Three-Tier Verification Pyramid

### Tier 0 — Kernel-Level Unit Parity Against Fortran GEM (Exact / Machine-Precision)
Before running a full multi-step integration, every isolated Mojo kernel is validated against a **golden tensor snapshot** dumped from Fortran GEM on a small test grid (e.g., $32 \times 32 \times 20$ LAM and $32 \times 32 \times 20$ Yin-Yang):

1. Instrument a minimal Fortran dump hook (or read via `boreal-io`) to export binary/Zarr snapshots of:
   - Grid & vertical metrics (`Ver_*_8`, `geomh_*_8`, `Opr_opszp*`, `Opr_zevec_8`, `Opr_lzevec_8`)
   - Input state `(ut1, vt1, wt1, tt1, st1, zdt1, qt1, sls, fis0)`
   - Stage outputs after **each** stage of Step 1:
     - After `fislp_rhs` → `orhsu, orhsv, orhsc, orhst, orhsw, orhsf`
     - After `adz_traject` → `Adz_pm, Adz_pmu, Adz_pmv, Adz_pt`
     - After `adz_main` → `rhsu, rhsv, rhsc, rhst, rhsw, rhsf`
     - After `pre` → `rhsc, rhst, rhsf, rhsb`
     - After `nli` → `nl_u..nl_f, rhs_sol`
     - After `sol_main` → `lhs_sol`
     - After `bac` → `ut0, vt0, wt0, tt0, st0, zdt0, qt0`
     - After `hzd_main` & `psadj_hlt` → final `t1` state

2. **Acceptance Tolerances (Tier 0):**

| Kernel / Stage | Storage Dtype | Internal Accum | Relative $L_2$ Tolerance vs Fortran | Max $L_\infty$ Tolerance |
| :--- | :--- | :--- | :--- | :--- |
| `set_geomh` / `set_zeta` / `set_oprz` | `float64` | `float64` | $< 10^{-13}$ | $< 10^{-12}$ |
| `diag_fip` / `diag_mu` | `float32` / `float64` | `float64` | $< 10^{-6}$ (f32) / $< 10^{-13}$ (f64) | $< 10^{-5}$ / $< 10^{-12}$ |
| `fislp_rhs` / `fislh_rhs` | `float32` / `float64` | `float64` | $< 10^{-6}$ / $< 10^{-13}$ | $< 10^{-5}$ / $< 10^{-12}$ |
| `adz_traject` | `float64` | `float64` | $< 10^{-12}$ | $< 10^{-11}$ |
| `adz_tricub` | `float32` / `float64` | `float64` | $< 10^{-6}$ / $< 10^{-12}$ | $< 10^{-5}$ / $< 10^{-11}$ |
| `pre` / `nli` | `float32` / `float64` | `float64` | $< 10^{-6}$ / $< 10^{-12}$ | $< 10^{-5}$ / $< 10^{-11}$ |
| `sol_main` (residual $\|Ax - b\|/\|b\|$) | `float64` | `float64` | $< 10^{-10}$ (or matching `Sol_eps`) | $< 10^{-9}$ |
| `bac` (1 full `tstpdyn`) | `float32` / `float64` | `float64` | $< 10^{-6}$ / $< 10^{-12}$ | $< 10^{-5}$ / $< 10^{-11}$ |

*(Note: CPU Mojo vs GPU Mojo should additionally agree to $< 10^{-12}$ in `float64` and $< 10^{-6}$ in `float32`.)*

---

### Tier 1 — Canonical Dynamical-Core Benchmarks (No Physics Required!)
GEM's `src/gemdyn/src/canonical/` and `src/gemdyn/src/base/bubble_*.F90` already define exact analytical initial conditions and error norms. Use them in **increasing order of physical complexity**:

| Order | Benchmark | Fortran Reference | What It Tests | Key Quantitative Metric |
| :--- | :--- | :--- | :--- | :--- |
| **1** | **Williamson Case 1** (Solid-body advection) | `wil_case1.F90` | Pure SL advection (`Ctrl_testcases_adv_L`) + Yin-Yang exchange | $L_1, L_2, L_\infty$ error norms after 12 days |
| **2** | **Williamson Case 2** (Steady geostrophic flow) | `wil_case2.F90` | Shallow-water / barotropic (`Schm_autobar_L`), Coriolis, C-grid, 2D Helmholtz, Yin-Yang | Steady-state $L_2(h)$ error after 5 days |
| **3** | **Williamson Case 5** (Zonal flow over isolated mountain) | `wil_case5.F90` | Orography (`fis0`), Rossby wave train, Yin-Yang overlap | Height field $L_2$ parity vs Fortran at Day 15 |
| **4** | **Williamson Case 6** (Rossby-Haurwitz wave) | `wil_case6.F90` | Nonlinear advection + vorticity dynamics on Yin-Yang | Wave phase & amplitude parity at Day 14 |
| **5** | **2D/3D Thermal Bubble** (Robert / Straka) | `bubble_fislP_data.F90`, `bubble_fislH_data.F90` | **Non-hydrostatic** vertical momentum $w$, $q$, $\mu$, buoyancy, acoustic waves (LAM) | Potential temperature $\theta'$ max/min & front position |
| **6** | **DCMIP 2012 Case 2-1 / 2-2** (Schär mountain wave) | `dcmip_Schaer_mountain.F90` | Steep terrain-following $\zeta$, SLEVE, non-hydrostatic mountain waves | Vertical velocity $w$ wave pattern & momentum flux |
| **7** | **DCMIP 2012 Case 3-1** (Non-hydrostatic gravity wave) | `dcmip_gravity_wave.F90` | 3D non-hydrostatic acoustic-gravity wave propagation on sphere | $\Delta T$ wave phase & amplitude parity |
| **8** | **DCMIP 2012/2016 Case 4-1** (Baroclinic wave) | `dcmip_baroclinic_wave_2012.F90` | Full 3D dry baroclinic instability, jet stream, surface pressure evolution | Minimum $p_s(t)$ curve & $T_{850}$ vorticity at Day 9 |
| **9** | **DCMIP Tracer Transport (1-1, 1-2, 1-3)** | `dcmip_tracers11_transport.F90` | 3D deformational SL tracer advection, monotonicity, Bermejo-Conde mass conservation | Tracer $L_2$, mass conservation error $< 10^{-14}$, min/max bounds |

---

### Tier 2 — Real-Data Dry & Moist Forecast Validation (via `boreal-io`, `genphysx`, `aether`, `suites_sample`)
Once Tier 1 passes:
1. Ingest a real CMC operational analysis from **`external/suites_sample`** (39 curated FST files covering `Z` and `U` Yin-Yang grids, hybrid kind 5 & height kind 0) directly into Mojo `LayoutTensor`s using **`boreal.io.open_fst(path, chunks=False)`** (zero-copy `list[xarray.Dataset]`), surface fields (`ME`, `MEL`, `MG`, `VF`, `J1`/`J2`) from **`genphysx.generate()`**, and any target grid remapping via **`aether.Regridder`**.
2. Run a **24-hour dry forecast** (`Ctrl_phyms_L = .false.`) in both Fortran GEM and Mojo GEM.
   - Verify global dry-air mass conservation (`psadj`), RMSE of $Z_{500}$, $T_{850}$, $U_{250}$, and $p_s$ vs Fortran GEM using **`validation/gem_val`** (and **`boreal.io.fstcomp.ci_fstcomp`** / **`boreal.stat.pair_metrics`** when comparing FST outputs directly).
3. Plug in simplified physics (e.g., `dcmip_2016_physics.F90` / Kessler warm rain) or the column-bus `rpnphy` / `GEM-MACH 3.2` stack (with **`boreal.solar.solar_position`** supplying `cos_sza`/`CX`) and verify the clean tendency-coupling contract (`phy_uu_tend`, `phy_vv_tend`, `phy_tv_tend`, `phy_cplm`, `phy_cplt`) via `validation/gem_val/column_bus.py`.

---

## 2. Automated Verification Harness (`validation/`)

The standalone regression-validation harness is already implemented in [validation/](../../validation/README.md) using **Pixi** (`linux-64` PBS Pro compute nodes + `win-64`):
- **Golden fixture export:** Drop-in Fortran 2008 module `validation/fortran_hooks/gem_val_dump.F90` writes raw IEEE-754 little-endian binaries + `manifest.json` (with SHA256 verification).
- **Zero-copy I/O adapters:** `NpzAdapter` and `RawFortranBinaryAdapter` work offline today; `BorealIOAdapter` bridges directly to `boreal.io.open_fst()` once installed.
- **Fast stats integration:** Default exact `float64` area-weighted GEM `wil_diagnostics` norms in `gem_val/metrics.py`, with an optional `boreal.stat.pair_metrics` fast path (~1100× vs NumPy) for bulk dataset parity sweeps.
- **Strict regression gate & scorecards:** `pixi run test`, `pixi run self-test`, `pixi run gem-val verify --golden <dir> --candidate <dir> --out <reports>`, and `qsub validation/hpc/run_validation.pbs` emit Markdown + standalone HTML scorecards and exit non-zero on any regression.
