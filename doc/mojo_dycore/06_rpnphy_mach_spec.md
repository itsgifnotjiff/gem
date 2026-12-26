# 06 — Scoped `rpnphy` & `GEM-MACH 3.2` Physics/Chemistry Formalization

Rather than attempting to port all 124k lines of `src/rpnphy/` and 88k lines of `src/mach/`, this document formalizes the **exact single operational configuration** defined in `share/configurations/GEM-MACH_3p2_cfgs/cfg_0000/gem_settings.nml`, mapped 1-to-1 to the column drivers `src/rpnphy/src/base/phyexe.F90` and `src/mach/src/base/mach_main.F90`.

Every process below is **strictly column-independent** across horizontal grid cells `(j, i)` (zero horizontal halos), making it a direct fit for batched Mojo `(nk, ncol)` SIMD/GPU execution and verifiable in isolation via [validation/gem_val/column_bus.py](../../validation/gem_val/column_bus.py).

---

## 1. Exact Operator-Splitting Sequence

### 1.1 `rpnphy` Column Driver (`src/rpnphy/src/base/phyexe.F90 :: phyexe1`)

```text
Inputs:  dbus (dynamics state: u, v, w, T, HU, QC, p, z)
         fbus (persistent surface/soil/radiation/TKE memory)
         vbus (volatile tendencies & diagnostics)
  │
  ├─ 1. phystepinit3          Snapshot uplus0..qcplus0, compute local sigma & ice fraction
  ├─ 2. radiation3            CCCMA rad2 (cccmarad2, Kntrad_s='30m')  ◀── cos_sza (CX) from boreal-solar
  ├─ 3. metox3 + linoz3       Stratospheric CH4 oxidation + LINOZ linearized O3 chemistry
  ├─ 4. gwd9                  Subgrid orographic GWD (sgo16) + Hines non-orographic GWD
  ├─ 5. apply_rad_tendencies1 Apply radiative heating rates (dT/dt)_rad
  ├─ 6. surface1              Land/ocean/ice surface fluxes (ISBA)    ◀── ME, MG, VF, J1, J2 from genphysx
  ├─ 7. turbulence2           PBL vertical diffusion & TKE (moistke + turboujo)
  ├─ 8. precipitation4        Convection (kfc2 deep, bechtold shal, kf mid) + stratiform (consun) + bourge3d
  ├─ 9. prep_cw3 -> tendency5 Compute total column tendencies: (u+ - u0)/dt, ..., (qc+ - qc0)/dt
  ├─10. calcdiag1 / sfc_diag  Diagnostics (delegatable to boreal-postproc)
  └─11. chm_exe -> mach_main  GEM-MACH 3.2 air-quality chemistry & aerosols (see Section 1.2)
```

### 1.2 `GEM-MACH 3.2` Column Driver (`src/mach/src/base/mach_main.F90 :: mach_main`)

Operates on `chem_tr(chm_ni, chm_nk+1, nb_dyn_tracers)` in **$\mu\text{g}/\text{kg}$** (mixing ratio per kg air), `metvar2d`, `metvar3d`, and physics buses (`busper`, `busvol`):

```text
  ├─ 1. mach_landuse + mach_calc_season    Land-use fractions (snow/ice adjusted) & season index
  ├─ 2. mach_gas_drydep_main               Gas dry deposition velocities (ROBICHAUD3)
  ├─ 3. mach_plumerise (+ optional CFFEPS) Major point source buoyant plume injection (PLUMERISE)
  ├─ 4. mach_canopy_levels                 Split columns into canopy (ni_can) vs non-canopy (ni_nocan)
  ├─ 5. mach_biog_main                     Biogenic VOC emissions (BEIS3.09)
  ├─ 6. mach_cam_flux                      Sea-salt (GONG_MONAHAN_F) & dust modulation fluxes
  ├─ 7. mach_diff_prep                     Vertical turbulent diffusion + surface emissions/drydep BC
  ├─ 8. mach_gas_main / mach_gas_canopy    Stiff gas-phase chemistry ODE (ADOM2KPP, nk_start..chm_nk)
  │                                          ◀── solar zenith / photolysis J-values from boreal-solar
  ├─ 9. mach_pm_chem                       Sectional aerosol physics & chemistry (CAM2BINS: 0.005, 1.28, 5.12 um):
  │                                          • HETV inorganic gas-particle thermodynamics
  │                                          • JIANG secondary organic aerosols (SOA)
  │                                          • GONG aqueous-phase chemistry + WANG2014 wet scavenging
  │                                          • Coagulation + condensation + ZHANG_MAKAR PM dry dep
  └─10. Copy level chm_nk -> chm_nk+1      Update diagnostic surface level + mach_calc_diag / mach_output
```

---

## 2. Per-Process Scientific & GPU Engineering Contract

### 2.1 Active `rpnphy` Schemes (`GEM-MACH_3p2_cfgs`)

| Stage | Namelist Key | Active Scheme | Primary Fortran Entry | Key Inputs / Outputs (Units) | Conservation Law & GPU Strategy |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Radiation** | `Radia` | `cccmarad2` | `src/rpnphy/src/base/radiation.F90` | In: $T$ (K), $q_v, q_c$, $\text{O}_3$, $\text{CO}_2$, $\cos(\text{SZA})$ (`boreal-solar` `CX`). Out: $(\partial T/\partial t)_{\text{sw/lw}}$ (K/s), surface SW/LW fluxes ($\text{W/m}^2$). | Energy flux balance (TOA − sfc = column integral). Called every `30m`; embarrassingly parallel across `(ncol)` with correlated-$k$ band loop inside thread. |
| **Gravity Wave Drag** | `Gwdrag`, `Non_oro` | `sgo16` + Hines | `src/rpnphy/src/base/gwd.F90` | In: $u, v, T$, subgrid orography `Y7–Y9`, `MEL` (`genphysx`). Out: $(\partial u/\partial t, \partial v/\partial t)_{\text{gwd}}$ ($\text{m/s}^2$). | Momentum flux deposition bounded by surface drag; low-branching column sweeps. |
| **Surface** | `Schmsol` | `ISBA` (`beljaars`/`deacu12`) | `src/rpnphy/src/surface/sfc_main.F90` | In: `MG`, `VF`, `J1`, `J2`, `Z0` (`genphysx`), sfc rad/precip. Out: sensible/latent heat $H, LE$ ($\text{W/m}^2$), momentum drag $c_{mu}$, skin $T_s$. | Surface energy & soil water balance. **GPU tip:** separate land (`MG > 0`), water, and sea-ice columns into tiled batches to eliminate tile-type warp divergence. |
| **PBL / Turbulence** | `Fluvert`, `Longmel` | `moistke` + `turboujo` | `src/rpnphy/src/base/turbulence.F90` | In: $u, v, T, q_v, q_c$, TKE, sfc fluxes. Out: implicit tridiagonal diffusion tendencies + $K_m, K_h$ ($\text{m}^2/\text{s}$, reused by `mach_diff_prep`). | Implicit vertical tridiagonal Thomas solve per column (`ncol` parallel threads) strictly conserves column energy, momentum, and moisture. |
| **Convection** | `Deep`, `Shal`, `Mid` | `kfc2` + `bechtold` + `kf` | `src/rpnphy/src/base/precipitation.F90` | In: $T, q_v, u, v, w$. Out: convective $(\partial T/\partial t, \partial q_v/\partial t)$, convective precip ($\text{kg m}^{-2}\text{s}^{-1}$). | Total column water & moist static energy conservation (`Mid_conserve='tend'`). **GPU tip:** trigger mask compacts active convective columns (`~5–15%` of grid) before launching plume kernel. |
| **Stratiform Microphysics** | `Stcond`, `Pcptype` | `consun` + `bourge3d` | `src/rpnphy/src/base/precipitation.F90` | In: $T, q_v, q_c$. Out: stratiform precip, $(\partial T/\partial t, \partial q_v/\partial t, \partial q_c/\partial t)$. | Exact column total water conservation (`Cond_conserve='tend'`); branchless masked saturation adjustment on GPU. |

### 2.2 Active `GEM-MACH 3.2` Schemes (`src/mach/src/base/`)

| Stage | Namelist Key | Active Scheme | Primary Fortran Entry | Key Inputs / Outputs (Units) | Conservation Law & GPU Strategy |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Gas Dry Dep** | `chm_gas_drydep_s` | `ROBICHAUD3` | `mach_gas_drydep_main.F90` | In: landuse, $u_*, L$, $T_s$, solar rad. Out: deposition velocity $v_d$ (m/s). | Strictly $v_d \ge 0$; pure 2D surface kernel. |
| **Plume Rise & Biogenics** | `chm_mj_treatment_s`, `chm_biog_s` | `PLUMERISE` + `BEIS3.09` | `mach_plumerise.F90`, `mach_biog_main.F90` | In: stack metadata, $T$, PAR (`boreal-solar`), LAI. Out: emission fluxes ($\mu\text{g m}^{-2}\text{s}^{-1}$). | Non-negative injection into target vertical layers. |
| **Vertical Chem Diffusion** | `chm_vert_diff_s` | `RPNPHY` ($K_h$) | `mach_diff_prep.F90` | In: `chem_tr` ($\mu\text{g/kg}$), $K_h$ from `moistke`, sfc emissions & $v_d$. Out: diffused `chem_tr`. | Tridiagonal implicit column solve; shares identical GPU Thomas solver across all `nb_dyn_tracers`! |
| **Gas-Phase Chemistry** | `chm_pkg_gas_s` | `ADOM2KPP` | `mach_adom2kpp_main.F90` | In: `chem_tr` ($\mu\text{g/kg}$, levels `nk_start..chm_nk`), $T, p, q_v$, photolysis $J$ (`boreal-solar`). Out: updated `chem_tr`. | **Primary GPU bottleneck:** stiff KPP Rosenbrock ODE with variable substeps. Mitigate by batching `(k, ncol)` cells, splitting day/night columns (`J_N` from `boreal-solar`), and using fixed-stage or work-queue Rosenbrock in `float64` with non-negativity clamping. |
| **Sectional Aerosols & Wet Dep** | `chm_pkg_pm_s`, `chm_hetchem_s`, `chm_aqueous_s` | `CAM2BINS` + `HETV` + `JIANG` + `GONG` / `WANG2014` | `mach_cam_main.F90`, `mach_hetv_main_2cases.F90` | In: 2-bin PM tracers (`0.005, 1.28, 5.12 um`), `oldso4`, clouds, precip. Out: updated PM + gas tracers, wet/dry dep fluxes. | **Sulfur/Nitrogen/Carbon mass balance:** $\Delta M_{\text{gas}} + \Delta M_{\text{PM}} + \text{wet/dry dep} = 0$, validated by `audit_column_operator(..., conserved_tracer_groups=...)`. |

---

## 3. Physics-Dynamics Coupling Contract (`Schm_phycpl_S = 'split'`)

Reference: `src/gemdyn/src/base/gem_run.F90`, `fislp_rhs.F90`, `itf_phy_step.F90`.

1. **Before `phyexe1`:** `gemdyn` converts staggered C-grid $(u, v)$ and virtual temperature $T_v$ to unstaggered physics-grid $(u, v, T, q_v, q_c)$ via `pw_update_{UV,T,GW}`.
2. **During `phyexe1` + `mach_main`:** Column physics and chemistry return tendencies `phy_uu_tend`, `phy_vv_tend`, `phy_tv_tend`, and updated tracer fields `chem_tr`.
3. **After `phyexe1`:**
   - Process-split portion updates state directly (`tt2virt`, `itf_phy_UVupdate`, `pw_update_GW`).
   - Tendency-split portion (`(1 - phy_cplm) / bA_m * phy_uu_tend`, `(1 - phy_cplt) / bA * phy_tv_tend / T`) is injected inside `fislp_rhs` at the start of the next dynamical timestep.
4. **Validation Gate:** Every ported `rpnphy` or `mach` module must pass `validation/gem_val/column_bus.py :: audit_column_operator()` (column-permutation invariance $< 10^{-13}$, zero NaN/Inf, strict tracer non-negativity, water & S/N/C mass conservation) AND `gem-val verify --stage PHY_BUS` / `MACH_BUS` against Fortran column dumps before integration.
