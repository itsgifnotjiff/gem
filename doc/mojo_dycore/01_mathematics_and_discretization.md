# 01 — Mathematics & Discrete Formulation of GEM 5.2

This document formalizes the continuous equations, spatial discretizations, vertical coordinates, time integration, elliptic elimination, semi-Lagrangian advection, diffusion, and physics-dynamics coupling as actually implemented in `src/gemdyn/src/base/`.

---

## 1. High-Level Time-Stepping Architecture

Every model timestep $\Delta t$ (`Cstv_dt_8`) in `gem_run.F90` executes the following sequence:

```
gem_run.F90 (timestep loop)
 ├── 1. dynstep()                        [src/gemdyn/src/base/dynstep.F90 or fislh_dynstep.F90]
 │    ├── Exchange halos for prognostic fields (u, v, w, T, zd, s, q) and advection winds
 │    ├── psadj_init()                   [Global dry-air mass snapshot for mass conservation]
 │    ├── Outer Crank-Nicolson loop: icn = 1 .. Schm_itcn (typically 2)
 │    │    ├── tstpdyn(icn)              [Core SISL step — see Section 5]
 │    │    │    ├── (icn==1) RHS         [fislp_rhs / fislh_rhs: explicit time-level t1 terms]
 │    │    │    ├── (icn==1) firstguess / nest_bcs (LAM lateral BCs)
 │    │    │    ├── ADZ_MAIN             [Semi-Lagrangian trajectories + tricubic interpolation]
 │    │    │    ├── PRE                  [Linear combination into elliptic RHS]
 │    │    │    └── Inner Nonlinear loop: iln = 1 .. Schm_itnlh (typically 2)
 │    │    │         ├── NLI             [Nonlinear deviations + full Helmholtz RHS]
 │    │    │         ├── SOL             [3D Elliptic Helmholtz solve: DIRECT or ITERATIVE_3D]
 │    │    │         ├── BAC             [Back-substitution for u, v, w, T, s, zd, q]
 │    │    │         └── Yin-Yang exchange (if Grd_yinyang_L)
 │    │    └── (icn < Schm_itcn) hzd_momentum()
 │    ├── adz_tracers(.true.)            [Advect moisture/hydrometeors needed for psadj]
 │    ├── psadj_hlt()                    [Global dry-air surface pressure conservation fixer]
 │    ├── adz_tracers(.false.)           [Advect remaining tracers + Bermejo-Conde / ILMC]
 │    ├── t02t1()                        [Swap time levels: t0 -> t1]
 │    ├── HOR_bndry()                    [LAM lateral boundary blending]
 │    ├── hzd_main()                     [Horizontal diffusion (del^2n, Smagorinsky, sponge)]
 │    ├── yyg_blend()                    [Yin-Yang overlap blending]
 │    └── pw_update_{GW,UV,T}()          [Update physics-grid unstaggered fields]
 ├── 2. itf_phy_step()                   [Physics parameterizations -> tendencies / state update]
 ├── 3. iau_apply() / nudge_read()       [Optional data assimilation increments / nudging]
 ├── 4. yyg_xchng_all()                  [Yin-Yang sync after physics]
 └── 5. tt2virt / itf_phy_UVupdate / pw_update_GW
```

**Key Insight for Isolating the Dynamical Core:**
Everything inside step `1. dynstep()` is **pure dynamics + tracer transport**. Physics enters dynamics in only two places:
1. Via split tendencies (`phy_uu_tend`, `phy_vv_tend`, `phy_tv_tend`) weighted by coupling factors `phy_cplm`, `phy_cplt` inside `fislp_rhs` / `fislh_rhs`.
2. Via post-step state updates applied in `gem_run.F90` before the next `dynstep()`.

Setting `Ctrl_phyms_L = .false.` and `phy_*_tend = 0` yields a completely standalone dry/moist dynamical core.

---

## 2. Spatial Grids & Staggering

### 2.1 Horizontal Grid: Arakawa C-Grid on Rotated Lat-Lon / Yin-Yang
Reference: `set_geomh.F90`, `geomh_mod.F90`, `yyg_*.F90`.

GEM operates on a regular spherical $(\lambda, \phi)$ coordinate patch (either a single Limited-Area Model patch or two identical overlapping **Yin** and **Yang** patches covering the sphere without polar singularities).

- **Grid spacings:** Uniform in radians: $\Delta \lambda = \text{geomh\_hx\_8}$, $\Delta \phi = \text{geomh\_hy\_8}$.
- **Metric factors** (Earth radius $a = \text{Dcst\_rayt\_8}$):
  - Scalar/Mass ($Q$) points at $(\lambda_i, \phi_j)$: $\cos\phi_j = \text{geomh\_cy\_8}(j)$.
  - Zonal wind ($U$) points at $(\lambda_{i+1/2}, \phi_j)$:
    $$\text{geomh\_invDXMu\_8}(j) = \frac{1}{a \cos\phi_j \Delta \lambda}$$
  - Meridional wind ($V$) points at $(\lambda_i, \phi_{j+1/2})$:
    $$\cos\phi_{j+1/2} = \text{geomh\_cyv\_8}(j), \qquad \text{geomh\_invDYMv\_8}(j) = \frac{1}{a \Delta \phi}$$
  - Divergence at mass point $(i, j)$:
    $$\nabla_H \cdot \mathbf{V}_H = \frac{u_{i,j} - u_{i-1,j}}{a \cos\phi_j \Delta\lambda} + \frac{v_{i,j}\cos\phi_{j+1/2} - v_{i,j-1}\cos\phi_{j-1/2}}{a \cos\phi_j \Delta\phi}$$
  - Curvature metric term $\frac{\tan\phi}{a}$: `geomh_tyoa_8(j)` at $U$-points and `geomh_tyoav_8(j)` at $V$-points.
  - Coriolis parameter $f$: `Cori_fcoru_8(i,j)` at $U$-points, `Cori_fcorv_8(i,j)` at $V$-points.

**Yin-Yang Overset (Chimera) Grid:**
- Two identical rotated lat-lon grids, each spanning approximately $[-135^\circ, +135^\circ]$ in longitude and $[-45^\circ, +45^\circ]$ in latitude, rotated by $90^\circ$ relative to each other to cover the full sphere.
- Boundary/pilot zones of Yin lie inside the interior of Yang (and vice versa). Values are exchanged via cubic Lagrange interpolation (`yyg_int_xch_scal`, `yyg_xchng_vec_uv2uv`, with vector rotation between the two local coordinate frames) and blended (`yyg_blend`) at the end of the step.

### 2.2 Vertical Grid: Charney-Phillips Staggering
Reference: `set_zeta.F90` (FISL-P), `fislh_hybrid.F90` (FISL-H), `ver_mod.F90`.

GEM uses **Charney-Phillips** vertical staggering with $N_k$ (`G_nk`) momentum levels and $N_k$ thermodynamic levels (index $k=1$ at model top, $k=N_k$ near surface, $k=N_k+1$ at the surface):

```
  k = 0       ttttttttttttttttt  z_m(0) = z_t(0) = z_x(0) = Z_top   (model lid)
  k = 1       - - - - - - - - -  z_m(1)                             [u, v, q, phi, P]
              =================  z_t(1) = z_x(1) = (z_m(1)+z_m(2))/2 [T, w, zd]
  k = 2       - - - - - - - - -  z_m(2)                             [u, v, q, phi, P]
              =================  z_t(2) = z_x(2) = (z_m(2)+z_m(3))/2 [T, w, zd]
                    ...
  k = Nk      - - - - - - - - -  z_m(Nk)                            [u, v, q, phi, P]
              =================  z_t(Nk)                            [T, w]  (special bottom layer!)
  k = Nk+1    sssssssssssssssss  z_m(Nk+1) = z_x(Nk) = Z_srf        [phi_s, s, q(Nk+1), zd=0]
```

**Prognostic Variable Placement:**
- **Momentum levels ($z_m$, $k=1\dots N_k$):** Horizontal winds $u, v$, pressure/geopotential solver variable $P$ (FISL-P) or $q$ (FISL-H), hydrostatic geopotential perturbation $\phi'$, non-hydrostatic log-pressure deviation $q$ ($k=1\dots N_k+1$).
- **Thermodynamic levels ($z_t$, $k=1\dots N_k$):** Virtual temperature $T$, vertical velocity $w$, generalized vertical velocity $\dot{\zeta}$ (`zd`, with $\dot{\zeta}(0)=0$ for closed top and $\dot{\zeta}(N_k)=0$ at surface).
- **Surface ($k=N_k+1$):** Surface geopotential $\phi_s$ (`fis0`), log hydrostatic surface pressure $s = \ln(\pi_s / p_{\text{ref}})$ (and large-scale $s_l$ for SLEVE).

**Vertical Averaging & Differencing Weights (`ver_mod.F90`):**
Because $\Delta \zeta$ is non-uniform, GEM precomputes exact linear interpolation weights:
- $\Delta \zeta_m(k) = z_x(k) - z_x(k-1)$, $\Delta \zeta_t(k) = z_m(k+1) - z_m(k)$
- Thermo-to-momentum weights: `Ver_wpM_8`, `Ver_wmM_8`, `Ver_wpC_8`, `Ver_wmC_8`, `Ver_wpA_8`, `Ver_wmA_8`
- Momentum-to-thermo weights: `Ver_wp_8%t`, `Ver_wm_8%t` ($0.5/0.5$ interior, $1.0/0.0$ at $k=N_k$)
- Special bottom thermo-layer weights: `Ver_wpstar_8`, `Ver_wmstar_8` (non-trivial at $k=N_k$ because $z_t(N_k)$ is offset from the surface $z_x(N_k)$).

---

## 3. Two Vertical Coordinate Formulations

### 3.1 FISL-P: Log-Hydrostatic-Pressure Hybrid Coordinate (`DYNAMICS_FISL_P`)
Reference: Girard et al. (2014), *QJRMS*; `set_zeta.F90`, `fislp_rhs.F90`, `diag_fip.F90`, `diag_mu.F90`.

Let $\pi$ be the hydrostatic pressure and $\zeta = \ln \pi^*$ the terrain-following coordinate defined by:
$$\ln \pi(\lambda, \phi, \zeta, t) = A(\zeta) + B(\zeta)\, s(\lambda, \phi, t) + C(\zeta)\, s_l(\lambda, \phi, t)$$
where:
- $s = \ln(\pi_s / p_{\text{ref}})$ with $p_{\text{ref}} = 10^5\text{ Pa}$ (`Cstv_pref_8`)
- $s_l$ is the large-scale surface log-pressure component when SLEVE (`Schm_sleve_L`) is enabled (otherwise $C \equiv 0$)
- $A(\zeta) \equiv \zeta$ (`Ver_z_8%m`, `Ver_z_8%t`), $B(z_{\text{top}}) = 0$, $B(z_{\text{srf}}) = 1$
- Non-hydrostatic pressure perturbation: $q = \ln(p / \pi)$ (so $q \equiv 0$ in hydrostatic mode `Dynamics_hydro_L = .true.`)
- Total log-pressure perturbation: $B s + C s_l + q$ (stored as `BsPq`)
- Reference isothermal basic state: $T_* = \text{Cstv\_Tstr\_8}$ (typically $240\text{ K}$), $\phi_*(\zeta) = -R_d T_* (\zeta - \zeta_{\text{srf}})$, so geopotential perturbation is $\phi' = \phi - \phi_*$.
- Ratio of vertical to gravitational acceleration (non-hydrostaticity):
  $$\mu = \frac{\partial p}{\partial \pi} - 1 = e^q \left(1 + \frac{\partial q / \partial \zeta}{1 + \frac{\partial B}{\partial \zeta} s + \frac{\partial C}{\partial \zeta} s_l}\right) - 1$$
  Implemented in `diag_mu.F90` ($\mu \equiv 0$ when hydrostatic).
- Hydrostatic/non-hydrostatic geopotential diagnostic (`diag_fip.F90`):
  $$\frac{\partial \phi'}{\partial \zeta} = -R_d \left[ T e^{-q}\left(1 + \frac{\partial B}{\partial \zeta} s + \frac{\partial C}{\partial \zeta} s_l\right) - T_* \right]$$
  integrated upward from $\phi'(N_k+1) = \phi_s$ (`fis0`).

**Continuous Governing Equations (FISL-P):**
1. **Horizontal Momentum:**
   $$\frac{d \mathbf{V}_H}{dt} + f \hat{\mathbf{k}} \times \mathbf{V}_H + \text{metric}(\mathbf{V}_H) + R_d T \nabla_\zeta(Bs + Cs_l + q) + (1 + \mu) \nabla_\zeta \phi' = \mathbf{F}_H$$
2. **Vertical Momentum (Non-Hydrostatic):**
   $$\frac{dw}{dt} - g \mu = 0$$
3. **Thermodynamic Equation:**
   $$\frac{d}{dt}\left[\ln\left(\frac{T}{T_*}\right) - \kappa (Bs + Cs_l + q)\right] - \kappa \dot{\zeta} = \frac{Q_{\text{phy}}}{T}$$
   where $\kappa = R_d / c_p$ (`cappa_8`).
4. **Continuity Equation:**
   $$\frac{d}{dt}\left[ Bs + Cs_l + \ln\left(1 + \frac{\partial B}{\partial \zeta} s + \frac{\partial C}{\partial \zeta} s_l\right) \right] + \nabla_\zeta \cdot \mathbf{V}_H + \frac{\partial \dot{\zeta}}{\partial \zeta} + \dot{\zeta} = 0$$
5. **Geopotential / Kinematic Relation:**
   $$\frac{d \phi'}{dt} - R_d T_* \dot{\zeta} - g w = 0$$

**Combined Elliptic Variable ($P$):**
$$P \equiv \phi' + R_d T_* (B s + C s_l + q)$$
Notice how clean this is: the linearized horizontal pressure gradient is simply $\nabla_\zeta P$, and the surface boundary condition relates $s = \frac{P(N_k+1) - \phi_s}{R_d T_*} - q(N_k+1)$!

---

### 3.2 FISL-H: Height-Based Hybrid Terrain-Following Coordinate (`DYNAMICS_FISL_H`)
Reference: Husain et al. (2019), *QJRMS*; `fislh_hybrid.F90`, `fislh_rhs.F90`, `fislh_pre.F90`, `fislh_nli.F90`, `fislh_bac.F90`, `vertical_metric.F90`.

Here the vertical coordinate $\zeta$ is a Gal-Chen / SLEVE height coordinate:
$$z(\lambda, \phi, \zeta) = \zeta + B(\zeta)\, h_s(\lambda, \phi) + C(\zeta)\, h_{sl}(\lambda, \phi)$$
with time-independent geometric metric factors stored in `GVM` (`metric_mod.F90`):
- Vertical Jacobian: $J_z = \frac{\partial z}{\partial \zeta}$ (`mc_iJz_8` = $1/J_z$, `mc_logJz_8` = $\ln J_z$)
- Terrain slopes: $J_x = \frac{\partial z}{\partial x}$, $J_y = \frac{\partial z}{\partial y}$ (`mc_Jx_8`, `mc_Jy_8`)
- Divergence metric terms: $I_x = \frac{1}{J_z}\frac{\partial J_z}{\partial x}$, $I_y = \frac{1}{J_z}\frac{\partial J_z}{\partial y}$, $I_z = \frac{1}{J_z}\frac{\partial J_z}{\partial \zeta}$ (`mc_Ix_8`, `mc_Iy_8`, `mc_Iz_8`)
- Prognostic pressure variable: $q = R_d T_* \ln(p / p_*)$ where $p_*(z) = p_{\text{ref}} e^{-g z / (R_d T_*)}$ is the isothermal basic-state pressure.

**Key Difference from FISL-P:**
- Horizontal pressure gradient includes the terrain-slope metric term:
  $$\frac{T}{T_*} \left( \frac{\partial q}{\partial x} - J_x \frac{1}{J_z}\frac{\partial q}{\partial \zeta} \right)$$
- Vertical momentum equation directly uses the vertical gradient of $q$:
  $$\frac{dw}{dt} + \frac{T}{T_*}\frac{1}{J_z}\frac{\partial q}{\partial \zeta} - g\left(\frac{T}{T_*} - 1\right) = 0$$
- When `FISLH_LHS_metric_L = .true.`, the metric cross-terms are included **implicitly** on the LHS of the elliptic problem, producing a **15-point 3D stencil** (`matvec_hlt.F90`) that requires the 3D iterative FGMRES solver (`ITERATIVE_3D`). When `.false.`, metric cross-terms are lagged in `NLI` and the LHS remains a separable 7-point operator.

---

## 4. Two-Time-Level Semi-Implicit Semi-Lagrangian (SISL) Time Discretization

Reference: `set_params.F90`, `tstpdyn.F90`, `fislp_rhs.F90`, `pre.F90`, `nli.F90`, `bac.F90`.

For a prognostic equation written as $\frac{dF}{dt} + G = 0$, GEM applies an **off-centered Crank-Nicolson** discretization along the Lagrangian trajectory from departure point $D$ at time $t_1 = t^n$ to arrival point $A$ at time $t_0 = t^{n+1}$:

$$\frac{F_A^{n+1} - F_D^n}{\Delta t} + b_A G_A^{n+1} + (1 - b_A) G_D^n = 0$$

Dividing by $b_A$ defines the fundamental GEM time-stepping constants (`set_params.F90`):
$$\tau = b_A \Delta t, \qquad \tau^{-1} = \frac{1}{b_A \Delta t} \;\;(\text{Cstv\_invT\_8}), \qquad \beta = \frac{1 - b_A}{b_A} \;\;(\text{Cstv\_Beta\_8})$$
*(GEM allows separate off-centering weights $b_A$, $b_{A,m}$, $b_{A,\text{nh}}$ for thermodynamic/continuity, horizontal momentum, and non-hydrostatic vertical equations; default $b_A \approx 0.6$ for mild acoustic/gravity-wave damping.)*

Rearranging places all unknown $(n+1)$ terms on the LHS and known $(n)$ terms on the RHS:
$$\underbrace{\frac{F_A^{n+1}}{\tau} + G_A^{n+1}}_{\text{Arrival } (t_0)} = \underbrace{\left[\frac{F^n}{\tau} - \beta G^n\right]_D}_{\text{Advected RHS } R}$$

Next, the arrival operator is split into a **constant-coefficient linear operator** $\mathcal{L}$ (around isothermal $T_*$) and a **nonlinear residual** $\mathcal{N}$:
$$\mathcal{L}(\mathbf{X}^{n+1}) = R - \mathcal{N}(\mathbf{X}^{n+1})$$

This nonlinear system is solved via two nested fixed-point loops in `dynstep.F90` / `tstpdyn.F90`:
1. **Outer Crank-Nicolson loop** (`icn = 1 .. Schm_itcn`, typically 2): Recomputes Semi-Lagrangian trajectories using updated arrival winds $\mathbf{V}^{n+1}$, re-interpolates the departure RHS $R = [\text{ORHS}]_D$, and re-runs `PRE`.
2. **Inner Nonlinear Helmholtz loop** (`iln = 1 .. Schm_itnlh`, typically 2): Evaluates nonlinear terms $\mathcal{N}(\mathbf{X}^{(m)})$ (`NLI`), solves the 3D linear Helmholtz equation (`SOL`), and back-substitutes (`BAC`) to obtain $\mathbf{X}^{(m+1)}$.

---

## 5. The Six Core Stages of `tstpdyn` (FISL-P)

| Stage | Fortran Routine | Inputs | Outputs | Mathematical Operation |
| :--- | :--- | :--- | :--- | :--- |
| **1. RHS** | `fislp_rhs.F90` | `ut1, vt1, wt1, tt1, st1, zdt1, qt1, sls, fis0` | `orhsu, orhsv, orhsc, orhst, orhsw, orhsf` | Compute $R^n = F^n/\tau - \beta G^n$ at time $t_1$ + optional split physics tendencies |
| **2. ADZ** | `adz_main.F90` | `orhsu..orhsf` (with wide SL halo), winds at $t_1, t_0$ | `rhsu, rhsv, rhsc, rhst, rhsw, rhsf` | Iterative trajectory search (`adz_traject`) + 3D tricubic Lagrange interpolation (`adz_tricub_hlt`) at departure points $(x_D, y_D, z_D)$ |
| **3. PRE** | `pre.F90` | `rhsu..rhsf`, `fis0` | Linear combined `rhsc`, `rhst`, `rhsf`, `rhsb` | Algebraic elimination of $(u, v, w, T, \dot{\zeta}, s)$ into linear RHS of the 3D Helmholtz equation for $P$ |
| **4. NLI** | `nli.F90` | Current iterate `ut0..qt0`, `rhsc` | `nl_u..nl_f`, `rhs_sol` | Compute nonlinear deviations $\mathcal{N}(\mathbf{X}^{(m)})$, apply identical elimination as `PRE`, assemble `rhs_sol` $= a^2 (R_P - N_P)$ |
| **5. SOL** | `sol_main.F90` | `rhs_sol` (`float64`) | `lhs_sol` $= P$ (`float64`) | Solve $(\nabla_H^2 + \mathcal{L}_z) P = \text{rhs\_sol}$ via `DIRECT` or `ITERATIVE_3D` |
| **6. BAC** | `bac.F90` | `lhs_sol` ($P$), `rhs*`, `nl_*` | Updated `ut0, vt0, wt0, tt0, st0, zdt0, qt0` | Back-substitute $P$ to recover $P_{\text{top}}, P_{\text{srf}} \to w \to q \to (u, v) \to s \to \dot{\zeta} \to \phi' \to T$ |

### 5.1 Semi-Lagrangian Trajectories & Interpolation (`adz_traject.F90`)
For each arrival grid point $(i, j, k)$, the departure point $(x_D, y_D, z_D)$ satisfies:
$$x_D = x_A - \frac{\Delta t_D\, u(x_D, y_D, z_D, t_1) + \Delta t_A\, u(x_A, y_A, z_A, t_0)}{\Delta \lambda}$$
$$y_D = y_A - \frac{\Delta t_D\, v(x_D, y_D, z_D, t_1) + \Delta t_A\, v(x_A, y_A, z_A, t_0)}{\Delta \phi}$$
$$z_D = \text{clamp}\Big(z_A - \Delta t_{zD}\, \dot{\zeta}(x_D, y_D, z_D, t_1) - \Delta t_{zA}\, \dot{\zeta}(x_A, y_A, z_A, t_0),\; z_{\min},\; z_{\max}\Big)$$
Solved by `Adz_niter` (typically 2) fixed-point iterations using **trilinear** interpolation (`tricublin_zyx3_n`) of the departure winds, followed by 3D **tricubic Lagrange** interpolation (`turbo_tricublin.c` / `adz_interp_hlt`) of the six RHS fields onto staggered $U, V, Q, T$ departure positions.

### 5.2 The 3D Elliptic Helmholtz Problem (`set_oprz.F90`, `sol_main.F90`)
After eliminating all other prognostic variables, GEM solves a 3D Helmholtz-like linear system for $P$ (FISL-P) or $q$ (FISL-H):
$$\left( a^2 \nabla_H^2 + \mathcal{L}_z \right) P = \text{rhs\_sol}$$
where $\mathcal{L}_z$ is a non-symmetric tridiagonal $N_k \times N_k$ vertical operator assembled in `set_oprz.F90` from three tridiagonal pieces (`Opr_opszp2_8`, `Opr_opszpl_8`, `Opr_opszpm_8`) encoding second/first vertical derivatives, averaging, non-hydrostatic acoustic parameter $\epsilon = \frac{1}{g \tau \tau_{\text{nh}}}$ (`epsi_8`), $\gamma = \frac{1}{\kappa + \epsilon}$ (`gama_8`), and top/bottom boundary conditions.

GEM provides two solver backends (`Sol_type_S`):
1. **`DIRECT`** (`sol_direct.F90`): Diagonalizes $\mathcal{L}_z = V \Lambda V^{-1}$ via precomputed vertical eigenvectors (`Opr_lzevec_8`, `Opr_zevec_8`, computed in `preverln.F90`), decoupling the 3D problem into $N_k$ independent 2D horizontal Helmholtz problems solved via 1D FFT in $\lambda$ + tridiagonal Thomas solve in $\phi$ (with Schwarz outer iterations for Yin-Yang).
2. **`ITERATIVE_3D`** (`sol_iterative3d.F90`, `sol_fgmres.F90`, `pre_jacobi_hlt.F90`): Flexible GMRES (`FGMRES`) in `float64` using:
   - Matrix-vector product `matvec_p` (7-point stencil) or `matvec_hlt` (15-point stencil when `FISLH_LHS_metric_L = .true.`), with Yin-Yang cubic boundary exchange inside every matvec.
   - Preconditioner `pre_jacobi_hlt`: 3D additive-Schwarz Block-Jacobi preconditioner that solves the local separable problem on each tile/subdomain via vertical eigenmode projection (`dgemm`), horizontal $x$-eigenvector projection (`dgemm`), tridiagonal Thomas solve in $y$, and inverse projections.

---

## 6. Post-Step Stabilization, Conservation & Diffusion

1. **Global Dry-Air Mass Conservation (`psadj_init.F90`, `psadj_hlt.F90`):** Computes global dry-air mass before and after the dynamical step and applies a tiny uniform correction to surface pressure $s$ so total dry mass is conserved to machine precision.
2. **Tracer Advection & Conservation (`adz_tracers.F90`, `Bermejo_Conde.F90`, `ILMC_LAM.F90`):** Tracers are advected with tricubic SL + optional quasi-monotone clipping (`bicubHQV_lin_mono`) and mass-conserving fixers (Bermejo-Conde or ILMC).
3. **Horizontal Diffusion & Sponge (`hzd_main.F90`):**
   - Explicit $\nabla^{2n}$ (typically $\nabla^4$ or $\nabla^6$) background diffusion on $u, v, w, \dot{\zeta}, \theta$, and selected tracers.
   - Optional 3D Smagorinsky eddy viscosity (`hzd_smago_main.F90`).
   - Top-of-model vertical sponge (`Vspng_nk` levels) and equatorial sponge (`eqspng_drv.F90`) to damp upward-propagating gravity waves.
