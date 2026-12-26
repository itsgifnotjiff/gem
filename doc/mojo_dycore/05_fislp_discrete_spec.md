# 05 — Exact Discrete `FISL-P` Specification (Line-by-Line Reference)

This document is the **exact discrete mathematical specification** of GEM 5.2's `DYNAMICS_FISL_P` kernel, mapped 1-to-1 to the Fortran source in `src/gemdyn/src/base/`. Every weight, index, sign, boundary condition, and `float32`/`float64` rule is written explicitly so Mojo/MAX kernels and the pure-NumPy reference stepper ([validation/gem_val/canonical/fislp_step.py](../../validation/gem_val/canonical/fislp_step.py)) match Fortran GEM without guesswork.

---

## 1. Index Conventions & Discrete Operators

In Fortran GEM, 3D arrays are `(i, j, k)` with `1`-based indices `i = 1..l_ni`, `j = 1..l_nj`, `k = 1..G_nk` ($k=1$ at model top, $k=N_k$ near surface, $k=N_k+1$ at surface). In Mojo / `gem_val`, arrays are row-major `(k, j, i)` with `0`-based indices `k = 0..nk-1`. Below, `km = max(k - 1, 1)` (1-based) or `max(k - 1, 0)` (0-based).

### Horizontal C-Grid Operators (`geomh_mod.F90`, `set_geomh.F90`)
- Zonal difference at $U$-point $(i+\tfrac{1}{2}, j)$:
  $$(\delta_x \psi)_{i,j} = (\psi_{i+1,j} - \psi_{i,j}) \cdot \text{invDXMu}(j)$$
- Meridional difference at $V$-point $(i, j+\tfrac{1}{2})$:
  $$(\delta_y \psi)_{i,j} = (\psi_{i,j+1} - \psi_{i,j}) \cdot \text{invDYMv}(j)$$
- Horizontal divergence at Mass ($Q$) point $(i, j)$:
  $$(\nabla_H \cdot \mathbf{V})_{i,j,k} = (u_{i,j,k} - u_{i-1,j,k})\,\text{invDXM}(j) + \big(v_{i,j,k}\,\text{cyM}(j) - v_{i,j-1,k}\,\text{cyM}(j-1)\big)\,\text{invDYM}(j)$$
- 4-point wind averages onto staggered points:
  $$\bar{v}^{xy}_{i,j,k} = \tfrac{1}{4}(v_{i,j,k} + v_{i,j-1,k} + v_{i+1,j,k} + v_{i+1,j-1,k}) \quad \text{(at } U\text{-point)}$$
  $$\bar{u}^{xy}_{i,j,k} = \tfrac{1}{4}(u_{i,j,k} + u_{i-1,j,k} + u_{i,j+1,k} + u_{i-1,j+1,k}) \quad \text{(at } V\text{-point)}$$

### Vertical Charney-Phillips Operators (`set_zeta.F90`, `ver_mod.F90`)
- Thermo-to-momentum average at level $k$:
  $$\overline{\psi}^{zM}_k = w_{pM}(k)\,\psi_k + w_{mM}(k)\,\psi_{km}$$
- Momentum-to-thermo special average at level $k$ (accounts for offset bottom thermo level $z_t(N_k)$):
  $$\psi^{*}_{k} = w_{p*}(k)\,\psi_{k+1} + w_{m*}(k)\,\tfrac{1}{2}(\psi_k + \psi_{km}), \qquad \overline{\psi}^{zT}_k = w_{p,t}(k)\,\psi^{*}_k + w_{m,t}(k)\,\psi_k$$
- Thermo-to-momentum special average for $\dot{\zeta}$ at level $k$:
  $$\overline{\dot{\zeta}}^{z*}_k = w_{p*}(k)\,\dot{\zeta}_k + w_{m*}(k)\,\dot{\zeta}_{km}$$

---

## 2. Exact Timestep & Elliptic Constants (`set_params.F90`, `set_dync.F90`)

Given timestep $\Delta t$ (`Cstv_dt_8`), off-centering weights $b_A, b_{A,m}, b_{A,\text{nh}}$ (default $0.6$), and reference temperature $T_*$ (`Cstv_Tstr_8`, default $240\text{ K}$):

$$\tau = b_A \Delta t, \quad \tau^{-1} = \frac{1}{\tau}, \quad \beta = \frac{1 - b_A}{b_A} \qquad (\text{analogously for } \tau_m, \tau_{\text{nh}}, \beta_m, \beta_{\text{nh}})$$

$$\text{igt} = \begin{cases} 0 & \text{hydrostatic} \\ \tau^{-1}/g & \text{non-hydrostatic} \end{cases}, \qquad \text{igt}_2 = \text{igt} \cdot \frac{\tau_{\text{nh}}^{-1}}{g}$$

$$\epsilon = R_d T_* \,\text{igt}_2, \qquad \gamma = \frac{\tau^{-1}\tau_m^{-1}}{R_d T_* (\kappa + \epsilon)}, \qquad \text{bar}_1 = \begin{cases} 0 & \text{autobar} \\ 1 & \text{otherwise} \end{cases}$$

**Closed-surface lower boundary coefficients (`set_dync.F90` lines 113–128):**
$$c_{ss} = \frac{1}{\gamma\,(\Delta\zeta_t(N_k)^{-1} + \kappa\,w_{p*}(N_k))}$$
$$w_2 = w_{m*}(N_k)\,\gamma\,\Delta\zeta_t(N_k-1)^{-1}, \qquad \alpha_s = c_{ss}\big(\gamma\Delta\zeta_t(N_k)^{-1} + w_2\big), \qquad \beta_s = -c_{ss}\,w_2$$
$$c_{ssp} = c_{ss}\left[\frac{\gamma\Delta\zeta_t(N_k)^{-1}(\Delta\zeta_m(N_k)^{-1} + w_{p,m}(N_k))}{w_{p*}(N_k)} - \gamma\epsilon\big((1-\kappa)w_{p,m}(N_k) + \Delta\zeta_m(N_k)^{-1} - w_{pA}(N_k)\Delta\zeta_t(N_k)^{-1}\big)\right]$$

---

## 3. Stage-by-Stage Discrete Equations

### Stage 0: Diagnostic Geopotential & Non-Hydrostatic Ratio (`diag_fip.F90`, `diag_mu.F90`)
1. **`diag_fip` (upward recurrence $k = N_k \to 1$, `float64` accumulation):**
   $$\phi'_{N_k+1} = \phi_s \quad (\text{fis0})$$
   $$\phi'_k = \phi'_{k+1} + R_d \Delta\zeta_t(k)\left[T_k e^{-\bar{q}_k}\big(1 + B'_t(k) s + C'_t(k) s_l\big) - T_*\right]$$
   where $\bar{q}_k = 0$ if hydrostatic, else $\bar{q}_k = w_{p,t}(k)\big(w_{p*}(k)q_{k+1} + \tfrac{1}{2}w_{m*}(k)(q_k + q_{km})\big) + w_{m,t}(k)\,q_k\,\text{onezero}(k)$.
2. **`diag_mu` (0 if hydrostatic):**
   $$\mu_k = e^{\bar{q}_k}\left(1 + \frac{\Delta\zeta_t(k)^{-1}(q_{k+1} - q_k)}{1 + B'_t(k) s + C'_t(k) s_l}\right) - 1$$
3. **Total log-pressure perturbation:**
   $$\text{BsPq}_k = B_m(k)\,s + C_m(k)\,s_l + q_k \qquad (k = 1 \dots N_k+1)$$

---

### Stage 1: Explicit Right-Hand Sides (`fislp_rhs.F90`)
Evaluated at time $t_1$ (`ut1, vt1, wt1, tt1, st1, zdt1, qt1`):

1. **Zonal & Meridional Momentum (`orhsu`, `orhsv`):**
   $$R_u = \tau_m^{-1} u - \beta_m\Big[ R_d \overline{\overline{T}^{zM}}^x \delta_x(\text{BsPq}) + (1 + \overline{\overline{\mu}^{zM}}^x)\delta_x \phi' - \big(f_u + \tfrac{\tan\phi}{a} u\big)\bar{v}^{xy}\Big] + \frac{1 - c_{\text{plm}}}{b_{A,m}} F_{u,\text{phy}}$$
   $$R_v = \tau_m^{-1} v - \beta_m\Big[ R_d \overline{\overline{T}^{zM}}^y \delta_y(\text{BsPq}) + (1 + \overline{\overline{\mu}^{zM}}^y)\delta_y \phi' + \big(f_v + \tfrac{\tan\phi_v}{a} \bar{u}^{xy}\big)\bar{u}^{xy}\Big] + \frac{1 - c_{\text{plm}}}{b_{A,m}} F_{v,\text{phy}}$$
2. **Thermodynamic (`orhst`):**
   $$R_t = \tau^{-1}\Big(\ln\frac{T}{T_*} - \text{bar}_1\,\kappa\,\overline{\text{BsPq}}^{zT}\Big) + \beta\,\kappa\,\overline{\dot{\zeta}}^{z*} + \frac{1 - c_{\text{plt}}}{b_A}\frac{F_{T,\text{phy}}}{T}$$
3. **Continuity (`orhsc`):**
   $$D_{\text{3D}} = (\nabla_H \cdot \mathbf{V})_k + \big(\dot{\zeta}_k - \text{onezero}(k)\dot{\zeta}_{km}\big)\Delta\zeta_m(k)^{-1} + w_{pC}(k)\dot{\zeta}_k + w_{mC}(k)\text{onezero}(k)\dot{\zeta}_{km}$$
   $$R_c = \tau^{-1}\Big[\text{bar}_1\big(B_m(k) s + C_m(k) s_l\big) + \ln\big(1 + B'_m(k) s + C'_m(k) s_l\big)\Big] - \beta\,D_{\text{3D}}$$
4. **Vertical Momentum (`orhsw`, non-hydrostatic only) & Geopotential (`orhsf`):**
   $$R_w = \tau_{\text{nh}}^{-1} w + \beta_{\text{nh}}\,g\,\mu, \qquad R_f = \tau^{-1}\overline{\phi'}^{zT} + \beta R_d T_*\,\overline{\dot{\zeta}}^{z*} + \beta\,g\,w$$

---

### Stage 2: Semi-Lagrangian Advection (`adz_traject.F90`, `adz_main.F90`)
1. Solve departure points $(x_D, y_D, z_D)$ at mass ($Q$) points by `Adz_niter` (2) fixed-point iterations using trilinear wind interpolation (`tricublin_zyx3_n`) and $O(1)$ vertical cell search (`adz_search_m`).
2. Interpolate departure points to staggered $U, V, T$ positions (`adz_interp_traj.F90`).
3. Interpolate `orhsu..orhsf` at departure points using 3D tricubic Lagrange (`adz_tricub_hlt`) to produce arrival RHS `rhsu..rhsf`.

---

### Stage 3: Linear Elimination (`pre.F90`)
All intermediates accumulated in **`float64`**:
1. Combine continuity + $w$ + horizontal momentum divergence:
   $$R_c' = R_c - \text{igt}\big(w_{pA}(k) R_{w,k} + w_{mA}(k)\text{onezero}(k) R_{w,km}\big)$$
   $$R_c'' = \nabla_H \cdot (R_u, R_v) - \tau_m^{-1} R_c'$$
2. Combine thermodynamic, $w$, and geopotential RHS with $w_1 = \kappa/(R_d T_*)$ and $w_2 = \tau_m^{-1}/(\kappa + \epsilon)$:
   $$w_{rt} = R_t + \text{igt}\,R_w, \qquad R_t'' = w_2 (w_{rt} + \text{igt}_2 R_f), \qquad R_f'' = w_2 (w_{rt} - w_1 R_f)$$
   Adjust bottom thermo level: $R_t'''(N_k) = \big(R_t''(N_k) - w_{m*}(N_k) R_t''(N_k-1)\big) / w_{p*}(N_k)$.
3. Assemble linear Helmholtz RHS $R_P$ (stored in `rhsc`):
   $$R_P(k) = R_c''(k) - \text{bar}_0 \phi_s - \text{bar}_1\Big[(\Delta\zeta_m^{-1} + w_{p,m}) R_t''(k) - (\Delta\zeta_m^{-1} - w_{m,m})\text{onezero}(k) R_t''(km) + \epsilon\big(w_{pA} R_f''(k) + w_{mA}\text{onezero}(k) R_f''(km)\big)\Big]$$
4. Apply lower boundary condition at $k = N_k$:
   $$R_t''(N_k) \leftarrow w_{p*}(N_k)\left(R_t'''(N_k) - \frac{\tau^{-1}\tau_m^{-1}}{R_d T_*}\phi_s\right), \qquad R_P(N_k) \leftarrow R_P(N_k) + c_{ssp}\,R_t''(N_k)$$

---

### Stage 4: Nonlinear Deviation & Elliptic RHS Assembly (`nli.F90`)
Evaluated at current iterate `ut0..qt0` inside `iln = 1..Schm_itnlh`:
1. **Horizontal momentum nonlinearities ($N_u, N_v$):** Same pressure-gradient + Coriolis + curvature terms as `fislp_rhs`, with $T \to (T - T_*)$ and $(1 + \mu) \to \mu$ (subtracting the linearized $\nabla_H P$ already on the LHS).
2. **Vertical / thermo nonlinearities ($N_w, N_t, N_f$):**
   $$\mu_{\text{lin}} = \Delta\zeta_t(k)^{-1}(q_{k+1} - q_k) + \bar{q}_k, \qquad N_w = -g(\mu - \mu_{\text{lin}}), \qquad N_f = 0$$
   $$N_t = \tau^{-1}\left[\ln\frac{T}{T_*} + \frac{\Delta\zeta_t(k)^{-1}}{R_d T_*}\Big((\phi'_{k+1} + R_d T_* \text{BsPq}_{k+1}) - (\phi'_k + R_d T_* \text{BsPq}_k)\Big) - \mu_{\text{lin}}\right]$$
   Apply the exact same $N_t'', N_f''$ and bottom-level $w_{p*}(N_k)$ elimination as `pre.F90`.
3. **Continuity nonlinearity ($N_c$):**
   $$N_c = \tau^{-1}\Big[\ln(1 + B'_m s + C'_m s_l) + \big(\text{bar}_1(B_m - B_{zz}) - B'_m\big)s + \big(\text{bar}_1(C_m - C_{zz}) - C'_m\big)s_l\Big] + (w_{pC} - w_{p,m})\dot{\zeta}_k + (w_{mC} - w_{m,m})\text{onezero}(k)\dot{\zeta}_{km}$$
4. **Full Helmholtz RHS (`rhs_sol`, `float64`):**
   $$\text{rhs\_sol}(k) = a^2\Big(R_P(k) - N_P(k)\Big)$$
   with bottom BC $\text{rhs\_sol}(N_k) \leftarrow \text{rhs\_sol}(N_k) - a^2 c_{ssp}\,N_t''(N_k)$.

---

### Stage 5: 3D Helmholtz Solve (`sol_main.F90`, `set_oprz.F90`)
Solve in **`float64`** for $P = \text{lhs\_sol}$ ($k = 1\dots N_k$):
$$\Big(a^2 \nabla_H^2 + \mathcal{L}_z\Big) P = \text{rhs\_sol}$$
where $\mathcal{L}_z = \text{opszp2} + \text{opszpl} - \text{opszpm} - \text{bar}_0 I$ (tridiagonal $N_k \times N_k$ from `set_oprz.F90`, scaled by `Cstv_hco0_8 = a^2` on the horizontal term).

---

### Stage 6: Back-Substitution (`bac.F90`)
Exact sequential dependency order (do not reorder):
1. **Surface $P$:** $P_{N_k+1} = \alpha_s P_{N_k} + \beta_s P_{N_k-1} - c_{ss}(R_t''(N_k) - N_t''(N_k))$.
2. **Vertical velocity $w$:**
   $$w_k = \frac{\tau_m R_d T_*}{g}\left[R_f''(k) - N_f''(k) + \gamma\Big(\Delta\zeta_t(k)^{-1}(P_{k+1} - P_k) + \kappa\,\overline{P}^{zT}_k\Big)\right]$$
3. **Non-hydrostatic $q$ (downward 2-step recurrence $k = 1 \to N_k$, skipped if hydrostatic):**
   $$q_{k+1} = -w_3 q_{km} + w_2 q_k - w_1\big(R_w(k) - N_w(k) - \tau_{\text{nh}}^{-1} w_k\big)$$
   with $w_4 = (1 + w_{p,t} w_{p*} \Delta\zeta_t)^{-1}$, $w_3 = \tfrac{1}{2} w_{p,t} w_{m*} \Delta\zeta_t w_4$, $w_2 = \big(1 - (w_{m,t} + \tfrac{1}{2} w_{p,t} w_{m*})\Delta\zeta_t\big) w_4$, $w_1 = (\Delta\zeta_t / g) w_4$.
4. **Horizontal winds $(u, v)$:**
   $$u = \tau_m\big(R_u - N_u - \delta_x P\big), \qquad v = \tau_m\big(R_v - N_v - \delta_y P\big)$$
5. **Surface log-pressure $s$:**
   $$s = \frac{P_{N_k+1} - \phi_s}{R_d T_*} - q_{N_k+1}$$
6. **Generalized vertical velocity $\dot{\zeta}$ ($k = 1\dots N_k-1$, $\dot{\zeta}_{N_k} = 0$):**
   $$\dot{\zeta}_k = -\tau_m\Big(R_t''(k) - N_t''(k) + \gamma\Delta\zeta_t(k)^{-1}(P_{k+1} - P_k) - \gamma\epsilon\,\bar{P}_k\Big) - \tau^{-1}\text{bar}_1\big(B_t(k) s + C_t(k) s_l + \bar{q}_k\big)$$
7. **Geopotential perturbation $\phi'$ & Virtual Temperature $T$:**
   $$\phi'_k = P_k - R_d T_*(B_m(k) s + C_m(k) s_l + q_k), \qquad \phi'_{N_k+1} = \phi_s$$
   $$T_k = \frac{T_* - (\Delta\zeta_t(k)^{-1}/R_d)(\phi'_{k+1} - \phi'_k)}{e^{-\bar{q}_k}(1 + B'_t(k) s + C'_t(k) s_l)}$$
