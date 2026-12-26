"""Executable pure-NumPy float64 reference implementation of a GEM FISL-P timestep.

Implements the exact discrete algebraic equations documented in
`doc/mojo_dycore/05_fislp_discrete_spec.md` on a doubly-periodic Cartesian
(f-plane or non-rotating) C-grid domain:
  fislp_rhs -> adz_trilinear -> fislp_pre -> [fislp_nli -> solve_helmholtz -> fislp_bac]

Purpose:
  1. Prove the discrete formalization is algebraically self-consistent before
     porting kernels to Mojo/MAX.
  2. Provide an immediate, human-readable float64 oracle for rest-state
     invariance, Helmholtz residual, and 2D/3D Thermal Bubble tests.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .grid_spec import (
    CAPPA,
    GRAV,
    RGASD,
    VerticalGridSpec,
    VerticalOperatorsSpec,
    diag_fip_fislp,
    diag_mu_fislp,
)


@dataclass
class FISLPState:
    """Prognostic state for GEM FISL-P in canonical C-order (k, j, i)."""

    u: np.ndarray     # (nk, nj, ni)
    v: np.ndarray     # (nk, nj, ni)
    w: np.ndarray     # (nk, nj, ni)
    t: np.ndarray     # (nk, nj, ni)
    zd: np.ndarray    # (nk, nj, ni)
    s: np.ndarray     # (nj, ni)
    sl: np.ndarray    # (nj, ni)
    q: np.ndarray     # (nk+1, nj, ni)
    fis0: np.ndarray  # (nj, ni)

    def copy(self) -> "FISLPState":
        return FISLPState(
            u=self.u.copy(),
            v=self.v.copy(),
            w=self.w.copy(),
            t=self.t.copy(),
            zd=self.zd.copy(),
            s=self.s.copy(),
            sl=self.sl.copy(),
            q=self.q.copy(),
            fis0=self.fis0.copy(),
        )


def _dx_u(f: np.ndarray, inv_dx: float) -> np.ndarray:
    """Zonal difference (f[i+1] - f[i]) * inv_dx on periodic x."""
    return (np.roll(f, -1, axis=-1) - f) * inv_dx


def _dy_v(f: np.ndarray, inv_dy: float) -> np.ndarray:
    """Meridional difference (f[j+1] - f[j]) * inv_dy on periodic y."""
    return (np.roll(f, -1, axis=-2) - f) * inv_dy


def _div_h(u: np.ndarray, v: np.ndarray, inv_dx: float, inv_dy: float) -> np.ndarray:
    """Horizontal C-grid divergence at Q-points on periodic (y, x)."""
    return (u - np.roll(u, 1, axis=-1)) * inv_dx + (v - np.roll(v, 1, axis=-2)) * inv_dy


def _avg_x_u(f: np.ndarray) -> np.ndarray:
    return 0.5 * (f + np.roll(f, -1, axis=-1))


def _avg_y_v(f: np.ndarray) -> np.ndarray:
    return 0.5 * (f + np.roll(f, -1, axis=-2))


def _bar_zM(f: np.ndarray, vg: VerticalGridSpec) -> np.ndarray:
    nk = vg.nk
    out = np.empty_like(f)
    for k in range(nk):
        km = max(k - 1, 0)
        out[k] = vg.wp_M[k] * f[k] + vg.wm_M[k] * f[km]
    return out


def _bar_zT_special(f_full: np.ndarray, vg: VerticalGridSpec) -> np.ndarray:
    """Special momentum-to-thermo average (fislp_rhs.F90 lines 183-184)."""
    nk = vg.nk
    out = np.empty((nk,) + f_full.shape[1:], dtype=np.float64)
    for k in range(nk):
        km = max(k - 1, 0)
        w1 = vg.wpstar[k] * f_full[k + 1] + vg.wmstar[k] * 0.5 * (f_full[k] + f_full[km])
        out[k] = vg.wp_t[k] * w1 + vg.wm_t[k] * f_full[k]
    return out


def _bar_zstar(zd: np.ndarray, vg: VerticalGridSpec) -> np.ndarray:
    nk = vg.nk
    out = np.empty_like(zd)
    for k in range(nk):
        km = max(k - 1, 0)
        out[k] = vg.wpstar[k] * zd[k] + vg.wmstar[k] * zd[km]
    return out


def fislp_rhs(
    st: FISLPState,
    vg: VerticalGridSpec,
    vops: VerticalOperatorsSpec,
    inv_dx: float,
    inv_dy: float,
    tstr: float = 240.0,
    hydrostatic: bool = False,
) -> dict[str, np.ndarray]:
    """Compute explicit RHS (Ru, Rv, Rc, Rt, Rw, Rf) matching fislp_rhs.F90."""
    nk, nj, ni = st.u.shape
    fi = diag_fip_fislp(vg, st.s, st.sl, st.t, st.q, st.fis0, tstr=tstr, hydrostatic=hydrostatic)
    mu = np.zeros_like(st.u) if hydrostatic else diag_mu_fislp(vg, st.q, st.s, st.sl)

    bspq = vg.b_m[:, None, None] * st.s[None, :, :] + vg.c_m[:, None, None] * st.sl[None, :, :] + st.q

    t_z = _bar_zM(st.t, vg)
    mu_z = _bar_zM(mu, vg)

    ru = vops.inv_t * st.u - vops.beta * (
        RGASD * _avg_x_u(t_z) * _dx_u(bspq[:nk], inv_dx)
        + (1.0 + _avg_x_u(mu_z)) * _dx_u(fi[:nk], inv_dx)
    )
    rv = vops.inv_t * st.v - vops.beta * (
        RGASD * _avg_y_v(t_z) * _dy_v(bspq[:nk], inv_dy)
        + (1.0 + _avg_y_v(mu_z)) * _dy_v(fi[:nk], inv_dy)
    )

    bspq_barz = _bar_zT_special(bspq, vg)
    zd_star = _bar_zstar(st.zd, vg)
    rt = (
        vops.inv_t * (np.log(st.t / tstr) - vops.bar1 * CAPPA * bspq_barz)
        + vops.beta * CAPPA * zd_star
    )

    rc = np.empty_like(st.u)
    hdiv = _div_h(st.u, st.v, inv_dx, inv_dy)
    for k in range(nk):
        km = max(k - 1, 0)
        tdiv = (
            hdiv[k]
            + (st.zd[k] - vg.onezero[k] * st.zd[km]) * vg.idz_m[k]
            + vg.wp_C[k] * st.zd[k]
            + vg.wm_C[k] * vg.onezero[k] * st.zd[km]
        )
        log_m = np.log(1.0 + vg.dbdz_m[k] * st.s + vg.dcdz_m[k] * st.sl)
        rc[k] = (
            vops.inv_t * (vops.bar1 * (vg.b_m[k] * st.s + vg.c_m[k] * st.sl) + log_m)
            - vops.beta * tdiv
        )

    rw = np.zeros_like(st.w) if hydrostatic else (vops.inv_t * st.w + vops.beta * GRAV * mu)
    fi_barz = _bar_zT_special(fi, vg)
    rf = vops.inv_t * fi_barz + vops.beta * RGASD * tstr * zd_star + vops.beta * GRAV * st.w

    return {"ru": ru, "rv": rv, "rc": rc, "rt": rt, "rw": rw, "rf": rf}


def fislp_pre(
    rhs: dict[str, np.ndarray],
    fis0: np.ndarray,
    vg: VerticalGridSpec,
    vops: VerticalOperatorsSpec,
    inv_dx: float,
    inv_dy: float,
    tstr: float = 240.0,
) -> dict[str, np.ndarray]:
    """Linear algebraic elimination into Helmholtz RHS (pre.F90)."""
    nk = vg.nk
    ru, rv, rw = rhs["ru"], rhs["rv"], rhs["rw"]
    rc = rhs["rc"].copy()
    rt = rhs["rt"].copy()
    rf = rhs["rf"].copy()

    rdiv = _div_h(ru, rv, inv_dx, inv_dy)
    for k in range(nk):
        km = max(k - 1, 0)
        rc[k] = rc[k] - vops.igt * (vg.wp_A[k] * rw[k] + vg.wm_A[k] * vg.onezero[k] * rw[km])
        rc[k] = rdiv[k] - rc[k] / vops.tau

    w1 = CAPPA / (RGASD * tstr)
    w2 = vops.inv_t / (CAPPA + vops.epsi)
    w_rt = rt + vops.igt * rw
    rt = w2 * (w_rt + vops.igt2 * rf)
    rf = w2 * (w_rt - w1 * rf)

    rt[-1] = (rt[-1] - vg.wmstar[-1] * rt[-2]) / vg.wpstar[-1]

    rp = np.empty_like(rc)
    for k in range(nk):
        km = max(k - 1, 0)
        c1 = (vg.idz_m[k] + vg.wp_m[k]) * vops.bar1
        c2 = (vg.idz_m[k] - vg.wm_m[k]) * vg.onezero[k] * vops.bar1
        c3 = vg.wp_A[k] * vops.epsi * vops.bar1
        c4 = vg.wm_A[k] * vops.epsi * vg.onezero[k] * vops.bar1
        rp[k] = rc[k] - vops.bar0 * fis0 - c1 * rt[k] + c2 * rt[km] - c3 * rf[k] - c4 * rf[km]

    w_bc = (vops.inv_t * vops.inv_t) / (RGASD * tstr)
    rt[-1] = vg.wpstar[-1] * (rt[-1] - w_bc * fis0)
    rp[-1] = rp[-1] + vops.cssp * rt[-1]

    return {"ru": ru, "rv": rv, "rc": rp, "rt": rt, "rw": rw, "rf": rf}


def fislp_nli(
    st: FISLPState,
    pre_rc: np.ndarray,
    vg: VerticalGridSpec,
    vops: VerticalOperatorsSpec,
    inv_dx: float,
    inv_dy: float,
    tstr: float = 240.0,
    hydrostatic: bool = False,
) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """Nonlinear deviation & full Helmholtz RHS assembly (nli.F90)."""
    nk = vg.nk
    fi = diag_fip_fislp(vg, st.s, st.sl, st.t, st.q, st.fis0, tstr=tstr, hydrostatic=hydrostatic)
    mu = np.zeros_like(st.u) if hydrostatic else diag_mu_fislp(vg, st.q, st.s, st.sl)
    bspq = vg.b_m[:, None, None] * st.s[None, :, :] + vg.c_m[:, None, None] * st.sl[None, :, :] + st.q

    tp_z = _bar_zM(st.t - tstr, vg)
    mu_z = _bar_zM(mu, vg)
    nu = RGASD * _avg_x_u(tp_z) * _dx_u(bspq[:nk], inv_dx) + _avg_x_u(mu_z) * _dx_u(fi[:nk], inv_dx)
    nv = RGASD * _avg_y_v(tp_z) * _dy_v(bspq[:nk], inv_dy) + _avg_y_v(mu_z) * _dy_v(fi[:nk], inv_dy)

    qbar = _bar_zT_special(st.q, vg)
    mulin = vg.idz_t[:, None, None] * (st.q[1:] - st.q[:-1]) + qbar
    nw = -GRAV * (mu - mulin)
    p_full = fi + RGASD * tstr * bspq
    nt_raw = vops.inv_t * (
        np.log(st.t / tstr)
        + (vg.idz_t[:, None, None] / (RGASD * tstr)) * (p_full[1:] - p_full[:-1])
        - mulin
    )
    w1 = CAPPA / (RGASD * tstr)
    w2 = vops.inv_t / (CAPPA + vops.epsi)
    w_nt = nt_raw + vops.igt * nw
    nt = w2 * w_nt
    nf = w2 * w_nt  # since nf_raw == 0

    nc = np.empty_like(st.u)
    ndiv = _div_h(nu, nv, inv_dx, inv_dy)
    for k in range(nk):
        km = max(k - 1, 0)
        log_m = np.log(1.0 + vg.dbdz_m[k] * st.s + vg.dcdz_m[k] * st.sl)
        nc_raw = (
            vops.inv_t
            * (
                log_m
                + (vops.bar1 * (vg.b_m[k] - vg.bzz[k]) - vg.dbdz_m[k]) * st.s
                + (vops.bar1 * (vg.c_m[k] - 0.0) - vg.dcdz_m[k]) * st.sl
            )
            + (vg.wp_C[k] - vg.wp_m[k]) * st.zd[k]
            + (vg.wm_C[k] - vg.wm_m[k]) * vg.onezero[k] * st.zd[km]
        )
        nc[k] = ndiv[k] - vops.inv_t * (
            nc_raw - vops.igt * (vg.wp_A[k] * nw[k] + vg.wm_A[k] * vg.onezero[k] * nw[km])
        )

    nt[-1] = (nt[-1] - vg.wmstar[-1] * nt[-2]) / vg.wpstar[-1]
    rhs_sol = np.empty_like(pre_rc)
    for k in range(nk):
        km = max(k - 1, 0)
        c1 = vg.idz_m[k] + vg.wp_m[k]
        c2 = (vg.idz_m[k] - vg.wm_m[k]) * vg.onezero[k]
        c3 = vg.wp_A[k] * vops.epsi
        c4 = vg.wm_A[k] * vops.epsi * vg.onezero[k]
        rhs_sol[k] = pre_rc[k] - nc[k] + (c1 * nt[k] - c2 * nt[km] + c3 * nf[k] + c4 * nf[km]) * vops.bar1

    nt[-1] = vg.wpstar[-1] * nt[-1]
    rhs_sol[-1] = rhs_sol[-1] - vops.cssp * nt[-1]

    return {"nu": nu, "nv": nv, "nt": nt, "nc": nc, "nw": nw, "nf": nf}, rhs_sol


def solve_helmholtz_direct_periodic(
    rhs_sol: np.ndarray,
    vops: VerticalOperatorsSpec,
    inv_dx: float,
    inv_dy: float,
) -> np.ndarray:
    """Exact direct 3D Helmholtz solve (nabla_H^2 + L_z) P = rhs_sol via vertical eigenmodes + 2D FFT."""
    nk, nj, ni = rhs_sol.shape
    # Project onto vertical eigenmodes: (nk, nk) @ (nk, nj*ni)
    rhs_hat = (vops.left_evec @ rhs_sol.reshape(nk, -1)).reshape(nk, nj, ni)
    rhs_fft = np.fft.fft2(rhs_hat, axes=(-2, -1))

    kx = 2.0 * np.pi * np.fft.fftfreq(ni)
    ky = 2.0 * np.pi * np.fft.fftfreq(nj)
    # Discrete 5-point Laplacian eigenvalues on periodic C-grid
    lam_x = 2.0 * (np.cos(kx) - 1.0) * (inv_dx * inv_dx)
    lam_y = 2.0 * (np.cos(ky) - 1.0) * (inv_dy * inv_dy)
    denom = vops.eigenvalues[:, None, None] + lam_y[None, :, None] + lam_x[None, None, :]

    p_fft = rhs_fft / denom
    p_hat = np.real(np.fft.ifft2(p_fft, axes=(-2, -1)))
    return (vops.right_evec @ p_hat.reshape(nk, -1)).reshape(nk, nj, ni)


def apply_helmholtz_operator_periodic(
    p: np.ndarray,
    vops: VerticalOperatorsSpec,
    inv_dx: float,
    inv_dy: float,
) -> np.ndarray:
    """Apply discrete (nabla_H^2 + L_z) P on periodic C-grid (matches matvec_p)."""
    nk = p.shape[0]
    lap_x = (np.roll(p, -1, axis=-1) - 2.0 * p + np.roll(p, 1, axis=-1)) * (inv_dx * inv_dx)
    lap_y = (np.roll(p, -1, axis=-2) - 2.0 * p + np.roll(p, 1, axis=-2)) * (inv_dy * inv_dy)
    lz_p = (vops.lz_matrix @ p.reshape(nk, -1)).reshape(p.shape)
    return lap_x + lap_y + lz_p


def fislp_bac(
    lhs_sol: np.ndarray,
    pre_rhs: dict[str, np.ndarray],
    nl: dict[str, np.ndarray],
    sl: np.ndarray,
    fis0: np.ndarray,
    vg: VerticalGridSpec,
    vops: VerticalOperatorsSpec,
    inv_dx: float,
    inv_dy: float,
    tstr: float = 240.0,
    hydrostatic: bool = False,
) -> FISLPState:
    """Back-substitute P = lhs_sol to recover (u, v, w, T, s, zd, q) (bac.F90)."""
    nk, nj, ni = lhs_sol.shape
    gp = np.empty((nk + 1, nj, ni), dtype=np.float64)
    gp[:nk] = lhs_sol
    gp[nk] = (
        vops.alfas * lhs_sol[nk - 1]
        + vops.betas * lhs_sol[nk - 2]
        - vops.css * (pre_rhs["rt"][nk - 1] - nl["nt"][nk - 1])
    )

    p_bar = _bar_zT_special(gp, vg)
    w_fac = vops.tau * RGASD * tstr / GRAV
    w = w_fac * (
        pre_rhs["rf"]
        - nl["nf"]
        + vops.gama * (vg.idz_t[:, None, None] * (gp[1:] - gp[:-1]) + CAPPA * p_bar)
    )

    q = np.zeros((nk + 1, nj, ni), dtype=np.float64)
    if not hydrostatic:
        for k in range(nk):
            km = max(k - 1, 0)
            w4 = 1.0 / (1.0 + vg.wp_t[k] * vg.wpstar[k] * vg.dz_t[k])
            w3 = 0.5 * vg.wp_t[k] * vg.wmstar[k] * vg.dz_t[k] * w4
            w2 = (1.0 - (vg.wm_t[k] + 0.5 * vg.wp_t[k] * vg.wmstar[k]) * vg.dz_t[k]) * w4
            w1 = (vg.dz_t[k] / GRAV) * w4
            q[k + 1] = -w3 * q[km] + w2 * q[k] - w1 * (pre_rhs["rw"][k] - nl["nw"][k] - vops.inv_t * w[k])

    u = vops.tau * (pre_rhs["ru"] - nl["nu"] - _dx_u(gp[:nk], inv_dx))
    v = vops.tau * (pre_rhs["rv"] - nl["nv"] - _dy_v(gp[:nk], inv_dy))
    s = (gp[nk] - fis0) / (RGASD * tstr) - q[nk]

    zd = np.zeros((nk, nj, ni), dtype=np.float64)
    for k in range(nk - 1):
        pbar_t = vg.wp_t[k] * gp[k + 1] + vg.wm_t[k] * gp[k]
        qbar_t = vg.wp_t[k] * q[k + 1] + vg.wm_t[k] * q[k]
        zd[k] = (
            -vops.tau
            * (
                pre_rhs["rt"][k]
                - nl["nt"][k]
                + vops.gama * vg.idz_t[k] * (gp[k + 1] - gp[k])
                - vops.gama * vops.epsi * pbar_t
            )
            - vops.inv_t * vops.bar1 * (vg.b_t[k] * s + vg.c_t[k] * sl + qbar_t)
        )

    fip = gp.copy()
    fip[:nk] = gp[:nk] - RGASD * tstr * (
        vg.b_m[:nk, None, None] * s[None, :, :] + vg.c_m[:nk, None, None] * sl[None, :, :] + q[:nk]
    )
    fip[nk] = fis0

    qbar_t = _bar_zT_special(q, vg)
    t = np.empty((nk, nj, ni), dtype=np.float64)
    for k in range(nk):
        w2 = np.exp(-qbar_t[k]) * (1.0 + vg.dbdz_t[k] * s + vg.dcdz_t[k] * sl)
        t[k] = (tstr - (vg.idz_t[k] / RGASD) * (fip[k + 1] - fip[k])) / w2

    return FISLPState(u=u, v=v, w=w, t=t, zd=zd, s=s, sl=sl.copy(), q=q, fis0=fis0.copy())


def fislp_tstpdyn(
    st1: FISLPState,
    vg: VerticalGridSpec,
    vops: VerticalOperatorsSpec,
    inv_dx: float,
    inv_dy: float,
    tstr: float = 240.0,
    hydrostatic: bool = False,
    n_itnlh: int = 2,
) -> FISLPState:
    """Execute one Eulerian-limit (zero-advection / small-dt) FISL-P inner step.

    Directly validates the algebraic consistency of RHS -> PRE -> NLI -> SOL -> BAC.
    """
    rhs = fislp_rhs(st1, vg, vops, inv_dx, inv_dy, tstr=tstr, hydrostatic=hydrostatic)
    pre_rhs = fislp_pre(rhs, st1.fis0, vg, vops, inv_dx, inv_dy, tstr=tstr)
    st0 = st1.copy()
    for _ in range(n_itnlh):
        nl, rhs_sol = fislp_nli(st0, pre_rhs["rc"], vg, vops, inv_dx, inv_dy, tstr=tstr, hydrostatic=hydrostatic)
        lhs_sol = solve_helmholtz_direct_periodic(rhs_sol, vops, inv_dx, inv_dy)
        st0 = fislp_bac(lhs_sol, pre_rhs, nl, st1.sl, st1.fis0, vg, vops, inv_dx, inv_dy, tstr=tstr, hydrostatic=hydrostatic)
    return st0
