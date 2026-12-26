"""Phase 4.1–4.3 Python API for FISL-P core stages RHS / PRE / NLI / BAC.

Wraps Mojo 1.2 kernels in `gem_mojo_kernels.fislp` when the extension is
registered. On Windows, or before Step 2 kernel registration, a float64
NumPy path matching `validation/gem_val/canonical/fislp_step.py` is used.

`fislp_tstpdyn` accepts a pluggable `helmholtz_solver(rhs_sol, vops, inv_dx, inv_dy)`
so the Phase 3 Mojo solver can be injected later. The default fallback is the
canonical direct solver, keeping this module independent of `gem_mojo.solver`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Optional

import numpy as np

from ._mojo import get_kernels, mojo_available

GRAV: float = 9.80616
RGASD: float = 287.05
CPD: float = 1004.675
CAPPA: float = RGASD / CPD

HelmholtzSolver = Callable[[np.ndarray, Any, float, float], np.ndarray]


@dataclass
class FISLPState:
    """Prognostic FISL-P state in canonical C-order (k, j, i)."""

    u: np.ndarray
    v: np.ndarray
    w: np.ndarray
    t: np.ndarray
    zd: np.ndarray
    s: np.ndarray
    sl: np.ndarray
    q: np.ndarray
    fis0: np.ndarray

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


def _c64(arr: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(arr, dtype=np.float64)


def _mojo_fn(name: str) -> Optional[Any]:
    if not mojo_available():
        return None
    try:
        kernels = get_kernels()
    except ImportError:
        return None
    return getattr(kernels, name, None)


def _dx_u(f: np.ndarray, inv_dx: float) -> np.ndarray:
    return (np.roll(f, -1, axis=-1) - f) * inv_dx


def _dy_v(f: np.ndarray, inv_dy: float) -> np.ndarray:
    return (np.roll(f, -1, axis=-2) - f) * inv_dy


def _div_h(u: np.ndarray, v: np.ndarray, inv_dx: float, inv_dy: float) -> np.ndarray:
    return (u - np.roll(u, 1, axis=-1)) * inv_dx + (v - np.roll(v, 1, axis=-2)) * inv_dy


def _avg_x_u(f: np.ndarray) -> np.ndarray:
    return 0.5 * (f + np.roll(f, -1, axis=-1))


def _avg_y_v(f: np.ndarray) -> np.ndarray:
    return 0.5 * (f + np.roll(f, -1, axis=-2))


def _bar_zM(f: np.ndarray, vg: Any) -> np.ndarray:
    nk = vg.nk
    out = np.empty_like(f)
    for k in range(nk):
        km = max(k - 1, 0)
        out[k] = vg.wp_M[k] * f[k] + vg.wm_M[k] * f[km]
    return out


def _bar_zT_special(f_full: np.ndarray, vg: Any) -> np.ndarray:
    nk = vg.nk
    out = np.empty((nk,) + f_full.shape[1:], dtype=np.float64)
    for k in range(nk):
        km = max(k - 1, 0)
        w1 = vg.wpstar[k] * f_full[k + 1] + vg.wmstar[k] * 0.5 * (f_full[k] + f_full[km])
        out[k] = vg.wp_t[k] * w1 + vg.wm_t[k] * f_full[k]
    return out


def _bar_zstar(zd: np.ndarray, vg: Any) -> np.ndarray:
    nk = vg.nk
    out = np.empty_like(zd)
    for k in range(nk):
        km = max(k - 1, 0)
        out[k] = vg.wpstar[k] * zd[k] + vg.wmstar[k] * zd[km]
    return out


def _diag_fip(
    vg: Any,
    s: np.ndarray,
    sl: np.ndarray,
    t: np.ndarray,
    q: np.ndarray,
    fis0: np.ndarray,
    tstr: float,
    hydrostatic: bool,
) -> np.ndarray:
    nk = vg.nk
    nj, ni = s.shape
    fip = np.empty((nk + 1, nj, ni), dtype=np.float64)
    fip[nk] = np.asarray(fis0, dtype=np.float64)
    s64 = np.asarray(s, dtype=np.float64)
    sl64 = np.asarray(sl, dtype=np.float64)
    t64 = np.asarray(t, dtype=np.float64)
    q64 = np.asarray(q, dtype=np.float64)
    for k in range(nk - 1, -1, -1):
        w1 = RGASD * vg.dz_t[k]
        metric = 1.0 + vg.dbdz_t[k] * s64 + vg.dcdz_t[k] * sl64
        if hydrostatic:
            fip[k] = fip[k + 1] + w1 * (t64[k] * metric - tstr)
        else:
            km = max(0, k - 1)
            qbar = vg.wpstar[k] * q64[k + 1] + vg.wmstar[k] * 0.5 * (q64[k] + q64[km])
            qbar = vg.wp_t[k] * qbar + vg.wm_t[k] * q64[k] * vg.onezero[k]
            fip[k] = fip[k + 1] + w1 * (t64[k] * np.exp(-qbar) * metric - tstr)
    return fip


def _diag_mu(vg: Any, q: np.ndarray, s: np.ndarray, sl: np.ndarray) -> np.ndarray:
    nk = vg.nk
    mu = np.empty((nk,) + s.shape, dtype=np.float64)
    s64 = np.asarray(s, dtype=np.float64)
    sl64 = np.asarray(sl, dtype=np.float64)
    q64 = np.asarray(q, dtype=np.float64)
    for k in range(nk):
        km = max(0, k - 1)
        w1 = 1.0 + vg.dbdz_t[k] * s64 + vg.dcdz_t[k] * sl64
        dqdz = vg.idz_t[k] * (q64[k + 1] - q64[k]) / w1
        qbar = vg.wpstar[k] * q64[k + 1] + vg.wmstar[k] * 0.5 * (q64[k] + q64[km])
        qbar = vg.wp_t[k] * qbar + vg.wm_t[k] * q64[k]
        mu[k] = np.exp(qbar) * (dqdz + 1.0) - 1.0
    return mu


def _canonical_helmholtz(
    rhs_sol: np.ndarray, vops: Any, inv_dx: float, inv_dy: float
) -> np.ndarray:
    from gem_val.canonical.fislp_step import solve_helmholtz_direct_periodic

    return solve_helmholtz_direct_periodic(rhs_sol, vops, inv_dx, inv_dy)


def _numpy_rhs(
    st: Any,
    vg: Any,
    vops: Any,
    inv_dx: float,
    inv_dy: float,
    tstr: float,
    hydrostatic: bool,
) -> dict[str, np.ndarray]:
    nk = vg.nk
    fi = _diag_fip(vg, st.s, st.sl, st.t, st.q, st.fis0, tstr, hydrostatic)
    mu = np.zeros_like(st.u) if hydrostatic else _diag_mu(vg, st.q, st.s, st.sl)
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
    rt = vops.inv_t * (np.log(st.t / tstr) - vops.bar1 * CAPPA * bspq_barz) + vops.beta * CAPPA * zd_star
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
        rc[k] = vops.inv_t * (vops.bar1 * (vg.b_m[k] * st.s + vg.c_m[k] * st.sl) + log_m) - vops.beta * tdiv
    rw = np.zeros_like(st.w) if hydrostatic else (vops.inv_t * st.w + vops.beta * GRAV * mu)
    fi_barz = _bar_zT_special(fi, vg)
    rf = vops.inv_t * fi_barz + vops.beta * RGASD * tstr * zd_star + vops.beta * GRAV * st.w
    return {"ru": ru, "rv": rv, "rc": rc, "rt": rt, "rw": rw, "rf": rf}


def _numpy_pre(
    rhs: dict[str, np.ndarray],
    fis0: np.ndarray,
    vg: Any,
    vops: Any,
    inv_dx: float,
    inv_dy: float,
    tstr: float,
) -> dict[str, np.ndarray]:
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


def _numpy_nli(
    st: Any,
    pre_rc: np.ndarray,
    vg: Any,
    vops: Any,
    inv_dx: float,
    inv_dy: float,
    tstr: float,
    hydrostatic: bool,
) -> tuple[dict[str, np.ndarray], np.ndarray]:
    nk = vg.nk
    fi = _diag_fip(vg, st.s, st.sl, st.t, st.q, st.fis0, tstr, hydrostatic)
    mu = np.zeros_like(st.u) if hydrostatic else _diag_mu(vg, st.q, st.s, st.sl)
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
    nf = w2 * w_nt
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


def _numpy_bac(
    lhs_sol: np.ndarray,
    pre_rhs: dict[str, np.ndarray],
    nl: dict[str, np.ndarray],
    sl: np.ndarray,
    fis0: np.ndarray,
    vg: Any,
    vops: Any,
    inv_dx: float,
    inv_dy: float,
    tstr: float,
    hydrostatic: bool,
) -> FISLPState:
    nk, nj, ni = lhs_sol.shape
    gp = np.empty((nk + 1, nj, ni), dtype=np.float64)
    gp[:nk] = lhs_sol
    gp[nk] = vops.alfas * lhs_sol[nk - 1] + vops.betas * lhs_sol[nk - 2] - vops.css * (
        pre_rhs["rt"][nk - 1] - nl["nt"][nk - 1]
    )
    p_bar = _bar_zT_special(gp, vg)
    w_fac = vops.tau * RGASD * tstr / GRAV
    w = w_fac * (
        pre_rhs["rf"] - nl["nf"] + vops.gama * (vg.idz_t[:, None, None] * (gp[1:] - gp[:-1]) + CAPPA * p_bar)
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
    return FISLPState(u=u, v=v, w=w, t=t, zd=zd, s=s, sl=np.asarray(sl, dtype=np.float64).copy(), q=q, fis0=np.asarray(fis0, dtype=np.float64).copy())


def fislp_rhs(
    st: Any,
    vg: Any,
    vops: Any,
    inv_dx: float,
    inv_dy: float,
    tstr: float = 240.0,
    hydrostatic: bool = False,
) -> dict[str, np.ndarray]:
    """Explicit RHS (Ru, Rv, Rc, Rt, Rw, Rf) matching fislp_rhs.F90 / the canonical oracle."""
    fn = _mojo_fn("fislp_rhs")
    if fn is None:
        return _numpy_rhs(st, vg, vops, inv_dx, inv_dy, tstr, hydrostatic)

    nk, nj, ni = st.u.shape
    fi = _diag_fip(vg, st.s, st.sl, st.t, st.q, st.fis0, tstr, hydrostatic)
    mu = np.zeros_like(st.u, dtype=np.float64) if hydrostatic else _diag_mu(vg, st.q, st.s, st.sl)
    ru = np.empty((nk, nj, ni), dtype=np.float64)
    rv = np.empty_like(ru)
    rc = np.empty_like(ru)
    rt = np.empty_like(ru)
    rw = np.empty_like(ru)
    rf = np.empty_like(ru)
    fn(
        ru, rv, rc, rt, rw, rf,
        _c64(st.u), _c64(st.v), _c64(st.w), _c64(st.t), _c64(st.zd),
        _c64(st.s), _c64(st.sl), _c64(st.q), fi, mu,
        _c64(vg.b_m), _c64(vg.c_m), _c64(vg.idz_m), _c64(vg.dbdz_m), _c64(vg.dcdz_m),
        _c64(vg.wp_M), _c64(vg.wm_M), _c64(vg.wp_C), _c64(vg.wm_C),
        _c64(vg.wpstar), _c64(vg.wmstar), _c64(vg.wp_t), _c64(vg.wm_t), _c64(vg.onezero),
        (nk, nj, ni, float(inv_dx), float(inv_dy), float(tstr), float(vops.inv_t),
         float(vops.beta), float(vops.bar1), 1 if hydrostatic else 0),
    )
    return {"ru": ru, "rv": rv, "rc": rc, "rt": rt, "rw": rw, "rf": rf}


def fislp_pre(
    rhs: dict[str, np.ndarray],
    fis0: np.ndarray,
    vg: Any,
    vops: Any,
    inv_dx: float,
    inv_dy: float,
    tstr: float = 240.0,
) -> dict[str, np.ndarray]:
    """Linear algebraic elimination into Helmholtz RHS (pre.F90)."""
    fn = _mojo_fn("fislp_pre")
    if fn is None:
        return _numpy_pre(rhs, fis0, vg, vops, inv_dx, inv_dy, tstr)

    nk, nj, ni = rhs["ru"].shape
    rp = np.empty((nk, nj, ni), dtype=np.float64)
    rt = np.empty_like(rp)
    rf = np.empty_like(rp)
    fn(
        rp, rt, rf,
        _c64(rhs["ru"]), _c64(rhs["rv"]), _c64(rhs["rc"]),
        _c64(rhs["rt"]), _c64(rhs["rw"]), _c64(rhs["rf"]), _c64(fis0),
        _c64(vg.wp_A), _c64(vg.wm_A), _c64(vg.onezero), _c64(vg.idz_m),
        _c64(vg.wp_m), _c64(vg.wm_m), _c64(vg.wpstar), _c64(vg.wmstar),
        (nk, nj, ni, float(inv_dx), float(inv_dy), float(tstr), float(vops.tau),
         float(vops.inv_t), float(vops.igt), float(vops.igt2), float(vops.epsi),
         float(vops.bar0), float(vops.bar1), float(vops.cssp)),
    )
    return {"ru": rhs["ru"], "rv": rhs["rv"], "rc": rp, "rt": rt, "rw": rhs["rw"], "rf": rf}


def fislp_nli(
    st: Any,
    pre_rc: np.ndarray,
    vg: Any,
    vops: Any,
    inv_dx: float,
    inv_dy: float,
    tstr: float = 240.0,
    hydrostatic: bool = False,
) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """Nonlinear deviation and full Helmholtz RHS assembly (nli.F90)."""
    fn = _mojo_fn("fislp_nli")
    if fn is None:
        return _numpy_nli(st, pre_rc, vg, vops, inv_dx, inv_dy, tstr, hydrostatic)

    nk, nj, ni = st.u.shape
    fi = _diag_fip(vg, st.s, st.sl, st.t, st.q, st.fis0, tstr, hydrostatic)
    mu = np.zeros_like(st.u, dtype=np.float64) if hydrostatic else _diag_mu(vg, st.q, st.s, st.sl)
    nu = np.empty((nk, nj, ni), dtype=np.float64)
    nv = np.empty_like(nu)
    nt = np.empty_like(nu)
    nc = np.empty_like(nu)
    nw = np.empty_like(nu)
    nf = np.empty_like(nu)
    rhs_sol = np.empty_like(nu)
    fn(
        nu, nv, nt, nc, nw, nf, rhs_sol,
        _c64(st.t), _c64(st.zd), _c64(st.s), _c64(st.sl), _c64(st.q),
        fi, mu, _c64(pre_rc),
        _c64(vg.b_m), _c64(vg.c_m), _c64(vg.bzz), _c64(vg.idz_m), _c64(vg.idz_t),
        _c64(vg.dbdz_m), _c64(vg.dcdz_m),
        _c64(vg.wp_M), _c64(vg.wm_M), _c64(vg.wp_m), _c64(vg.wm_m),
        _c64(vg.wp_C), _c64(vg.wm_C), _c64(vg.wp_A), _c64(vg.wm_A),
        _c64(vg.wpstar), _c64(vg.wmstar), _c64(vg.wp_t), _c64(vg.wm_t), _c64(vg.onezero),
        (nk, nj, ni, float(inv_dx), float(inv_dy), float(tstr), float(vops.inv_t),
         float(vops.igt), float(vops.igt2), float(vops.epsi), float(vops.bar1),
         float(vops.cssp), 1 if hydrostatic else 0),
    )
    return {"nu": nu, "nv": nv, "nt": nt, "nc": nc, "nw": nw, "nf": nf}, rhs_sol


def fislp_bac(
    lhs_sol: np.ndarray,
    pre_rhs: dict[str, np.ndarray],
    nl: dict[str, np.ndarray],
    sl: np.ndarray,
    fis0: np.ndarray,
    vg: Any,
    vops: Any,
    inv_dx: float,
    inv_dy: float,
    tstr: float = 240.0,
    hydrostatic: bool = False,
) -> FISLPState:
    """Back-substitute P = lhs_sol to recover (u, v, w, T, s, zd, q) (bac.F90)."""
    fn = _mojo_fn("fislp_bac")
    if fn is None:
        return _numpy_bac(lhs_sol, pre_rhs, nl, sl, fis0, vg, vops, inv_dx, inv_dy, tstr, hydrostatic)

    nk, nj, ni = lhs_sol.shape
    u = np.empty((nk, nj, ni), dtype=np.float64)
    v = np.empty_like(u)
    w = np.empty_like(u)
    t = np.empty_like(u)
    zd = np.empty_like(u)
    s = np.empty((nj, ni), dtype=np.float64)
    q = np.empty((nk + 1, nj, ni), dtype=np.float64)
    gp = np.empty((nk + 1, nj, ni), dtype=np.float64)
    fn(
        u, v, w, t, zd, s, q, gp,
        _c64(lhs_sol),
        _c64(pre_rhs["ru"]), _c64(pre_rhs["rv"]), _c64(pre_rhs["rt"]),
        _c64(pre_rhs["rw"]), _c64(pre_rhs["rf"]),
        _c64(nl["nu"]), _c64(nl["nv"]), _c64(nl["nt"]), _c64(nl["nw"]), _c64(nl["nf"]),
        _c64(sl), _c64(fis0),
        _c64(vg.b_m), _c64(vg.c_m), _c64(vg.b_t), _c64(vg.c_t),
        _c64(vg.dz_t), _c64(vg.idz_t), _c64(vg.dbdz_t), _c64(vg.dcdz_t),
        _c64(vg.wp_t), _c64(vg.wm_t), _c64(vg.wpstar), _c64(vg.wmstar),
        (nk, nj, ni, float(inv_dx), float(inv_dy), float(tstr), float(vops.tau),
         float(vops.inv_t), float(vops.gama), float(vops.epsi), float(vops.bar1),
         float(vops.alfas), float(vops.betas), float(vops.css), 1 if hydrostatic else 0),
    )
    return FISLPState(
        u=u, v=v, w=w, t=t, zd=zd, s=s,
        sl=_c64(sl).copy(), q=q, fis0=_c64(fis0).copy(),
    )


def fislp_tstpdyn(
    st1: Any,
    vg: Any,
    vops: Any,
    inv_dx: float,
    inv_dy: float,
    tstr: float = 240.0,
    hydrostatic: bool = False,
    n_itnlh: int = 2,
    helmholtz_solver: Optional[HelmholtzSolver] = None,
) -> FISLPState:
    """One Eulerian-limit FISL-P inner step: RHS -> PRE -> [NLI -> SOL -> BAC].

    `helmholtz_solver` must accept `(rhs_sol, vops, inv_dx, inv_dy)` and return P.
    When omitted, the canonical `solve_helmholtz_direct_periodic` is used so this
    module stays independent of the Phase 3 Mojo solver.
    """
    solver = helmholtz_solver if helmholtz_solver is not None else _canonical_helmholtz
    rhs = fislp_rhs(st1, vg, vops, inv_dx, inv_dy, tstr=tstr, hydrostatic=hydrostatic)
    pre_rhs = fislp_pre(rhs, st1.fis0, vg, vops, inv_dx, inv_dy, tstr=tstr)
    st0 = FISLPState(
        u=_c64(st1.u).copy(), v=_c64(st1.v).copy(), w=_c64(st1.w).copy(),
        t=_c64(st1.t).copy(), zd=_c64(st1.zd).copy(), s=_c64(st1.s).copy(),
        sl=_c64(st1.sl).copy(), q=_c64(st1.q).copy(), fis0=_c64(st1.fis0).copy(),
    )
    for _ in range(n_itnlh):
        nl, rhs_sol = fislp_nli(
            st0, pre_rhs["rc"], vg, vops, inv_dx, inv_dy, tstr=tstr, hydrostatic=hydrostatic
        )
        lhs_sol = solver(rhs_sol, vops, inv_dx, inv_dy)
        st0 = fislp_bac(
            lhs_sol, pre_rhs, nl, st1.sl, st1.fis0, vg, vops, inv_dx, inv_dy,
            tstr=tstr, hydrostatic=hydrostatic,
        )
    return st0
