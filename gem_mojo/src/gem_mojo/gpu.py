"""Stage 3 Python interface for MAX 26.7 / Mojo 1.2 GPU kernels.

All GPU entry points preserve the exact C-order float64 contracts of the CPU
kernels in ``gem_mojo``. On CPU-only hosts or environments without a compatible
GPU driver, ``gpu_available()`` returns ``False`` cleanly without raising.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ._mojo import get_kernels, mojo_available


def _c64(arr: Any) -> np.ndarray:
    out = np.ascontiguousarray(arr, dtype=np.float64)
    return out if out.flags.writeable else out.copy()


def gpu_available() -> bool:
    """Return True if compiled Mojo GPU kernels can initialize a DeviceContext."""
    if not mojo_available():
        return False
    try:
        mod = get_kernels()
        fn = getattr(mod, "gpu_available", None)
        return bool(fn()) if fn is not None else False
    except Exception:
        return False


def gpu_diag_fip(
    vg: Any,
    s: np.ndarray,
    sl: np.ndarray,
    t: np.ndarray,
    q: np.ndarray,
    fis0: np.ndarray,
    tstr: float = 240.0,
    hydrostatic: bool = False,
) -> np.ndarray:
    mod = get_kernels()
    t64 = _c64(t)
    nk, nj, ni = t64.shape
    fip = np.empty((nk + 1, nj, ni), dtype=np.float64)
    mod.gpu_diag_fip_fislp(
        fip,
        _c64(s),
        _c64(sl),
        t64,
        _c64(q),
        _c64(fis0),
        _c64(vg.dz_t),
        _c64(vg.dbdz_t),
        _c64(vg.dcdz_t),
        _c64(vg.wpstar),
        _c64(vg.wmstar),
        _c64(vg.wp_t),
        _c64(vg.wm_t),
        _c64(vg.onezero),
        (nk, nj, ni, float(tstr), 1 if hydrostatic else 0),
    )
    return fip


def gpu_diag_mu(
    vg: Any,
    q: np.ndarray,
    s: np.ndarray,
    sl: np.ndarray,
    n_repeats: int = 1,
) -> np.ndarray:
    mod = get_kernels()
    q64 = _c64(q)
    nk = q64.shape[0] - 1
    nj, ni = q64.shape[1], q64.shape[2]
    mu = np.empty((nk, nj, ni), dtype=np.float64)
    mod.gpu_diag_mu_fislp(
        mu,
        q64,
        _c64(s),
        _c64(sl),
        _c64(vg.idz_t),
        _c64(vg.dbdz_t),
        _c64(vg.dcdz_t),
        _c64(vg.wpstar),
        _c64(vg.wmstar),
        _c64(vg.wp_t),
        _c64(vg.wm_t),
        (nk, nj, ni, int(n_repeats)),
    )
    return mu


def gpu_tricubic_batched_3d(
    src: np.ndarray,
    px: np.ndarray,
    py: np.ndarray,
    pz: np.ndarray,
    z_levels: np.ndarray,
    n_repeats: int = 1,
) -> np.ndarray:
    mod = get_kernels()
    src64 = _c64(src)
    n_fields, nk, nj_ext, ni_ext = src64.shape
    px64 = _c64(px)
    _, nj, ni = px64.shape
    out = np.empty((n_fields, nk, nj, ni), dtype=np.float64)
    mod.gpu_tricubic_batched_3d(
        out,
        src64,
        px64,
        _c64(py),
        _c64(pz),
        _c64(z_levels),
        (n_fields, nk, nj, ni, nj_ext, ni_ext, int(n_repeats)),
    )
    return out


def gpu_matvec_p(
    p: np.ndarray,
    vops_or_lz: Any,
    inv_dx: float,
    inv_dy: float,
    n_repeats: int = 1,
) -> np.ndarray:
    mod = get_kernels()
    p64 = _c64(p)
    lz = _c64(vops_or_lz.lz_matrix if hasattr(vops_or_lz, "lz_matrix") else vops_or_lz)
    nk, nj, ni = p64.shape
    ap = np.empty_like(p64)
    mod.gpu_matvec_p_periodic(ap, p64, lz, (nk, nj, ni, float(inv_dx), float(inv_dy), int(n_repeats)))
    return ap


def gpu_matvec_hlt_15pt(vec: np.ndarray, stencil: np.ndarray, n_repeats: int = 1) -> np.ndarray:
    mod = get_kernels()
    v64 = _c64(vec)
    nk, nj, ni = v64.shape
    prod = np.empty_like(v64)
    mod.gpu_matvec_hlt_15pt_periodic(prod, v64, _c64(stencil), (nk, nj, ni, int(n_repeats)))
    return prod


def gpu_hzd_del2n(
    field: np.ndarray,
    geom: np.ndarray,
    coef: np.ndarray,
    pwr: int = 4,
    niter: int = 1,
) -> np.ndarray:
    """Device-resident iterated nabla^(2n) horizontal diffusion (del^2 / del^4 / del^6)."""
    if pwr <= 0 or (pwr % 2) != 0:
        raise ValueError(f"pwr must be a positive even integer, got {pwr}")
    mod = get_kernels()
    out = np.array(field, dtype=np.float64, order="C", copy=True)
    temp = out.copy()
    nk, nj, ni = out.shape
    coef_arr = np.broadcast_to(np.asarray(coef, dtype=np.float64), (nk,))
    mod.gpu_hzd_del2n_periodic(
        out,
        temp,
        _c64(geom),
        _c64(coef_arr),
        (nk, nj, ni, pwr // 2, int(niter)),
    )
    return out


def gpu_fislp_rhs(
    st: Any,
    vg: Any,
    vops: Any,
    inv_dx: float,
    inv_dy: float,
    tstr: float = 240.0,
    hydrostatic: bool = False,
    fip: np.ndarray | None = None,
    mu: np.ndarray | None = None,
    n_repeats: int = 1,
) -> dict[str, np.ndarray]:
    """GPU explicit FISL-P RHS (Ru, Rv, Rc, Rt, Rw, Rf) in float64."""
    mod = get_kernels()
    nk, nj, ni = st.u.shape
    fi = _c64(fip) if fip is not None else gpu_diag_fip(
        vg, st.s, st.sl, st.t, st.q, st.fis0, tstr=tstr, hydrostatic=hydrostatic
    )
    if mu is not None:
        mu64 = _c64(mu)
    elif hydrostatic:
        mu64 = np.zeros((nk, nj, ni), dtype=np.float64)
    else:
        mu64 = gpu_diag_mu(vg, st.q, st.s, st.sl)

    ru = np.empty((nk, nj, ni), dtype=np.float64)
    rv = np.empty_like(ru)
    rc = np.empty_like(ru)
    rt = np.empty_like(ru)
    rw = np.empty_like(ru)
    rf = np.empty_like(ru)
    mod.gpu_fislp_rhs(
        ru, rv, rc, rt, rw, rf,
        _c64(st.u), _c64(st.v), _c64(st.w), _c64(st.t), _c64(st.zd),
        _c64(st.s), _c64(st.sl), _c64(st.q), fi, mu64,
        _c64(vg.b_m), _c64(vg.c_m), _c64(vg.idz_m), _c64(vg.dbdz_m), _c64(vg.dcdz_m),
        _c64(vg.wp_M), _c64(vg.wm_M), _c64(vg.wp_C), _c64(vg.wm_C),
        _c64(vg.wpstar), _c64(vg.wmstar), _c64(vg.wp_t), _c64(vg.wm_t), _c64(vg.onezero),
        (
            nk, nj, ni, float(inv_dx), float(inv_dy), float(tstr),
            float(vops.inv_t), float(vops.beta), float(vops.bar1),
            1 if hydrostatic else 0, int(n_repeats),
        ),
    )
    return {"ru": ru, "rv": rv, "rc": rc, "rt": rt, "rw": rw, "rf": rf}


def gpu_fislp_pre(
    rhs: dict[str, np.ndarray],
    fis0: np.ndarray,
    vg: Any,
    vops: Any,
    inv_dx: float,
    inv_dy: float,
    tstr: float = 240.0,
    n_repeats: int = 1,
) -> dict[str, np.ndarray]:
    """GPU linear algebraic elimination into Helmholtz RHS RP (pre.F90)."""
    mod = get_kernels()
    nk, nj, ni = rhs["ru"].shape
    rp = np.empty((nk, nj, ni), dtype=np.float64)
    rt = np.empty_like(rp)
    rf = np.empty_like(rp)
    mod.gpu_fislp_pre(
        rp, rt, rf,
        _c64(rhs["ru"]), _c64(rhs["rv"]), _c64(rhs["rc"]),
        _c64(rhs["rt"]), _c64(rhs["rw"]), _c64(rhs["rf"]), _c64(fis0),
        _c64(vg.wp_A), _c64(vg.wm_A), _c64(vg.onezero), _c64(vg.idz_m),
        _c64(vg.wp_m), _c64(vg.wm_m), _c64(vg.wpstar), _c64(vg.wmstar),
        (
            nk, nj, ni, float(inv_dx), float(inv_dy), float(tstr), float(vops.tau),
            float(vops.inv_t), float(vops.igt), float(vops.igt2), float(vops.epsi),
            float(vops.bar0), float(vops.bar1), float(vops.cssp), int(n_repeats),
        ),
    )
    return {
        "ru": _c64(rhs["ru"]),
        "rv": _c64(rhs["rv"]),
        "rc": rp,
        "rt": rt,
        "rw": _c64(rhs["rw"]),
        "rf": rf,
    }


def gpu_fislp_bac(
    lhs_p: np.ndarray,
    pre: dict[str, np.ndarray],
    nl: dict[str, np.ndarray],
    sl: np.ndarray,
    fis0: np.ndarray,
    vg: Any,
    vops: Any,
    inv_dx: float,
    inv_dy: float,
    tstr: float = 240.0,
    hydrostatic: bool = False,
    n_repeats: int = 1,
) -> Any:
    """GPU back-substitution from Helmholtz solution P to (u, v, w, t, zd, s, q)."""
    from gem_mojo.fislp import FISLPState

    mod = get_kernels()
    nk, nj, ni = lhs_p.shape
    u = np.empty((nk, nj, ni), dtype=np.float64)
    v = np.empty_like(u)
    w = np.empty_like(u)
    t = np.empty_like(u)
    zd = np.empty_like(u)
    s = np.empty((nj, ni), dtype=np.float64)
    q = np.empty((nk + 1, nj, ni), dtype=np.float64)
    gp = np.empty((nk + 1, nj, ni), dtype=np.float64)
    mod.gpu_fislp_bac(
        u, v, w, t, zd, s, q, gp,
        _c64(lhs_p),
        _c64(pre["ru"]), _c64(pre["rv"]), _c64(pre["rt"]), _c64(pre["rw"]), _c64(pre["rf"]),
        _c64(nl["nu"]), _c64(nl["nv"]), _c64(nl["nt"]), _c64(nl["nw"]), _c64(nl["nf"]),
        _c64(sl), _c64(fis0),
        _c64(vg.b_m), _c64(vg.c_m), _c64(vg.b_t), _c64(vg.c_t),
        _c64(vg.dz_t), _c64(vg.idz_t), _c64(vg.dbdz_t), _c64(vg.dcdz_t),
        _c64(vg.wp_t), _c64(vg.wm_t), _c64(vg.wpstar), _c64(vg.wmstar),
        (
            nk, nj, ni, float(inv_dx), float(inv_dy), float(tstr), float(vops.tau),
            float(vops.inv_t), float(vops.gama), float(vops.epsi), float(vops.bar1),
            float(vops.alfas), float(vops.betas), float(vops.css),
            1 if hydrostatic else 0, int(n_repeats),
        ),
    )
    return FISLPState(u=u, v=v, w=w, t=t, zd=zd, s=s, sl=_c64(sl), q=q, fis0=_c64(fis0))
