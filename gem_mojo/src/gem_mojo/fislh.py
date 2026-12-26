"""Phase 6.1–6.2 Python API for FISL-H height hybrid coordinate and 15-point matvec_hlt.

Matches:
  - src/gemdyn/src/base/fislh_hybrid.F90
  - src/gemdyn/src/base/vertical_metric.F90
  - src/gemdyn/src/base/fislh_rhs.F90
  - src/gemdyn/src/base/matvec_hlt.F90
  - src/gemdyn/src/base/matvec3D_init_hlt.F90
  - src/gemdyn/src/base/set_dync.F90 (FISL-H branch)

Mojo kernels ``py_matvec_hlt_15pt_periodic`` and ``py_fislh_vertical_metrics``
are used when the extension is loaded and Step 2 has registered them.
Otherwise the float64 NumPy paths below run (Windows authoring, pre-registration).

``matvec_hlt_15pt`` is a matvec callable for ``gem_mojo.solver.solve_helmholtz_fgmres``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional

import numpy as np

from ._mojo import mojo_available

GRAV: float = 9.80616
RGASD: float = 287.05
CPD: float = 1004.675
CAPPA: float = RGASD / CPD
PREF: float = 100000.0

Array = np.ndarray


@dataclass
class FISLHVerticalGrid:
    """Charney-Phillips FISL-H height hybrid coordinate (float64)."""

    nk: int
    ztop: float
    zsrf: float
    z_m: np.ndarray
    z_t: np.ndarray
    z_x: np.ndarray
    b_m: np.ndarray
    b_t: np.ndarray
    c_m: np.ndarray
    c_t: np.ndarray
    dz_m: np.ndarray
    dz_t: np.ndarray
    idz_m: np.ndarray
    idz_t: np.ndarray
    wp_m: np.ndarray
    wm_m: np.ndarray
    wp_t: np.ndarray
    wm_t: np.ndarray
    wpstar: np.ndarray
    wmstar: np.ndarray
    onezero: np.ndarray
    zeronk: np.ndarray
    h_s: np.ndarray
    h_sl: np.ndarray
    zmom: np.ndarray
    ztht: np.ndarray
    rcoef1: float
    rcoef2: float


@dataclass
class FISLHMetrics:
    """Terrain-following GVM metric tensors, C-order (nk, nj, ni)."""

    mc_Jx: np.ndarray
    mc_Jy: np.ndarray
    mc_iJz: np.ndarray
    mc_logJz: np.ndarray
    mc_Ix: np.ndarray
    mc_Iy: np.ndarray
    mc_Iz: np.ndarray
    Jz: np.ndarray
    zmom: np.ndarray
    ztht: np.ndarray


@dataclass
class FISLHState:
    """Prognostic FISL-H state in canonical C-order (k, j, i)."""

    u: np.ndarray
    v: np.ndarray
    w: np.ndarray
    t: np.ndarray
    zd: np.ndarray
    q: np.ndarray
    fis0: np.ndarray

    def copy(self) -> "FISLHState":
        return FISLHState(
            u=self.u.copy(),
            v=self.v.copy(),
            w=self.w.copy(),
            t=self.t.copy(),
            zd=self.zd.copy(),
            q=self.q.copy(),
            fis0=self.fis0.copy(),
        )


def _c64(arr: Array) -> Array:
    return np.ascontiguousarray(arr, dtype=np.float64)


def _kernel(name: str) -> Optional[Any]:
    if not mojo_available():
        return None
    try:
        from ._mojo import get_kernels

        kernels = get_kernels()
    except ImportError:
        return None
    return getattr(kernels, name, None)


def _as_hs(h_s: Array, nj: Optional[int] = None, ni: Optional[int] = None) -> Array:
    hs = np.asarray(h_s, dtype=np.float64)
    if hs.ndim == 0:
        if nj is None or ni is None:
            raise ValueError("Scalar h_s requires nj and ni")
        hs = np.full((nj, ni), float(hs), dtype=np.float64)
    if hs.ndim != 2:
        raise ValueError(f"h_s must be 2D (nj, ni), got shape {hs.shape}")
    return np.ascontiguousarray(hs, dtype=np.float64)


def _hybrid_b(zeta: Array, ztop: float, zsrf: float, rcoef1: float, rcoef2: float) -> Array:
    """Gal-Chen / SLEVE B(zeta): 0 at the lid, 1 at the surface."""
    denom = ztop - zsrf
    if abs(denom) < 1e-30:
        raise ValueError("ztop and zsrf must differ")
    eta = np.clip((ztop - zeta) / denom, 0.0, 1.0)
    expn = rcoef2 - (rcoef2 - rcoef1) * eta
    b = np.power(eta, expn)
    b = np.where(eta <= 0.0, 0.0, b)
    b = np.where(eta >= 1.0, 1.0, b)
    return np.asarray(b, dtype=np.float64)


def build_fislh_vertical_grid(
    z_m_levels: Array,
    h_s: Array,
    h_sl: Optional[Array] = None,
    rcoef1: float = 1.0,
    rcoef2: float = 1.0,
    zsrf: float = 0.0,
) -> FISLHVerticalGrid:
    """Build FISL-H Charney-Phillips heights from momentum-level z_m (top -> surface).

    ``z_m_levels`` are reference (flat-terrain) geometric heights [m], strictly
    decreasing. Terrain enters as ``z = zeta + B(zeta) h_s + C(zeta) h_sl``.
    """
    zm = np.asarray(z_m_levels, dtype=np.float64).reshape(-1)
    nk = int(zm.size)
    if nk < 3:
        raise ValueError("FISL-H requires at least 3 momentum levels")
    if zm[0] < zm[-1]:
        zm = zm[::-1].copy()
    if not np.all(np.diff(zm) < 0.0):
        raise ValueError("z_m_levels must be strictly monotonic in height")

    hs = _as_hs(h_s)
    nj, ni = hs.shape
    if h_sl is None:
        hsl = np.zeros_like(hs)
        sleve = False
    else:
        hsl = _as_hs(h_sl, nj, ni)
        if hsl.shape != hs.shape:
            raise ValueError("h_sl must match h_s shape")
        sleve = True

    ztop = float(0.5 * (3.0 * zm[0] - zm[1]))
    z_m = np.empty(nk + 2, dtype=np.float64)
    z_m[0] = ztop
    z_m[1 : nk + 1] = zm
    z_m[nk + 1] = float(zsrf)

    z_t = np.empty(nk + 2, dtype=np.float64)
    z_t[0] = ztop
    z_t[1:nk] = 0.5 * (z_m[1:nk] + z_m[2 : nk + 1])
    z_t[nk] = 0.5 * (z_m[nk] + z_m[nk + 1])
    z_t[nk + 1] = z_m[nk + 1]

    z_x = np.empty(nk + 1, dtype=np.float64)
    z_x[0] = ztop
    z_x[1:nk] = z_t[1:nk]
    z_x[nk] = z_m[nk + 1]

    b_m = _hybrid_b(z_m[1:], ztop, float(zsrf), rcoef1, rcoef2)
    b_m[-1] = 1.0
    b_t = _hybrid_b(z_t[1:], ztop, float(zsrf), rcoef1, rcoef2)
    b_t[-1] = 1.0
    if sleve:
        c_m = _hybrid_b(z_m[1:], ztop, float(zsrf), rcoef1, rcoef2 + 1.0)
        c_m[-1] = 1.0
        c_t = _hybrid_b(z_t[1:], ztop, float(zsrf), rcoef1, rcoef2 + 1.0)
        c_t[-1] = 1.0
        # SLEVE large-scale coefficient vanishes at the lid and is 1 at the surface;
        # the small-scale residual uses B - C so Gal-Chen is recovered when h_sl = h_s.
        b_m = np.clip(b_m - c_m, 0.0, 1.0)
        b_t = np.clip(b_t - c_t, 0.0, 1.0)
        b_m[-1] = 0.0
        b_t[-1] = 0.0
    else:
        c_m = np.zeros(nk + 1, dtype=np.float64)
        c_t = np.zeros(nk + 1, dtype=np.float64)

    dz_m = z_t[1 : nk + 1] - z_t[0:nk]
    # Heights decrease with k, so thermo dz_m as (z_t[k] - z_t[k-1]) is negative
    # in Fortran indexing of increasing-k downward. Store positive thicknesses.
    dz_m = z_t[0:nk] - z_t[1 : nk + 1]
    dz_t = z_m[1 : nk + 1] - z_m[2 : nk + 2]
    idz_m = 1.0 / dz_m
    idz_t = 1.0 / dz_t

    wm_m = (z_t[1 : nk + 1] - z_m[1 : nk + 1]) / (z_t[1 : nk + 1] - z_t[0:nk])
    wp_m = 1.0 - wm_m
    wp_t = np.full(nk, 0.5, dtype=np.float64)
    wm_t = np.full(nk, 0.5, dtype=np.float64)
    wp_t[-1] = 1.0
    wm_t[-1] = 0.0
    wmstar = np.zeros(nk, dtype=np.float64)
    wpstar = np.ones(nk, dtype=np.float64)
    wmstar[-1] = (z_x[nk] - z_t[nk]) / (z_x[nk] - z_x[nk - 1])
    wpstar[-1] = 1.0 - wmstar[-1]

    onezero = np.ones(nk + 1, dtype=np.float64)
    onezero[0] = 0.0
    zeronk = np.ones(nk, dtype=np.float64)
    zeronk[-1] = 0.0

    zmom = np.empty((nk + 2, nj, ni), dtype=np.float64)
    ztht = np.empty((nk + 2, nj, ni), dtype=np.float64)
    zmom[0] = ztop
    ztht[0] = ztop
    for k in range(nk):
        zmom[k + 1] = z_m[k + 1] + b_m[k] * hs + c_m[k] * hsl
        ztht[k + 1] = z_t[k + 1] + b_t[k] * hs + c_t[k] * hsl
    zmom[nk + 1] = hs
    ztht[nk + 1] = hs

    if np.min(zmom[:-1] - zmom[1:]) <= 0.0 or np.min(ztht[:-1] - ztht[1:]) <= 0.0:
        raise ValueError("FISL-H heights are not monotonically decreasing from model top")

    return FISLHVerticalGrid(
        nk=nk,
        ztop=ztop,
        zsrf=float(zsrf),
        z_m=z_m,
        z_t=z_t,
        z_x=z_x,
        b_m=b_m,
        b_t=b_t,
        c_m=c_m,
        c_t=c_t,
        dz_m=dz_m,
        dz_t=dz_t,
        idz_m=idz_m,
        idz_t=idz_t,
        wp_m=wp_m,
        wm_m=wm_m,
        wp_t=wp_t,
        wm_t=wm_t,
        wpstar=wpstar,
        wmstar=wmstar,
        onezero=onezero,
        zeronk=zeronk,
        h_s=hs,
        h_sl=hsl,
        zmom=zmom,
        ztht=ztht,
        rcoef1=float(rcoef1),
        rcoef2=float(rcoef2),
    )


def _metrics_numpy(
    zmom: Array,
    ztht: Array,
    z_m: Array,
    z_t: Array,
    idz_m: Array,
    inv_dx: float,
    inv_dy: float,
) -> dict[str, Array]:
    nk = int(idz_m.size)
    nj, ni = zmom.shape[1], zmom.shape[2]
    jx = np.empty((nk, nj, ni), dtype=np.float64)
    jy = np.empty_like(jx)
    ijz = np.empty_like(jx)
    logjz = np.empty_like(jx)
    ix = np.empty_like(jx)
    iy = np.empty_like(jx)
    iz = np.empty_like(jx)
    jz = np.empty_like(jx)

    ztht_ix = np.array(ztht, dtype=np.float64, copy=True)
    ztht_ix[nk] = zmom[nk + 1]

    for k in range(nk):
        kk = k + 1
        z_here = zmom[kk]
        z_below = zmom[kk + 1]
        dz = z_here - z_below
        dz_ref = z_m[kk] - z_m[kk + 1]
        jx[k] = (np.roll(z_here, -1, axis=-1) - z_here) * inv_dx
        jy[k] = (np.roll(z_here, -1, axis=-2) - z_here) * inv_dy
        ijz[k] = 1.0 / dz
        jz[k] = dz / dz_ref
        logjz[k] = np.log(jz[k])

        thick_ip = np.roll(ztht_ix[kk], -1, axis=-1) - np.roll(ztht_ix[kk - 1], -1, axis=-1)
        thick_im = np.roll(ztht_ix[kk], 1, axis=-1) - np.roll(ztht_ix[kk - 1], 1, axis=-1)
        thick_jp = np.roll(ztht_ix[kk], -1, axis=-2) - np.roll(ztht_ix[kk - 1], -1, axis=-2)
        thick_jm = np.roll(ztht_ix[kk], 1, axis=-2) - np.roll(ztht_ix[kk - 1], 1, axis=-2)
        ix[k] = np.log(thick_ip / thick_im) * 0.5 * inv_dx
        iy[k] = np.log(thick_jp / thick_jm) * 0.5 * inv_dy

        z_above = zmom[kk - 1]
        dz_up = z_above - z_here
        dz_up_ref = z_m[kk - 1] - z_m[kk]
        iz[k] = np.log((dz / dz_ref) / (dz_up / dz_up_ref)) * idz_m[k]

    return {
        "mc_Jx": jx,
        "mc_Jy": jy,
        "mc_iJz": ijz,
        "mc_logJz": logjz,
        "mc_Ix": ix,
        "mc_Iy": iy,
        "mc_Iz": iz,
        "Jz": jz,
    }


def compute_fislh_metrics(
    vgrid: FISLHVerticalGrid,
    inv_dx: float,
    inv_dy: float,
    h_s: Optional[Array] = None,
    h_sl: Optional[Array] = None,
) -> FISLHMetrics:
    """Compute GVM metrics. Calls the Mojo kernel when registered; else NumPy."""
    vg = vgrid
    if h_s is not None:
        vg = build_fislh_vertical_grid(
            vg.z_m[1 : vg.nk + 1],
            h_s,
            h_sl=vg.h_sl if h_sl is None else h_sl,
            rcoef1=vg.rcoef1,
            rcoef2=vg.rcoef2,
            zsrf=vg.zsrf,
        )

    nk, nj, ni = vg.nk, vg.h_s.shape[0], vg.h_s.shape[1]
    jx = np.empty((nk, nj, ni), dtype=np.float64)
    jy = np.empty_like(jx)
    ijz = np.empty_like(jx)
    logjz = np.empty_like(jx)
    ix = np.empty_like(jx)
    iy = np.empty_like(jx)
    iz = np.empty_like(jx)
    jz = np.empty_like(jx)

    kern = _kernel("py_fislh_vertical_metrics")
    if kern is None:
        kern = _kernel("fislh_vertical_metrics")
    if kern is not None:
        kern(
            jx, jy, ijz, logjz, ix, iy, iz, jz,
            _c64(vg.zmom), _c64(vg.ztht), _c64(vg.z_m), _c64(vg.z_t), _c64(vg.idz_m),
            (nk, nj, ni, float(inv_dx), float(inv_dy)),
        )
    else:
        met = _metrics_numpy(vg.zmom, vg.ztht, vg.z_m, vg.z_t, vg.idz_m, float(inv_dx), float(inv_dy))
        jx, jy, ijz = met["mc_Jx"], met["mc_Jy"], met["mc_iJz"]
        logjz, ix, iy, iz, jz = met["mc_logJz"], met["mc_Ix"], met["mc_Iy"], met["mc_Iz"], met["Jz"]

    return FISLHMetrics(
        mc_Jx=jx,
        mc_Jy=jy,
        mc_iJz=ijz,
        mc_logJz=logjz,
        mc_Ix=ix,
        mc_Iy=iy,
        mc_Iz=iz,
        Jz=jz,
        zmom=vg.zmom,
        ztht=vg.ztht,
    )


def _matvec_hlt_numpy(vec: Array, stencil15: Array) -> Array:
    nk, nj, ni = vec.shape
    out = np.empty_like(vec)
    km = np.maximum(np.arange(nk) - 1, 0)
    kp = np.minimum(np.arange(nk) + 1, nk - 1)
    v = vec
    s = stencil15
    for k in range(nk):
        k_m = int(km[k])
        k_p = int(kp[k])
        acc = s[k, :, :, 0] * v[k]
        acc = acc + s[k, :, :, 1] * np.roll(v[k], 1, axis=-1)
        acc = acc + s[k, :, :, 2] * np.roll(v[k], -1, axis=-1)
        acc = acc + s[k, :, :, 3] * v[k_m]
        acc = acc + s[k, :, :, 4] * v[k_p]
        acc = acc + s[k, :, :, 5] * np.roll(v[k_m], 1, axis=-1)
        acc = acc + s[k, :, :, 6] * np.roll(v[k_p], 1, axis=-1)
        acc = acc + s[k, :, :, 7] * np.roll(v[k_m], -1, axis=-1)
        acc = acc + s[k, :, :, 8] * np.roll(v[k_p], -1, axis=-1)
        acc = acc + s[k, :, :, 9] * np.roll(v[k], 1, axis=-2)
        acc = acc + s[k, :, :, 10] * np.roll(v[k], -1, axis=-2)
        acc = acc + s[k, :, :, 11] * np.roll(v[k_m], 1, axis=-2)
        acc = acc + s[k, :, :, 12] * np.roll(v[k_p], 1, axis=-2)
        acc = acc + s[k, :, :, 13] * np.roll(v[k_m], -1, axis=-2)
        acc = acc + s[k, :, :, 14] * np.roll(v[k_p], -1, axis=-2)
        out[k] = acc
    return out


def matvec_hlt_15pt(
    vec: Array,
    stencil15: Array,
    out: Optional[Array] = None,
) -> Array:
    """Apply the fused 15-point stencil (matvec_hlt.F90) on a periodic C-grid.

    ``vec`` is (nk, nj, ni); ``stencil15`` is (nk, nj, ni, 15) with Fortran
    neighbour ordering: point, west, east, km, kp, west-km, west-kp, east-km,
    east-kp, south, north, south-km, south-kp, north-km, north-kp.

    The return value is a valid matvec for ``solve_helmholtz_fgmres``.
    """
    v64 = np.ascontiguousarray(vec, dtype=np.float64)
    s64 = np.ascontiguousarray(stencil15, dtype=np.float64)
    if v64.ndim != 3:
        raise ValueError(f"vec must be 3D (nk, nj, ni), got {v64.shape}")
    nk, nj, ni = v64.shape
    if s64.shape != (nk, nj, ni, 15):
        raise ValueError(f"stencil15 must have shape {(nk, nj, ni, 15)}, got {s64.shape}")

    prod = out if out is not None else np.empty_like(v64)
    prod64 = np.ascontiguousarray(prod, dtype=np.float64)
    kern = _kernel("py_matvec_hlt_15pt_periodic")
    if kern is None:
        kern = _kernel("matvec_hlt_15pt_periodic")
    if kern is not None:
        kern(prod64, v64, s64, (nk, nj, ni))
        if out is not None and prod is not prod64:
            np.copyto(out, prod64)
            return out
        return prod64

    result = _matvec_hlt_numpy(v64, s64)
    if out is not None:
        np.copyto(out, result)
        return out
    return result


def pack_helmholtz_stencil15(
    lz: Array,
    inv_dx: float,
    inv_dy: float,
    nj: int,
    ni: int,
) -> Array:
    """Pack the separable 7-point operator (lap_H + L_z) into a 15-point stencil.

    Cross terms (indices 5..8 and 11..14) are identically zero, so
    ``matvec_hlt_15pt`` reproduces ``gem_mojo.solver.matvec_p``.
    """
    lz64 = np.ascontiguousarray(lz, dtype=np.float64)
    if lz64.ndim != 2 or lz64.shape[0] != lz64.shape[1]:
        raise ValueError("L_z must be square (nk, nk)")
    nk = int(lz64.shape[0])
    idx2 = float(inv_dx) * float(inv_dx)
    idy2 = float(inv_dy) * float(inv_dy)
    stencil = np.zeros((nk, nj, ni, 15), dtype=np.float64)
    for k in range(nk):
        stencil[k, :, :, 0] = lz64[k, k] - 2.0 * idx2 - 2.0 * idy2
        stencil[k, :, :, 1] = idx2
        stencil[k, :, :, 2] = idx2
        stencil[k, :, :, 9] = idy2
        stencil[k, :, :, 10] = idy2
        if k > 0:
            stencil[k, :, :, 3] = lz64[k, k - 1]
        if k < nk - 1:
            stencil[k, :, :, 4] = lz64[k, k + 1]
    return stencil


def _avg_x_u(f: Array) -> Array:
    return 0.5 * (f + np.roll(f, -1, axis=-1))


def _avg_y_v(f: Array) -> Array:
    return 0.5 * (f + np.roll(f, -1, axis=-2))


def _bar_zM(f: Array, vg: FISLHVerticalGrid) -> Array:
    nk = vg.nk
    out = np.empty_like(f)
    for k in range(nk):
        km = max(k - 1, 0)
        out[k] = vg.wp_m[k] * f[k] + vg.wm_m[k] * f[km]
    return out


def fislh_rhs(
    st: FISLHState,
    vg: FISLHVerticalGrid,
    metrics: FISLHMetrics,
    inv_dx: float,
    inv_dy: float,
    dt: float = 300.0,
    b_a: float = 0.6,
    tstr: float = 240.0,
    hydrostatic: bool = False,
    fcor_u: Optional[Array] = None,
    fcor_v: Optional[Array] = None,
    tyoa: Optional[Array] = None,
    tyoav: Optional[Array] = None,
    bar1: float = 1.0,
) -> dict[str, Array]:
    """Explicit FISL-H RHS (Ru, Rv, Rc, Rt, Rw, Rf) matching fislh_rhs.F90.

    Cartesian periodic C-grid. Physics tendencies default to zero.
    Accumulates in float64.
    """
    u = _c64(st.u)
    v = _c64(st.v)
    w = _c64(st.w)
    t = _c64(st.t)
    zd = _c64(st.zd)
    q = _c64(st.q)
    fis0 = _c64(st.fis0)
    nk, nj, ni = u.shape
    if q.shape[0] != nk + 1:
        raise ValueError(f"q must have shape (nk+1, nj, ni), got {q.shape}")

    inv_t = 1.0 / (float(dt) * float(b_a))
    beta = (1.0 - float(b_a)) / float(b_a)
    nstr2 = GRAV * GRAV / (CPD * float(tstr))
    cstr2 = RGASD * float(tstr) / (1.0 - CAPPA)
    mu_h = nstr2 / GRAV
    epsi = GRAV / cstr2
    w3 = float(bar1) * 0.5 / (CPD * float(tstr))
    w4 = float(bar1) * epsi / GRAV
    inv_fi = 1.0 / (GRAV * float(vg.z_m[1]))

    f_u = np.zeros((nj, ni), dtype=np.float64) if fcor_u is None else _c64(fcor_u)
    f_v = np.zeros((nj, ni), dtype=np.float64) if fcor_v is None else _c64(fcor_v)
    ty = np.zeros(nj, dtype=np.float64) if tyoa is None else np.asarray(tyoa, dtype=np.float64)
    tyv = np.zeros(nj, dtype=np.float64) if tyoav is None else np.asarray(tyoav, dtype=np.float64)

    t_m = _bar_zM(t, vg)
    ru = np.empty_like(u)
    rv = np.empty_like(v)
    rc = np.empty_like(u)
    rt = np.empty_like(u)
    rw = np.zeros_like(u)
    rf = np.empty_like(u)

    log_t = np.log(t / float(tstr))
    log_p = np.log((q[:nk] - fis0[None, :, :]) * inv_fi + 1.0)

    for k in range(nk):
        km = max(k - 1, 0)
        t_u = 0.5 * (t_m[k] + np.roll(t_m[k], -1, axis=-1)) / float(tstr)
        v_u = 0.25 * (
            v[k] + np.roll(v[k], 1, axis=-2) + np.roll(v[k], -1, axis=-1) + np.roll(np.roll(v[k], -1, axis=-1), 1, axis=-2)
        )
        # Vertical q gradient at U points, averaged in x; iJz > 0 with
        # (q_above - q_below) matching Fortran (q(k+1)-q(k))*iJz_fortran.
        dq_k = (q[k] - q[k + 1]) * metrics.mc_iJz[k]
        dq_km = (q[km] - q[k]) * metrics.mc_iJz[km]
        dq_u = vg.wp_m[k] * 0.5 * (np.roll(dq_k, -1, axis=-1) + dq_k) + vg.wm_m[k] * 0.5 * (
            np.roll(dq_km, -1, axis=-1) + dq_km
        )
        ru[k] = inv_t * u[k] - beta * (
            t_u * (np.roll(q[k], -1, axis=-1) - q[k]) * float(inv_dx)
            - (f_u + ty[:, None] * u[k]) * v_u
        ) + beta * t_u * metrics.mc_Jx[k] * dq_u

        t_v = 0.5 * (t_m[k] + np.roll(t_m[k], -1, axis=-2)) / float(tstr)
        u_v = 0.25 * (
            u[k] + np.roll(u[k], 1, axis=-1) + np.roll(u[k], -1, axis=-2) + np.roll(np.roll(u[k], 1, axis=-1), -1, axis=-2)
        )
        dq_v = vg.wp_m[k] * 0.5 * (np.roll(dq_k, -1, axis=-2) + dq_k) + vg.wm_m[k] * 0.5 * (
            np.roll(dq_km, -1, axis=-2) + dq_km
        )
        rv[k] = inv_t * v[k] - beta * (
            t_v * (np.roll(q[k], -1, axis=-2) - q[k]) * float(inv_dy)
            + (f_v + tyv[:, None] * u_v) * u_v
        ) + beta * t_v * metrics.mc_Jy[k] * dq_v

        rt[k] = inv_t * (log_t[k] - w3 * (q[k + 1] + q[k])) - beta * mu_h * w[k]
        rf[k] = inv_t * (metrics.ztht[k + 1] - vg.z_t[k + 1]) * float(bar1) - beta * (
            vg.wpstar[k] * zd[k] + vg.wmstar[k] * zd[km] - w[k]
        )

        hdiv = (u[k] - np.roll(u[k], 1, axis=-1)) * float(inv_dx) + (
            v[k] - np.roll(v[k], 1, axis=-2)
        ) * float(inv_dy)
        zdiv = (zd[k] * vg.wpstar[k] + (vg.wmstar[k] - vg.onezero[k]) * zd[km]) * vg.idz_m[k]
        metric_div = 0.5 * (
            metrics.mc_Ix[k] * (u[k] + np.roll(u[k], 1, axis=-1))
            + metrics.mc_Iy[k] * (v[k] + np.roll(v[k], 1, axis=-2))
        ) + metrics.mc_Iz[k] * (vg.wp_m[k] * zd[k] + vg.wm_m[k] * vg.onezero[k] * zd[km])
        w_avg = vg.wp_m[k] * w[k] + vg.onezero[k] * vg.wm_m[k] * w[km]
        rc[k] = (
            inv_t * w4 * q[k]
            + inv_t * metrics.mc_logJz[k]
            - beta * (hdiv + zdiv + metric_div - epsi * w_avg)
            + (1.0 - float(bar1)) * inv_t * log_p[k]
        )

        if not hydrostatic:
            t_ratio = t[k] / float(tstr)
            dqdz = (q[k] - q[k + 1]) * metrics.mc_iJz[k]
            rw[k] = inv_t * w[k] - beta * t_ratio * (dqdz - GRAV * (1.0 - 1.0 / t_ratio))

    return {"ru": ru, "rv": rv, "rc": rc, "rt": rt, "rw": rw, "rf": rf}


def isothermal_rest_state(
    vg: FISLHVerticalGrid,
    tstr: float = 240.0,
) -> FISLHState:
    """Isothermal hydrostatic rest: u=v=w=zd=q=0, T=T*, fis0=g h_s."""
    nj, ni = vg.h_s.shape
    nk = vg.nk
    return FISLHState(
        u=np.zeros((nk, nj, ni), dtype=np.float64),
        v=np.zeros((nk, nj, ni), dtype=np.float64),
        w=np.zeros((nk, nj, ni), dtype=np.float64),
        t=np.full((nk, nj, ni), float(tstr), dtype=np.float64),
        zd=np.zeros((nk, nj, ni), dtype=np.float64),
        q=np.zeros((nk + 1, nj, ni), dtype=np.float64),
        fis0=GRAV * vg.h_s,
    )
