"""Pure-NumPy float64 executable specification of GEM 5.2 FISL-P grid & diagnostics.

Mirrors the exact discrete formulas in:
  - src/gemdyn/src/base/set_geomh.F90
  - src/gemdyn/src/base/set_zeta.F90
  - src/gemdyn/src/base/set_oprz.F90
  - src/gemdyn/src/base/diag_fip.F90
  - src/gemdyn/src/base/diag_mu.F90

Used both as a self-contained verification oracle before Fortran dumps are
generated and as a human-readable mathematical reference for Mojo implementations.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# GEM physical constants (tdpack / dcst_mod.F90)
EARTH_RADIUS: float = 6.37122e6  # Dcst_rayt_8 [m]
OMEGA: float = 7.2921e-5         # Dcst_omega_8 [rad/s]
GRAV: float = 9.80616            # grav_8 [m/s^2]
RGASD: float = 287.05            # rgasd_8 [J/(kg K)]
CPD: float = 1004.675            # cpd_8 [J/(kg K)]
CAPPA: float = RGASD / CPD       # cappa_8
PREF: float = 100000.0           # Cstv_pref_8 [Pa]


@dataclass(frozen=True)
class HorizontalMetricsSpec:
    """Arakawa C-grid horizontal metrics matching set_geomh.F90."""

    x: np.ndarray        # (ni,) longitude [rad] at Q/V
    xu: np.ndarray       # (ni,) longitude [rad] at U
    y: np.ndarray        # (nj,) latitude [rad] at Q/U
    yv: np.ndarray       # (nj,) latitude [rad] at V
    hx: float            # dlambda [rad]
    hy: float            # dphi [rad]
    cy: np.ndarray       # cos(y)
    cyv: np.ndarray      # cos(yv)
    inv_dx_m: np.ndarray # 1 / (a * cos(y) * dlambda)
    inv_dy_m: np.ndarray # 1 / (a * cos(y) * dphi)
    inv_dy_v: float      # 1 / (a * dphi)
    tyoa: np.ndarray     # tan(y) / a
    tyoav: np.ndarray    # tan(yv) / a
    fcor_u: np.ndarray   # (nj, ni) Coriolis at U
    fcor_v: np.ndarray   # (nj, ni) Coriolis at V
    area: np.ndarray     # (nj, ni) cell area [m^2]


def build_horizontal_metrics(
    ni: int,
    nj: int,
    dx_deg: float,
    dy_deg: float,
    x0_deg: float,
    y0_deg: float,
    radius: float = EARTH_RADIUS,
    omega: float = OMEGA,
    spherical_metric: bool = True,
) -> HorizontalMetricsSpec:
    """Construct exact Arakawa C-grid metrics (set_geomh.F90)."""
    hx = np.deg2rad(dx_deg)
    hy = np.deg2rad(dy_deg)
    x = np.deg2rad(x0_deg) + np.arange(ni, dtype=np.float64) * hx
    xu = x + 0.5 * hx
    y = np.deg2rad(y0_deg) + np.arange(nj, dtype=np.float64) * hy
    yv = y + 0.5 * hy

    cy = np.cos(y)
    cyv = np.cos(yv)
    inv_dx_m = 1.0 / (radius * cy * hx)
    inv_dy_v = 1.0 / (radius * hy)
    inv_dy_m = inv_dy_v / cy

    if spherical_metric:
        tyoa = np.tan(y) / radius
        tyoav = np.tan(yv) / radius
    else:
        tyoa = np.zeros_like(y)
        tyoav = np.zeros_like(yv)

    fcor_u = np.broadcast_to((2.0 * omega * np.sin(y))[:, None], (nj, ni)).copy()
    fcor_v = np.broadcast_to((2.0 * omega * np.sin(yv))[:, None], (nj, ni)).copy()
    area = np.broadcast_to((radius * radius * hx * hy * cy)[:, None], (nj, ni)).copy()

    return HorizontalMetricsSpec(
        x=x,
        xu=xu,
        y=y,
        yv=yv,
        hx=hx,
        hy=hy,
        cy=cy,
        cyv=cyv,
        inv_dx_m=inv_dx_m,
        inv_dy_m=inv_dy_m,
        inv_dy_v=inv_dy_v,
        tyoa=tyoa,
        tyoav=tyoav,
        fcor_u=fcor_u,
        fcor_v=fcor_v,
        area=area,
    )


@dataclass(frozen=True)
class VerticalGridSpec:
    """Charney-Phillips FISL-P vertical coordinate arrays (set_zeta.F90)."""

    nk: int
    ztop: float
    zsrf: float
    a_m: np.ndarray      # (nk+1,) momentum zeta_m(1..nk+1)
    b_m: np.ndarray      # (nk+1,)
    c_m: np.ndarray      # (nk+1,)
    a_t: np.ndarray      # (nk+1,) thermo zeta_t(1..nk+1)
    b_t: np.ndarray      # (nk+1,)
    c_t: np.ndarray      # (nk+1,)
    z_m: np.ndarray      # (nk+2,) indexed 0..nk+1
    z_t: np.ndarray      # (nk+2,) indexed 0..nk+1
    z_x: np.ndarray      # (nk+1,) indexed 0..nk
    dz_m: np.ndarray     # (nk,)
    dz_t: np.ndarray     # (nk,)
    idz_m: np.ndarray    # (nk,)
    idz_t: np.ndarray    # (nk,)
    dbdz_m: np.ndarray   # (nk,)
    dbdz_t: np.ndarray   # (nk,)
    dcdz_m: np.ndarray   # (nk,)
    dcdz_t: np.ndarray   # (nk,)
    wp_m: np.ndarray     # (nk,)
    wm_m: np.ndarray     # (nk,)
    wp_t: np.ndarray     # (nk,)
    wm_t: np.ndarray     # (nk,)
    wp_M: np.ndarray     # (nk,)
    wm_M: np.ndarray     # (nk,)
    wp_A: np.ndarray     # (nk,)
    wm_A: np.ndarray     # (nk,)
    wp_C: np.ndarray     # (nk,)
    wm_C: np.ndarray     # (nk,)
    wpstar: np.ndarray   # (nk,)
    wmstar: np.ndarray   # (nk,)
    bzz: np.ndarray      # (nk,)
    onezero: np.ndarray  # (nk+1,)


def build_vertical_grid_fislp(
    hyb_m: np.ndarray,
    rcoef1: float = 1.0,
    rcoef2: float = 1.0,
    pref: float = PREF,
    autobar: bool = False,
) -> VerticalGridSpec:
    """Build FISL-P Charney-Phillips vertical coordinate directly from hyb levels.

    hyb_m: strictly increasing hybrid values in (0, 1) for k=1..nk (top to near-surface).
    Uses the standard GEM B(zeta) hybrid power law with exponent interpolation
    between rcoef1 (top) and rcoef2 (surface).
    """
    hyb = np.asarray(hyb_m, dtype=np.float64)
    nk = hyb.size
    if nk < 2:
        raise ValueError("Need at least 2 vertical levels.")
    if not np.all(np.diff(hyb) > 0):
        raise ValueError("hyb_m must be strictly increasing from top to surface.")

    zsrf = float(np.log(pref))
    # Model lid ztop lies half a layer above k=1
    z_m_inner = np.log(hyb * pref)
    ztop = float(0.5 * (3.0 * z_m_inner[0] - z_m_inner[1]))

    a_m = np.empty(nk + 1, dtype=np.float64)
    a_m[:nk] = z_m_inner
    a_m[nk] = zsrf

    a_t = np.empty(nk + 1, dtype=np.float64)
    a_t[: nk - 1] = 0.5 * (a_m[: nk - 1] + a_m[1:nk])
    a_t[nk - 1] = 0.5 * (a_m[nk - 1] + zsrf) if not autobar else zsrf
    a_t[nk] = zsrf

    def _compute_b(zeta: np.ndarray) -> np.ndarray:
        eta = np.clip((zeta - ztop) / (zsrf - ztop), 0.0, 1.0)
        expn = rcoef2 - (rcoef2 - rcoef1) * eta
        return eta**expn

    b_m = _compute_b(a_m)
    b_m[-1] = 1.0
    b_t = _compute_b(a_t)
    b_t[-1] = 1.0
    c_m = np.zeros(nk + 1, dtype=np.float64)
    c_t = np.zeros(nk + 1, dtype=np.float64)

    # 0-based arrays with index 0 = top (matching Fortran 0:G_nk+1)
    z_m = np.empty(nk + 2, dtype=np.float64)
    z_m[0] = ztop
    z_m[1:] = a_m

    z_t = np.empty(nk + 2, dtype=np.float64)
    z_t[0] = ztop
    z_t[1:] = a_t

    z_x = np.empty(nk + 1, dtype=np.float64)
    z_x[0] = ztop
    z_x[1:nk] = a_t[: nk - 1]
    z_x[nk] = zsrf

    dz_m = z_x[1:] - z_x[:-1]
    idz_m = 1.0 / dz_m
    dz_t = z_m[2 : nk + 2] - z_m[1 : nk + 1]
    idz_t = 1.0 / dz_t

    dbdz_t = (b_m[1:] - b_m[:-1]) * idz_t
    dcdz_t = (c_m[1:] - c_m[:-1]) * idz_t

    dbdz_m = np.empty(nk, dtype=np.float64)
    dcdz_m = np.zeros(nk, dtype=np.float64)
    for k in range(nk):
        if k == 0:
            dbdz_m[k] = (b_t[0] - 0.0) * idz_m[0]
        elif k == nk - 1:
            dbdz_m[k] = (1.0 - b_t[nk - 2]) * idz_m[nk - 1]
        else:
            dbdz_m[k] = (b_t[k] - b_t[k - 1]) * idz_m[k]

    if autobar:
        dbdz_m[:] = 1.0 / (zsrf - z_m[1])

    # Thermo-to-momentum weights (matching set_zeta.F90 lines 302-315)
    wm_M = (z_t[1 : nk + 1] - z_m[1 : nk + 1]) / (z_t[1 : nk + 1] - z_t[0:nk])
    wp_M = 1.0 - wm_M
    wm_C = (z_x[1 : nk + 1] - z_m[1 : nk + 1]) / (z_x[1 : nk + 1] - z_x[0:nk])
    wp_C = 1.0 - wm_C
    wm_A = (z_m[1 : nk + 1] - z_x[0:nk]) / (z_x[1 : nk + 1] - z_x[0:nk])
    wp_A = 1.0 - wm_A

    wm_m = wm_A.copy()
    wp_m = wp_A.copy()

    wp_t = np.full(nk, 0.5, dtype=np.float64)
    wm_t = np.full(nk, 0.5, dtype=np.float64)
    wp_t[-1] = 1.0
    wm_t[-1] = 0.0

    wmstar = np.zeros(nk, dtype=np.float64)
    wpstar = np.ones(nk, dtype=np.float64)
    if not autobar:
        wmstar[-1] = 0.5 * dz_t[-1] / dz_m[-1]
        wpstar[-1] = 1.0 - wmstar[-1]
        wp_m[-1] = wpstar[-1] * wp_A[-1]
        wm_m[-1] = 1.0 - wp_m[-1]

    bzz = np.empty(nk, dtype=np.float64)
    for k in range(nk):
        if k == 0:
            bzz[k] = wp_m[0] * b_t[0]
        elif k == nk - 1:
            bzz[k] = wp_m[k] * 1.0 + wm_m[k] * b_t[k - 1]
        else:
            bzz[k] = wp_m[k] * b_t[k] + wm_m[k] * b_t[k - 1]

    onezero = np.ones(nk + 1, dtype=np.float64)
    onezero[0] = 0.0

    return VerticalGridSpec(
        nk=nk,
        ztop=ztop,
        zsrf=zsrf,
        a_m=a_m,
        b_m=b_m,
        c_m=c_m,
        a_t=a_t,
        b_t=b_t,
        c_t=c_t,
        z_m=z_m,
        z_t=z_t,
        z_x=z_x,
        dz_m=dz_m,
        dz_t=dz_t,
        idz_m=idz_m,
        idz_t=idz_t,
        dbdz_m=dbdz_m,
        dbdz_t=dbdz_t,
        dcdz_m=dcdz_m,
        dcdz_t=dcdz_t,
        wp_m=wp_m,
        wm_m=wm_m,
        wp_t=wp_t,
        wm_t=wm_t,
        wp_M=wp_M,
        wm_M=wm_M,
        wp_A=wp_A,
        wm_A=wm_A,
        wp_C=wp_C,
        wm_C=wm_C,
        wpstar=wpstar,
        wmstar=wmstar,
        bzz=bzz,
        onezero=onezero,
    )


@dataclass(frozen=True)
class VerticalOperatorsSpec:
    """Tridiagonal vertical Helmholtz operators, BC coeffs, and eigendecomposition."""

    opszp2: np.ndarray       # (nk, nk)
    opszpl: np.ndarray       # (nk, nk)
    opszpm: np.ndarray       # (nk, nk)
    lz_matrix: np.ndarray    # (nk, nk) combined vertical operator L_z
    eigenvalues: np.ndarray  # (nk,)
    right_evec: np.ndarray   # (nk, nk) V
    left_evec: np.ndarray    # (nk, nk) V^{-1}
    # Exact set_params / set_dync scalar constants
    tau: float
    inv_t: float
    beta: float
    igt: float
    igt2: float
    epsi: float
    gama: float
    alfas: float
    betas: float
    css: float
    cssp: float
    bar0: float
    bar1: float


def build_vertical_operators_fislp(
    vgrid: VerticalGridSpec,
    dt: float,
    b_a: float = 0.6,
    hydrostatic: bool = False,
    tstr: float = 240.0,
    autobar: bool = False,
) -> VerticalOperatorsSpec:
    """Assemble vertical tridiagonal operators & eigendecomposition (set_dync + set_oprz)."""
    nk = vgrid.nk
    tau = dt * b_a
    inv_t = 1.0 / tau
    beta = (1.0 - b_a) / b_a
    igt = 0.0 if hydrostatic else inv_t / GRAV
    igt2 = igt * (inv_t / GRAV)
    epsi = RGASD * tstr * igt2
    gama = (inv_t * inv_t) / (RGASD * tstr * (CAPPA + epsi))
    bar1 = 0.0 if autobar else 1.0

    # Exact closed-surface lower boundary coefficients (set_dync.F90 lines 113-128)
    css = (1.0 / gama) / (vgrid.idz_t[-1] + CAPPA * vgrid.wpstar[-1])
    w2_bc = vgrid.wmstar[-1] * gama * vgrid.idz_t[-2]
    alfas = css * (gama * vgrid.idz_t[-1] + w2_bc)
    betas = -css * w2_bc
    w1_p = (
        gama
        * vgrid.idz_t[-1]
        * (vgrid.idz_m[-1] + vgrid.wp_m[-1])
        / vgrid.wpstar[-1]
    )
    w2_p = (
        (1.0 - CAPPA) * vgrid.wp_m[-1]
        + vgrid.idz_m[-1]
        - vgrid.wp_A[-1] * vgrid.idz_t[-1]
    ) * gama * epsi
    cssp = css * (w1_p - w2_p)

    bar0 = 0.0
    if autobar:
        bar0 = (inv_t * inv_t) / (RGASD * tstr * (vgrid.z_m[nk + 1] - vgrid.z_m[1]))
        alfas = 1.0
        betas = 0.0
        css = 0.0
        cssp = 0.0

    f_alfas = 0.5 * vgrid.wmstar[-1] + vgrid.wpstar[-1] * alfas
    f_betas = 0.5 * vgrid.wmstar[-1] + vgrid.wpstar[-1] * betas

    opszp2 = np.zeros((nk, nk), dtype=np.float64)
    opszpl = np.zeros((nk, nk), dtype=np.float64)
    opszpm = np.zeros((nk, nk), dtype=np.float64)

    # Second derivative operator (Opr_opszp2_8)
    opszp2[0, 0] = -vgrid.idz_t[0] * gama * vgrid.idz_m[0]
    opszp2[0, 1] = +vgrid.idz_t[0] * gama * vgrid.idz_m[0]
    for k in range(1, nk - 1):
        opszp2[k, k - 1] = +vgrid.idz_t[k - 1] * gama * vgrid.idz_m[k]
        opszp2[k, k] = -(vgrid.idz_t[k - 1] + vgrid.idz_t[k]) * gama * vgrid.idz_m[k]
        opszp2[k, k + 1] = +vgrid.idz_t[k] * gama * vgrid.idz_m[k]
    opszp2[nk - 1, nk - 2] = (
        vgrid.idz_m[-1]
        / vgrid.wpstar[-1]
        * (vgrid.idz_t[-2] * gama + vgrid.idz_t[-1] * gama * betas)
    )
    opszp2[nk - 1, nk - 1] = -(
        vgrid.idz_m[-1]
        / vgrid.wpstar[-1]
        * (vgrid.idz_t[-2] * gama + vgrid.idz_t[-1] * gama * (1.0 - alfas))
    )

    # First derivative operator (Opr_opszpl_8)
    opszpl[0, 0] = -vgrid.wp_m[0] * vgrid.idz_t[0] * gama * (1.0 + epsi) - 0.5 * vgrid.idz_m[0] * gama * epsi
    opszpl[0, 1] = +vgrid.wp_m[0] * vgrid.idz_t[0] * gama * (1.0 + epsi) - 0.5 * vgrid.idz_m[0] * gama * epsi
    for k in range(1, nk - 1):
        opszpl[k, k - 1] = -vgrid.wm_m[k] * vgrid.idz_t[k - 1] * gama * (1.0 + epsi) + 0.5 * vgrid.idz_m[k] * gama * epsi
        opszpl[k, k] = (vgrid.wm_m[k] * vgrid.idz_t[k - 1] - vgrid.wp_m[k] * vgrid.idz_t[k]) * gama * (1.0 + epsi)
        opszpl[k, k + 1] = +vgrid.wp_m[k] * vgrid.idz_t[k] * gama * (1.0 + epsi) - 0.5 * vgrid.idz_m[k] * gama * epsi
    opszpl[nk - 1, nk - 2] = (
        -vgrid.wm_A[-1] * vgrid.idz_t[-2] * gama * (1.0 + epsi)
        + betas * vgrid.wp_A[-1] * vgrid.idz_t[-1] * gama * (1.0 + epsi)
        - vgrid.idz_m[-1] / vgrid.wpstar[-1] * (gama * epsi * f_betas - 0.5 * gama * epsi)
    )
    opszpl[nk - 1, nk - 1] = (
        +vgrid.wm_A[-1] * vgrid.idz_t[-2] * gama * (1.0 + epsi)
        - (1.0 - alfas) * vgrid.wp_A[-1] * vgrid.idz_t[-1] * gama * (1.0 + epsi)
        - vgrid.idz_m[-1] / vgrid.wpstar[-1] * (gama * epsi * f_alfas - 0.5 * gama * epsi)
    )

    # Double average operator (Opr_opszpm_8)
    opszpm[0, 0] = vgrid.wp_m[0] * 0.5 * gama * epsi
    opszpm[0, 1] = vgrid.wp_m[0] * 0.5 * gama * epsi
    for k in range(1, nk - 1):
        opszpm[k, k - 1] = vgrid.wm_m[k] * 0.5 * gama * epsi
        opszpm[k, k] = (vgrid.wm_m[k] + vgrid.wp_m[k]) * 0.5 * gama * epsi
        opszpm[k, k + 1] = vgrid.wp_m[k] * 0.5 * gama * epsi
    opszpm[nk - 1, nk - 2] = (vgrid.wm_A[-1] * 0.5 + vgrid.wp_A[-1] * f_betas) * gama * epsi
    opszpm[nk - 1, nk - 1] = (vgrid.wm_A[-1] * 0.5 + vgrid.wp_A[-1] * f_alfas) * gama * epsi
    opszpm *= 1.0 - CAPPA

    # Combined vertical operator L_z = bar1*(opszp2 + opszpl - opszpm) - bar0*I
    lz_matrix = bar1 * (opszp2 + opszpl - opszpm) - bar0 * np.eye(nk)
    evals, right_evec = np.linalg.eig(lz_matrix)
    evals = np.real(evals)
    right_evec = np.real(right_evec)
    order = np.argsort(evals)[::-1]
    evals = evals[order]
    right_evec = right_evec[:, order]
    left_evec = np.linalg.inv(right_evec)

    return VerticalOperatorsSpec(
        opszp2=opszp2,
        opszpl=opszpl,
        opszpm=opszpm,
        lz_matrix=lz_matrix,
        eigenvalues=evals,
        right_evec=right_evec,
        left_evec=left_evec,
        tau=tau,
        inv_t=inv_t,
        beta=beta,
        igt=igt,
        igt2=igt2,
        epsi=epsi,
        gama=gama,
        alfas=alfas,
        betas=betas,
        css=css,
        cssp=cssp,
        bar0=bar0,
        bar1=bar1,
    )


def diag_fip_fislp(
    vgrid: VerticalGridSpec,
    s: np.ndarray,
    sl: np.ndarray,
    t: np.ndarray,
    q: np.ndarray,
    fis0: np.ndarray,
    tstr: float = 240.0,
    hydrostatic: bool = False,
) -> np.ndarray:
    """Upward vertical integration for geopotential perturbation (diag_fip.F90).

    Inputs use canonical C-order layout:
      s, sl, fis0: (nj, ni)
      t:           (nk, nj, ni)
      q:           (nk+1, nj, ni)
    Returns:
      fip:         (nk+1, nj, ni) float64
    """
    nk = vgrid.nk
    nj, ni = s.shape
    fip = np.empty((nk + 1, nj, ni), dtype=np.float64)
    fip[nk] = fis0.astype(np.float64)

    s64 = s.astype(np.float64)
    sl64 = sl.astype(np.float64)
    t64 = t.astype(np.float64)
    q64 = q.astype(np.float64)

    for k in range(nk - 1, -1, -1):
        w1 = RGASD * vgrid.dz_t[k]
        metric = 1.0 + vgrid.dbdz_t[k] * s64 + vgrid.dcdz_t[k] * sl64
        if hydrostatic:
            fip[k] = fip[k + 1] + w1 * (t64[k] * metric - tstr)
        else:
            km = max(0, k - 1)
            qbar = vgrid.wpstar[k] * q64[k + 1] + vgrid.wmstar[k] * 0.5 * (q64[k] + q64[km])
            qbar = vgrid.wp_t[k] * qbar + vgrid.wm_t[k] * q64[k] * vgrid.onezero[k]
            fip[k] = fip[k + 1] + w1 * (t64[k] * np.exp(-qbar) * metric - tstr)
    return fip


def diag_mu_fislp(
    vgrid: VerticalGridSpec,
    q: np.ndarray,
    s: np.ndarray,
    sl: np.ndarray,
) -> np.ndarray:
    """Compute non-hydrostatic ratio mu = dp/dpi - 1 (diag_mu.F90).

    Returns mu: (nk, nj, ni) float64.
    """
    nk = vgrid.nk
    nj, ni = s.shape
    mu = np.empty((nk, nj, ni), dtype=np.float64)
    s64 = s.astype(np.float64)
    sl64 = sl.astype(np.float64)
    q64 = q.astype(np.float64)

    for k in range(nk):
        km = max(0, k - 1)
        w1 = 1.0 + vgrid.dbdz_t[k] * s64 + vgrid.dcdz_t[k] * sl64
        dqdz = vgrid.idz_t[k] * (q64[k + 1] - q64[k]) / w1
        qbar = vgrid.wpstar[k] * q64[k + 1] + vgrid.wmstar[k] * 0.5 * (q64[k] + q64[km])
        qbar = vgrid.wp_t[k] * qbar + vgrid.wm_t[k] * q64[k]
        mu[k] = np.exp(qbar) * (dqdz + 1.0) - 1.0
    return mu
