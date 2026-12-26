"""Phase 1 Python API wrapping Mojo 1.2 kernels for GEM FISL-P grid & diagnostics."""

from __future__ import annotations

from typing import Any, Optional

import numpy as np

from ._mojo import get_kernels
from .state import (
    HorizontalMetrics,
    VerticalGrid,
    VerticalOperators,
)

EARTH_RADIUS: float = 6.37122e6
OMEGA: float = 7.2921e-5
GRAV: float = 9.80616
RGASD: float = 287.05
CPD: float = 1004.675
CAPPA: float = RGASD / CPD
PREF: float = 100000.0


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
) -> HorizontalMetrics:
    """Build Arakawa C-grid horizontal metrics using the Mojo kernel (Chunk 1.1)."""
    k = get_kernels()
    x = np.empty(ni, dtype=np.float64)
    xu = np.empty(ni, dtype=np.float64)
    y = np.empty(nj, dtype=np.float64)
    yv = np.empty(nj, dtype=np.float64)
    cy = np.empty(nj, dtype=np.float64)
    cyv = np.empty(nj, dtype=np.float64)
    inv_dx_m = np.empty(nj, dtype=np.float64)
    inv_dy_m = np.empty(nj, dtype=np.float64)
    tyoa = np.empty(nj, dtype=np.float64)
    tyoav = np.empty(nj, dtype=np.float64)
    fcor_u = np.empty((nj, ni), dtype=np.float64)
    fcor_v = np.empty((nj, ni), dtype=np.float64)
    area = np.empty((nj, ni), dtype=np.float64)

    k.build_horizontal_metrics(
        x, xu, y, yv, cy, cyv, inv_dx_m, inv_dy_m, tyoa, tyoav, fcor_u, fcor_v, area,
        (ni, nj, float(dx_deg), float(dy_deg), float(x0_deg), float(y0_deg),
         float(radius), float(omega), 1 if spherical_metric else 0),
    )
    hx = float(np.deg2rad(dx_deg))
    hy = float(np.deg2rad(dy_deg))
    return HorizontalMetrics(
        x=x, xu=xu, y=y, yv=yv, hx=hx, hy=hy,
        cy=cy, cyv=cyv, inv_dx_m=inv_dx_m, inv_dy_m=inv_dy_m,
        inv_dy_v=1.0 / (radius * hy),
        tyoa=tyoa, tyoav=tyoav, fcor_u=fcor_u, fcor_v=fcor_v, area=area,
    )


def from_aether_grid(aether_grid: Any, spherical_metric: bool = True) -> HorizontalMetrics:
    """Construct GEM HorizontalMetrics directly from an `aether` regular/rotated grid."""
    lon = np.asarray(aether_grid.lon, dtype=np.float64)
    lat = np.asarray(aether_grid.lat, dtype=np.float64)
    lon_1d = lon[0, :] if lon.ndim == 2 else lon
    lat_1d = lat[:, 0] if lat.ndim == 2 else lat
    ni = int(lon_1d.size)
    nj = int(lat_1d.size)
    dx_deg = float(lon_1d[1] - lon_1d[0])
    dy_deg = float(lat_1d[1] - lat_1d[0])
    return build_horizontal_metrics(
        ni=ni, nj=nj, dx_deg=dx_deg, dy_deg=dy_deg,
        x0_deg=float(lon_1d[0]), y0_deg=float(lat_1d[0]),
        spherical_metric=spherical_metric,
    )


def build_vertical_grid_fislp(
    hyb_m: np.ndarray,
    rcoef1: float = 1.0,
    rcoef2: float = 1.0,
    pref: float = PREF,
    autobar: bool = False,
) -> VerticalGrid:
    """Build FISL-P Charney-Phillips vertical coordinate via Mojo kernel (Chunk 1.2)."""
    hyb = np.ascontiguousarray(hyb_m, dtype=np.float64)
    nk = int(hyb.size)
    if nk < 2:
        raise ValueError("Need at least 2 vertical levels.")

    a_m = np.empty(nk + 1, dtype=np.float64)
    b_m = np.empty(nk + 1, dtype=np.float64)
    a_t = np.empty(nk + 1, dtype=np.float64)
    b_t = np.empty(nk + 1, dtype=np.float64)
    z_m = np.empty(nk + 2, dtype=np.float64)
    z_t = np.empty(nk + 2, dtype=np.float64)
    z_x = np.empty(nk + 1, dtype=np.float64)
    dz_m = np.empty(nk, dtype=np.float64)
    dz_t = np.empty(nk, dtype=np.float64)
    idz_m = np.empty(nk, dtype=np.float64)
    idz_t = np.empty(nk, dtype=np.float64)
    dbdz_m = np.empty(nk, dtype=np.float64)
    dbdz_t = np.empty(nk, dtype=np.float64)
    wp_m = np.empty(nk, dtype=np.float64)
    wm_m = np.empty(nk, dtype=np.float64)
    wp_t = np.empty(nk, dtype=np.float64)
    wm_t = np.empty(nk, dtype=np.float64)
    wp_M = np.empty(nk, dtype=np.float64)
    wm_M = np.empty(nk, dtype=np.float64)
    wp_A = np.empty(nk, dtype=np.float64)
    wm_A = np.empty(nk, dtype=np.float64)
    wp_C = np.empty(nk, dtype=np.float64)
    wm_C = np.empty(nk, dtype=np.float64)
    wpstar = np.empty(nk, dtype=np.float64)
    wmstar = np.empty(nk, dtype=np.float64)
    bzz = np.empty(nk, dtype=np.float64)
    onezero = np.empty(nk + 1, dtype=np.float64)

    k = get_kernels()
    k.build_vertical_grid_fislp(
        hyb, a_m, b_m, a_t, b_t, z_m, z_t, z_x,
        dz_m, dz_t, idz_m, idz_t, dbdz_m, dbdz_t,
        wp_m, wm_m, wp_t, wm_t, wp_M, wm_M, wp_A, wm_A, wp_C, wm_C,
        wpstar, wmstar, bzz, onezero,
        (nk, float(rcoef1), float(rcoef2), float(pref), 1 if autobar else 0),
    )

    return VerticalGrid(
        nk=nk, ztop=float(z_m[0]), zsrf=float(a_m[nk]),
        a_m=a_m, b_m=b_m, c_m=np.zeros(nk + 1, dtype=np.float64),
        a_t=a_t, b_t=b_t, c_t=np.zeros(nk + 1, dtype=np.float64),
        z_m=z_m, z_t=z_t, z_x=z_x,
        dz_m=dz_m, dz_t=dz_t, idz_m=idz_m, idz_t=idz_t,
        dbdz_m=dbdz_m, dbdz_t=dbdz_t,
        dcdz_m=np.zeros(nk, dtype=np.float64), dcdz_t=np.zeros(nk, dtype=np.float64),
        wp_m=wp_m, wm_m=wm_m, wp_t=wp_t, wm_t=wm_t,
        wp_M=wp_M, wm_M=wm_M, wp_A=wp_A, wm_A=wm_A, wp_C=wp_C, wm_C=wm_C,
        wpstar=wpstar, wmstar=wmstar, bzz=bzz, onezero=onezero,
    )


def build_vertical_operators_fislp(
    vgrid: VerticalGrid,
    dt: float,
    b_a: float = 0.6,
    hydrostatic: bool = False,
    tstr: float = 240.0,
    autobar: bool = False,
) -> VerticalOperators:
    """Assemble exact set_dync + set_oprz vertical operators and eigenmodes (Chunk 1.3)."""
    nk = vgrid.nk
    tau = dt * b_a
    inv_t = 1.0 / tau
    beta = (1.0 - b_a) / b_a
    igt = 0.0 if hydrostatic else inv_t / GRAV
    igt2 = igt * (inv_t / GRAV)
    epsi = RGASD * tstr * igt2
    gama = (inv_t * inv_t) / (RGASD * tstr * (CAPPA + epsi))
    bar1 = 0.0 if autobar else 1.0

    css = (1.0 / gama) / (vgrid.idz_t[-1] + CAPPA * vgrid.wpstar[-1])
    w2_bc = vgrid.wmstar[-1] * gama * vgrid.idz_t[-2]
    alfas = css * (gama * vgrid.idz_t[-1] + w2_bc)
    betas = -css * w2_bc
    w1_p = gama * vgrid.idz_t[-1] * (vgrid.idz_m[-1] + vgrid.wp_m[-1]) / vgrid.wpstar[-1]
    w2_p = ((1.0 - CAPPA) * vgrid.wp_m[-1] + vgrid.idz_m[-1] - vgrid.wp_A[-1] * vgrid.idz_t[-1]) * gama * epsi
    cssp = css * (w1_p - w2_p)

    bar0 = 0.0
    if autobar:
        bar0 = (inv_t * inv_t) / (RGASD * tstr * (vgrid.z_m[nk + 1] - vgrid.z_m[1]))
        alfas, betas, css, cssp = 1.0, 0.0, 0.0, 0.0

    f_alfas = 0.5 * vgrid.wmstar[-1] + vgrid.wpstar[-1] * alfas
    f_betas = 0.5 * vgrid.wmstar[-1] + vgrid.wpstar[-1] * betas

    opszp2 = np.zeros((nk, nk), dtype=np.float64)
    opszpl = np.zeros((nk, nk), dtype=np.float64)
    opszpm = np.zeros((nk, nk), dtype=np.float64)

    opszp2[0, 0] = -vgrid.idz_t[0] * gama * vgrid.idz_m[0]
    opszp2[0, 1] = +vgrid.idz_t[0] * gama * vgrid.idz_m[0]
    for k in range(1, nk - 1):
        opszp2[k, k - 1] = +vgrid.idz_t[k - 1] * gama * vgrid.idz_m[k]
        opszp2[k, k] = -(vgrid.idz_t[k - 1] + vgrid.idz_t[k]) * gama * vgrid.idz_m[k]
        opszp2[k, k + 1] = +vgrid.idz_t[k] * gama * vgrid.idz_m[k]
    opszp2[nk - 1, nk - 2] = vgrid.idz_m[-1] / vgrid.wpstar[-1] * (vgrid.idz_t[-2] * gama + vgrid.idz_t[-1] * gama * betas)
    opszp2[nk - 1, nk - 1] = -vgrid.idz_m[-1] / vgrid.wpstar[-1] * (vgrid.idz_t[-2] * gama + vgrid.idz_t[-1] * gama * (1.0 - alfas))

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

    opszpm[0, 0] = vgrid.wp_m[0] * 0.5 * gama * epsi
    opszpm[0, 1] = vgrid.wp_m[0] * 0.5 * gama * epsi
    for k in range(1, nk - 1):
        opszpm[k, k - 1] = vgrid.wm_m[k] * 0.5 * gama * epsi
        opszpm[k, k] = (vgrid.wm_m[k] + vgrid.wp_m[k]) * 0.5 * gama * epsi
        opszpm[k, k + 1] = vgrid.wp_m[k] * 0.5 * gama * epsi
    opszpm[nk - 1, nk - 2] = (vgrid.wm_A[-1] * 0.5 + vgrid.wp_A[-1] * f_betas) * gama * epsi
    opszpm[nk - 1, nk - 1] = (vgrid.wm_A[-1] * 0.5 + vgrid.wp_A[-1] * f_alfas) * gama * epsi
    opszpm *= 1.0 - CAPPA

    lz_matrix = bar1 * (opszp2 + opszpl - opszpm) - bar0 * np.eye(nk)
    evals, right_evec = np.linalg.eig(lz_matrix)
    evals = np.real(evals)
    right_evec = np.real(right_evec)
    order = np.argsort(evals)[::-1]
    evals = np.ascontiguousarray(evals[order])
    right_evec = np.ascontiguousarray(right_evec[:, order])
    left_evec = np.ascontiguousarray(np.linalg.inv(right_evec))

    return VerticalOperators(
        opszp2=opszp2, opszpl=opszpl, opszpm=opszpm,
        lz_matrix=lz_matrix, eigenvalues=evals,
        right_evec=right_evec, left_evec=left_evec,
        tau=tau, inv_t=inv_t, beta=beta, igt=igt, igt2=igt2,
        epsi=epsi, gama=gama, alfas=alfas, betas=betas,
        css=css, cssp=cssp, bar0=bar0, bar1=bar1,
    )


def diag_fip(
    vgrid: VerticalGrid,
    s: np.ndarray,
    sl: np.ndarray,
    t: np.ndarray,
    q: np.ndarray,
    fis0: np.ndarray,
    tstr: float = 240.0,
    hydrostatic: bool = False,
    out: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Mojo-accelerated upward geopotential perturbation integration (diag_fip.F90)."""
    nk = vgrid.nk
    nj, ni = s.shape
    fip = out if out is not None else np.empty((nk + 1, nj, ni), dtype=np.float64)
    k = get_kernels()
    k.diag_fip_fislp(
        fip,
        np.ascontiguousarray(s, dtype=np.float64),
        np.ascontiguousarray(sl, dtype=np.float64),
        np.ascontiguousarray(t, dtype=np.float64),
        np.ascontiguousarray(q, dtype=np.float64),
        np.ascontiguousarray(fis0, dtype=np.float64),
        vgrid.dz_t, vgrid.dbdz_t, vgrid.dcdz_t,
        vgrid.wpstar, vgrid.wmstar, vgrid.wp_t, vgrid.wm_t, vgrid.onezero,
        (nk, nj, ni, float(tstr), 1 if hydrostatic else 0),
    )
    return fip


def diag_mu(
    vgrid: VerticalGrid,
    q: np.ndarray,
    s: np.ndarray,
    sl: np.ndarray,
    out: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Mojo-accelerated non-hydrostatic acceleration ratio mu = dp/dpi - 1 (diag_mu.F90)."""
    nk = vgrid.nk
    nj, ni = s.shape
    mu = out if out is not None else np.empty((nk, nj, ni), dtype=np.float64)
    k = get_kernels()
    k.diag_mu_fislp(
        mu,
        np.ascontiguousarray(q, dtype=np.float64),
        np.ascontiguousarray(s, dtype=np.float64),
        np.ascontiguousarray(sl, dtype=np.float64),
        vgrid.idz_t, vgrid.dbdz_t, vgrid.dcdz_t,
        vgrid.wpstar, vgrid.wmstar, vgrid.wp_t, vgrid.wm_t,
        (nk, nj, ni),
    )
    return mu
