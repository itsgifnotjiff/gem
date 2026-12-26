"""Standalone analytical canonical benchmark generators matching GEM 5.2.

Mirrors the exact initial conditions and analytical reference states in:
  - src/gemdyn/src/canonical/wil_case1.F90 (Solid-body advection)
  - src/gemdyn/src/canonical/wil_case2.F90 (Steady geostrophic balance)
  - src/gemdyn/src/base/bubble_fislP_data.F90 (2D/3D Thermal Bubble)
  - src/gemdyn/src/canonical/dcmip_Schaer_mountain.F90 (Schär mountain wave)
  - src/gemdyn/src/canonical/dcmip_tracers11_transport.F90 (DCMIP 1-1 tracers)

These allow validating mathematical invariants and Mojo kernels immediately
without requiring Fortran GEM to be compiled locally.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .grid_spec import EARTH_RADIUS, GRAV, OMEGA, RGASD, CAPPA, PREF, build_horizontal_metrics


@dataclass(frozen=True)
class CanonicalCase:
    """Initial state + exact analytical reference for a canonical dycore test."""

    name: str
    description: str
    ni: int
    nj: int
    nk: int
    fields: dict[str, np.ndarray]
    area_mask: np.ndarray
    metadata: dict[str, Any] = field(default_factory=dict)


def make_williamson_case1(
    ni: int = 64,
    nj: int = 32,
    alpha_rad: float = 0.0,
) -> CanonicalCase:
    """Williamson Case 1: Solid-body cosine-bell advection on the sphere."""
    hm = build_horizontal_metrics(
        ni=ni, nj=nj, dx_deg=360.0 / ni, dy_deg=170.0 / nj, x0_deg=0.0, y0_deg=-85.0
    )
    lon, lat = np.meshgrid(hm.x, hm.y)
    u0 = 2.0 * np.pi * EARTH_RADIUS / (12.0 * 86400.0)

    u = u0 * (np.cos(lat) * np.cos(alpha_rad) + np.sin(lat) * np.cos(lon) * np.sin(alpha_rad))
    v = -u0 * np.sin(lon) * np.sin(alpha_rad)

    lon_c, lat_c = 1.5 * np.pi, 0.0
    r_bell = EARTH_RADIUS / 3.0
    r = EARTH_RADIUS * np.arccos(
        np.clip(
            np.sin(lat_c) * np.sin(lat) + np.cos(lat_c) * np.cos(lat) * np.cos(lon - lon_c),
            -1.0,
            1.0,
        )
    )
    h = np.where(r < r_bell, 500.0 * (1.0 + np.cos(np.pi * r / r_bell)), 0.0)

    return CanonicalCase(
        name="williamson_case1",
        description="Solid-body advection of a cosine bell (exact after 12 days)",
        ni=ni,
        nj=nj,
        nk=1,
        fields={
            "u": u[None, :, :],
            "v": v[None, :, :],
            "h": h[None, :, :],
            "h_exact_12d": h[None, :, :].copy(),
        },
        area_mask=hm.area,
        metadata={"u0": u0, "alpha_rad": alpha_rad, "period_days": 12.0},
    )


def make_williamson_case2(
    ni: int = 64,
    nj: int = 32,
    alpha_rad: float = 0.0,
) -> CanonicalCase:
    """Williamson Case 2: Global steady-state nonlinear geostrophic flow."""
    hm = build_horizontal_metrics(
        ni=ni, nj=nj, dx_deg=360.0 / ni, dy_deg=170.0 / nj, x0_deg=0.0, y0_deg=-85.0
    )
    lon, lat = np.meshgrid(hm.x, hm.y)
    u0 = 2.0 * np.pi * EARTH_RADIUS / (12.0 * 86400.0)
    gh0 = 2.94e4  # m^2/s^2

    u = u0 * (np.cos(lat) * np.cos(alpha_rad) + np.sin(lat) * np.cos(lon) * np.sin(alpha_rad))
    v = -u0 * np.sin(lon) * np.sin(alpha_rad)
    s_term = -np.cos(lon) * np.cos(lat) * np.sin(alpha_rad) + np.sin(lat) * np.cos(alpha_rad)
    phi = gh0 - (EARTH_RADIUS * OMEGA * u0 + 0.5 * u0 * u0) * (s_term**2)

    return CanonicalCase(
        name="williamson_case2",
        description="Steady-state nonlinear geostrophic flow (exact at all t)",
        ni=ni,
        nj=nj,
        nk=1,
        fields={
            "u": u[None, :, :],
            "v": v[None, :, :],
            "phi": phi[None, :, :],
            "phi_exact": phi[None, :, :].copy(),
        },
        area_mask=hm.area,
        metadata={"u0": u0, "gh0": gh0, "alpha_rad": alpha_rad},
    )


def make_thermal_bubble(
    ni: int = 41,
    nj: int = 1,
    nk: int = 30,
    dx_m: float = 10.0,
    dz_m: float = 100.0,
    theta0: float = 303.15,
    dtheta_max: float = 0.5,
    rad_cells: float = 5.0,
) -> CanonicalCase:
    """2D/3D Non-hydrostatic Gaussian warm thermal bubble (THEO_cfgs_bubbleG)."""
    x = (np.arange(ni, dtype=np.float64) - 0.5 * (ni - 1)) * dx_m
    y = np.arange(nj, dtype=np.float64) * dx_m
    # k=0 at top, k=nk-1 near surface
    z = (nk - 0.5 - np.arange(nk, dtype=np.float64)) * dz_m
    zc = 0.25 * nk * dz_m
    r_phys = rad_cells * dx_m

    zz, yy, xx = np.meshgrid(z, y, x, indexing="ij")
    r2 = (xx / r_phys) ** 2 + ((zz - zc) / (rad_cells * dz_m)) ** 2
    theta = theta0 + dtheta_max * np.exp(-r2)

    # Hydrostatically balanced Exner & temperature for neutral background theta0
    exner = 1.0 - (GRAV * zz) / (RGASD / CAPPA * theta0)
    t = theta * exner
    p = PREF * (exner ** (1.0 / CAPPA))
    s = np.log(p[-1] / PREF)

    return CanonicalCase(
        name="thermal_bubble",
        description="Non-hydrostatic Gaussian warm bubble in neutral atmosphere",
        ni=ni,
        nj=nj,
        nk=nk,
        fields={
            "u": np.zeros((nk, nj, ni), dtype=np.float64),
            "v": np.zeros((nk, nj, ni), dtype=np.float64),
            "w": np.zeros((nk, nj, ni), dtype=np.float64),
            "t": t,
            "theta": theta,
            "s": s,
            "fis0": np.zeros((nj, ni), dtype=np.float64),
        },
        area_mask=np.full((nj, ni), dx_m * dx_m, dtype=np.float64),
        metadata={"dx_m": dx_m, "dz_m": dz_m, "theta0": theta0, "dtheta_max": dtheta_max},
    )


def make_dcmip_schar_mountain(
    ni: int = 80,
    nj: int = 1,
    nk: int = 30,
    dx_m: float = 500.0,
    ztop_m: float = 20000.0,
    u0: float = 10.0,
    t0: float = 288.0,
    h0: float = 250.0,
    a_m: float = 5000.0,
    lam_m: float = 4000.0,
) -> CanonicalCase:
    """DCMIP 2-1 / THEO_cfgs_schar: Non-hydrostatic flow over a Schär mountain."""
    x = (np.arange(ni, dtype=np.float64) - 0.5 * (ni - 1)) * dx_m
    h_s = h0 * np.exp(-(x / a_m) ** 2) * (np.cos(np.pi * x / lam_m) ** 2)
    fis0 = np.broadcast_to((GRAV * h_s)[None, :], (nj, ni)).copy()

    zeta = np.linspace(ztop_m, 0.0, nk, endpoint=False)
    # Isothermal hydrostatic background
    h_scale = RGASD * t0 / GRAV
    s = -h_s / h_scale
    s2d = np.broadcast_to(s[None, :], (nj, ni)).copy()

    return CanonicalCase(
        name="dcmip_schar_mountain",
        description="Non-hydrostatic mountain waves over Schär topography",
        ni=ni,
        nj=nj,
        nk=nk,
        fields={
            "u": np.full((nk, nj, ni), u0, dtype=np.float64),
            "v": np.zeros((nk, nj, ni), dtype=np.float64),
            "w": np.zeros((nk, nj, ni), dtype=np.float64),
            "t": np.full((nk, nj, ni), t0, dtype=np.float64),
            "s": s2d,
            "fis0": fis0,
            "zeta": zeta,
        },
        area_mask=np.full((nj, ni), dx_m * dx_m, dtype=np.float64),
        metadata={"u0": u0, "t0": t0, "h0": h0, "a_m": a_m, "lam_m": lam_m},
    )


def make_dcmip_tracer_11(
    ni: int = 64,
    nj: int = 32,
    nk: int = 16,
    ztop_m: float = 12000.0,
) -> CanonicalCase:
    """DCMIP 1-1: 3D deformational tracer transport (twin slotted/smooth plumes)."""
    hm = build_horizontal_metrics(
        ni=ni, nj=nj, dx_deg=360.0 / ni, dy_deg=170.0 / nj, x0_deg=0.0, y0_deg=-85.0
    )
    z = np.linspace(ztop_m, 0.0, nk, endpoint=False)
    zz, lat, lon = np.meshgrid(z, hm.y, hm.x, indexing="ij")

    zc = 5000.0
    rt = 0.5 * EARTH_RADIUS
    zt = 1000.0

    def _plume(lon_c: float) -> np.ndarray:
        d_hor = EARTH_RADIUS * np.arccos(
            np.clip(np.cos(lat) * np.cos(lon - lon_c), -1.0, 1.0)
        )
        d = np.minimum(1.0, (d_hor / rt) ** 2 + ((zz - zc) / zt) ** 2)
        return 0.5 * (1.0 + np.cos(np.pi * d))

    q1 = _plume(5.0 * np.pi / 6.0) + _plume(7.0 * np.pi / 6.0)
    # Correlated tracer q2 = 0.9 - 0.8 * q1^2 (tests nonlinear correlation preservation)
    q2 = 0.9 - 0.8 * (q1**2)

    return CanonicalCase(
        name="dcmip_tracer_11",
        description="3D deformational flow tracer advection & nonlinear correlation test",
        ni=ni,
        nj=nj,
        nk=nk,
        fields={
            "q1": q1,
            "q2": q2,
            "q1_exact_end": q1.copy(),
            "q2_exact_end": q2.copy(),
        },
        area_mask=hm.area,
        metadata={"ztop_m": ztop_m, "period_days": 12.0},
    )
