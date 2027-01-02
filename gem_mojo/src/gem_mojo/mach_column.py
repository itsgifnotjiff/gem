"""Phase 7.2 GEM-MACH 3.2 column chemistry, 2-bin aerosol, and vertical diffusion.

Float64 NumPy operators on the column-bus layout ``(nk, ncol)`` with ``k = 0``
at the model top and ``k = nk - 1`` at the surface. The suite follows the
``mach_main.F90`` operator-splitting order used by GEM-MACH 3.2:

1. ROBICHAUD3 gas dry-deposition velocities
2. Implicit tridiagonal vertical chemical diffusion (``chm_vert_diff_s='RPNPHY'``)
3. Stiff gas-phase photochemistry (ADOM2KPP reduced core, ``nk_start..nk``)
4. CAM2BINS condensation and coagulation (``aerosize = 0.005, 1.28, 5.12 um``)

Each column is independent, so the same kernels batch directly over ``ncol``
for a later Mojo/GPU lift.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional

import numpy as np

GRAV: float = 9.80616
RGASD: float = 287.05
KARMAN: float = 0.40
PRANDTL: float = 0.74
VD_MAX: float = 0.10
ROS2_GAMMA: float = 1.0 + 1.0 / np.sqrt(2.0)

GAS_SPECIES: tuple[str, ...] = ("NO", "NO2", "O3", "SO2", "H2SO4")
AERO_SPECIES: tuple[str, ...] = ("SO4_fine", "SO4_coarse")
NITROGEN_FAMILY: tuple[str, ...] = ("NO", "NO2")
SULFUR_GAS_FAMILY: tuple[str, ...] = ("SO2", "H2SO4")
SULFATE_FAMILY: tuple[str, ...] = ("H2SO4", "SO4_fine", "SO4_coarse")
SULFUR_FAMILY: tuple[str, ...] = ("SO2", "H2SO4", "SO4_fine", "SO4_coarse")
MACH_TRACERS: tuple[str, ...] = GAS_SPECIES + AERO_SPECIES


def _ensure_column_bus():
    try:
        from gem_val.column_bus import ColumnBusState, ColumnBusTendencies
    except ImportError:
        import sys
        from pathlib import Path

        validation = str(Path(__file__).resolve().parents[3] / "validation")
        if validation not in sys.path:
            sys.path.insert(0, validation)
        from gem_val.column_bus import ColumnBusState, ColumnBusTendencies
    return ColumnBusState, ColumnBusTendencies


def _c64(arr: Any) -> np.ndarray:
    return np.ascontiguousarray(np.asarray(arr, dtype=np.float64))


def _as_ncol(arr: Any, ncol: int, name: str) -> np.ndarray:
    a = _c64(arr).reshape(-1)
    if a.size == 1:
        return np.full(ncol, float(a[0]), dtype=np.float64)
    if a.size != ncol:
        raise ValueError(f"{name} length {a.size} != ncol {ncol}")
    return a


def _as_nk_ncol(arr: Any, nk: int, ncol: int, name: str) -> np.ndarray:
    a = _c64(arr)
    if a.ndim == 0:
        return np.full((nk, ncol), float(a), dtype=np.float64)
    if a.ndim == 1:
        if a.size == nk:
            return np.repeat(a[:, None], ncol, axis=1)
        if a.size == ncol:
            return np.repeat(a[None, :], nk, axis=0)
        raise ValueError(f"{name} 1D length {a.size} matches neither nk={nk} nor ncol={ncol}")
    if a.shape != (nk, ncol):
        raise ValueError(f"{name} shape {a.shape} != ({nk}, {ncol})")
    return a


def _layer_thickness(dz: Any, nk: int, ncol: int) -> np.ndarray:
    thick = _as_nk_ncol(dz, nk, ncol, "dz")
    if np.any(thick <= 0.0):
        raise ValueError("dz must be strictly positive")
    return thick


def _interface_diffusivity(kh: Any, nk: int, ncol: int) -> np.ndarray:
    """Return interface K of shape ``(nk - 1, ncol)`` from layer or interface input."""
    a = _c64(kh)
    if nk == 1:
        return np.zeros((0, ncol), dtype=np.float64)
    if a.ndim == 0:
        return np.full((nk - 1, ncol), max(float(a), 0.0), dtype=np.float64)
    if a.ndim == 1:
        if a.size == nk:
            a = np.repeat(a[:, None], ncol, axis=1)
        elif a.size == nk - 1:
            iface = np.maximum(a, 0.0)
            return np.repeat(iface[:, None], ncol, axis=1)
        elif a.size == ncol:
            return np.full((nk - 1, ncol), 0.0, dtype=np.float64) + np.maximum(a, 0.0)
        else:
            raise ValueError(f"kh 1D length {a.size} is incompatible with nk={nk}")
    if a.shape == (nk, ncol):
        layer = np.maximum(a, 0.0)
        return 0.5 * (layer[:-1] + layer[1:])
    if a.shape == (nk - 1, ncol):
        return np.maximum(a, 0.0)
    raise ValueError(f"kh shape {a.shape} is incompatible with ({nk}, {ncol})")


def _mojo_fn(name: str) -> Any:
    try:
        from gem_mojo._mojo import get_kernels, mojo_available

        if not mojo_available():
            return None
        return getattr(get_kernels(), name, None)
    except Exception:
        return None


def _thomas_columns(
    lower: np.ndarray,
    diag: np.ndarray,
    upper: np.ndarray,
    rhs: np.ndarray,
) -> np.ndarray:
    """Batched Thomas solve for independent columns (Mojo SIMD when available).

    ``lower[0]`` and ``upper[-1]`` are unused. All arrays are ``(nk, ncol)``.
    """
    nk, ncol = rhs.shape
    fn = _mojo_fn("mach_vert_diff_tridiag")
    if fn is not None:
        out = np.empty((nk, ncol), dtype=np.float64)
        cp = np.empty((nk, ncol), dtype=np.float64)
        dp = np.empty((nk, ncol), dtype=np.float64)
        fn(out, cp, dp, _c64(lower), _c64(diag), _c64(upper), _c64(rhs), (nk, ncol))
        return out

    cp = np.empty((nk, ncol), dtype=np.float64)
    dp = np.empty((nk, ncol), dtype=np.float64)
    denom = diag[0].copy()
    denom = np.where(np.abs(denom) < 1.0e-30, 1.0e-30, denom)
    cp[0] = upper[0] / denom
    dp[0] = rhs[0] / denom
    for k in range(1, nk):
        denom = diag[k] - lower[k] * cp[k - 1]
        denom = np.where(np.abs(denom) < 1.0e-30, 1.0e-30, denom)
        cp[k] = upper[k] / denom
        dp[k] = (rhs[k] - lower[k] * dp[k - 1]) / denom
    out = np.empty((nk, ncol), dtype=np.float64)
    out[-1] = dp[-1]
    for k in range(nk - 2, -1, -1):
        out[k] = dp[k] - cp[k] * out[k + 1]
    return out


def implicit_vertical_chem_diffusion(
    c: np.ndarray,
    kh: np.ndarray,
    dz: np.ndarray,
    dt: float,
    sfc_emis_flux: Optional[np.ndarray] = None,
    drydep_vel: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Fully implicit vertical diffusion of a chemical tracer.

    Backward-Euler finite volumes on layer thickness ``dz`` produce a
    strictly diagonally dominant tridiagonal system per column. Interior
    interface fluxes cancel, so the column integral ``sum(c * dz)`` changes
    only by the surface emission and dry-deposition fluxes.

    Parameters
    ----------
    c:
        Mixing ratio or concentration, shape ``(nk, ncol)`` or ``(nk,)``.
    kh:
        Eddy diffusivity. Layer values ``(nk, ncol)`` or interface values
        ``(nk-1, ncol)``. Non-negative.
    dz:
        Layer thickness, shape ``(nk, ncol)`` or ``(nk,)``. For mass
        conservation against ``audit_column_operator``, pass ``dp / g``.
    dt:
        Timestep (s).
    sfc_emis_flux:
        Surface emission ``E`` such that ``d/dt sum(c dz) = E - v_d c_sfc``.
        Shape ``(ncol,)``. ``None`` is zero.
    drydep_vel:
        Dry-deposition velocity (same kinematic units as ``E / c``).
        Shape ``(ncol,)``. ``None`` is zero. Negative values are clipped to 0.
    """
    if dt <= 0.0:
        raise ValueError("dt must be positive")
    conc = _c64(c)
    squeeze = conc.ndim == 1
    if squeeze:
        conc = conc[:, None]
    if conc.ndim != 2:
        raise ValueError(f"c must be 1D or 2D, got shape {conc.shape}")
    nk, ncol = conc.shape
    thick = _layer_thickness(dz, nk, ncol)
    k_iface = _interface_diffusivity(kh, nk, ncol)
    conc = np.maximum(conc, 0.0)

    vd = np.zeros(ncol, dtype=np.float64) if drydep_vel is None else np.maximum(
        _as_ncol(drydep_vel, ncol, "drydep_vel"), 0.0
    )
    emis = np.zeros(ncol, dtype=np.float64) if sfc_emis_flux is None else _as_ncol(
        sfc_emis_flux, ncol, "sfc_emis_flux"
    )

    lower = np.zeros((nk, ncol), dtype=np.float64)
    diag = np.zeros((nk, ncol), dtype=np.float64)
    upper = np.zeros((nk, ncol), dtype=np.float64)
    rhs = thick * conc

    if nk == 1:
        diag[0] = thick[0] + dt * vd
        rhs[0] = thick[0] * conc[0] + dt * emis
        out = rhs / np.maximum(diag[0], 1.0e-30)
        out = np.maximum(out, 0.0)
        return out[:, 0] if squeeze else out

    dist = 0.5 * (thick[:-1] + thick[1:])
    conduct = k_iface / dist

    diag[0] = thick[0] + dt * conduct[0]
    upper[0] = -dt * conduct[0]
    rhs[0] = thick[0] * conc[0]

    if nk > 2:
        diag[1:-1] = thick[1:-1] + dt * (conduct[:-1] + conduct[1:])
        lower[1:-1] = -dt * conduct[:-1]
        upper[1:-1] = -dt * conduct[1:]
        rhs[1:-1] = thick[1:-1] * conc[1:-1]

    diag[-1] = thick[-1] + dt * conduct[-1] + dt * vd
    lower[-1] = -dt * conduct[-1]
    rhs[-1] = thick[-1] * conc[-1] + dt * emis

    out = _thomas_columns(lower, diag, upper, rhs)
    out = np.maximum(out, 0.0)
    return out[:, 0] if squeeze else out


def compute_gas_drydep_velocity(
    ustar: np.ndarray,
    t_sfc: np.ndarray,
    cos_sza: np.ndarray,
    land_frac: np.ndarray,
) -> np.ndarray:
    """Simplified ROBICHAUD3 multiple-resistance dry-deposition velocity.

    ``v_d = 1 / (R_a + R_b + R_c)`` with:
    - aerodynamic resistance from friction velocity (Robichaud / Wesely),
    - ROBICHAUD3 quasi-laminar resistance ``R_b = 2 (Sc/Pr)^{2/3} / (k u_*)``,
    - canopy/surface resistance that rises at night, over water, and below freezing.

    The returned velocity is strictly non-negative and capped at 0.1 m/s,
    matching the ROBICHAUD3 solver bound.
    """
    us = np.maximum(_c64(ustar), 0.001)
    tsurf = _c64(t_sfc)
    mu = np.clip(_c64(cos_sza), -1.0, 1.0)
    land = np.clip(_c64(land_frac), 0.0, 1.0)
    us, tsurf, mu, land = np.broadcast_arrays(us, tsurf, mu, land)
    us = np.ascontiguousarray(us, dtype=np.float64)
    tsurf = np.ascontiguousarray(tsurf, dtype=np.float64)
    mu = np.ascontiguousarray(mu, dtype=np.float64)
    land = np.ascontiguousarray(land, dtype=np.float64)

    # Neutral log-law aerodynamic resistance for a 10 m reference and z0 ~ 0.1 m.
    ra = np.log(10.0 / 0.1) / (KARMAN * us)
    ra = np.minimum(ra, 9999.0)

    # ROBICHAUD3 molecular factor for a representative oxidized gas (M ~ 48).
    mol_wt = 48.0
    dh2o = (0.66344 + 0.11921 * np.log(mol_wt)) ** 4
    schmidt = 0.624 * dh2o
    mol_diff_coef = 2.0 * np.exp((2.0 / 3.0) * np.log(schmidt / PRANDTL))
    rb = np.minimum(mol_diff_coef / (KARMAN * us), 9999.0)

    daylight = np.clip(mu, 0.0, 1.0)
    t_c = tsurf - 273.15
    freeze = np.where(t_c < 0.0, 1.0 + 0.04 * np.minimum(-t_c, 40.0), 1.0)
    rc_land = (180.0 + 720.0 * (1.0 - daylight)) * freeze
    rc_water = 1800.0 + 400.0 * (1.0 - daylight)
    rc = land * rc_land + (1.0 - land) * rc_water
    rc = np.clip(rc, 1.0, 1.0e6)

    vd = 1.0 / (ra + rb + rc)
    vd = np.clip(vd, 0.0, VD_MAX)
    return np.ascontiguousarray(vd, dtype=np.float64)


def _air_number_density_cm3(pressure: np.ndarray, temperature: np.ndarray) -> np.ndarray:
    n_m3 = pressure / (1.380649e-23 * np.maximum(temperature, 150.0))
    return n_m3 * 1.0e-6


def _photochem_rates(
    temperature: np.ndarray,
    pressure: np.ndarray,
    cos_sza: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    temp = np.maximum(_c64(temperature), 150.0)
    pres = np.maximum(_c64(pressure), 1.0)
    mu = np.clip(_c64(cos_sza), -1.0, 1.0)
    temp, pres, mu = np.broadcast_arrays(temp, pres, mu)
    j_no2 = 8.0e-3 * np.clip(mu, 0.0, 1.0)
    k_cm3 = 3.0e-12 * np.exp(-1500.0 / temp)
    k_no_o3 = k_cm3 * _air_number_density_cm3(pres, temp)
    day = np.clip(mu, 0.0, 1.0)
    k_so2 = 2.0e-6 + 1.8e-5 * day
    k_so2 = k_so2 * np.exp(-200.0 * (1.0 / temp - 1.0 / 288.0))
    return (
        np.ascontiguousarray(j_no2, dtype=np.float64),
        np.ascontiguousarray(k_no_o3, dtype=np.float64),
        np.ascontiguousarray(k_so2, dtype=np.float64),
    )


def _chem_rhs(
    y: np.ndarray,
    j_no2: np.ndarray,
    k_no_o3: np.ndarray,
    k_so2: np.ndarray,
) -> np.ndarray:
    no = y[..., 0]
    no2 = y[..., 1]
    o3 = y[..., 2]
    so2 = y[..., 3]
    prod = k_no_o3 * no * o3
    phot = j_no2 * no2
    ox = k_so2 * so2
    rhs = np.empty_like(y)
    rhs[..., 0] = phot - prod
    rhs[..., 1] = -phot + prod
    rhs[..., 2] = phot - prod
    rhs[..., 3] = -ox
    rhs[..., 4] = ox
    return rhs


def _chem_jacobian(
    y: np.ndarray,
    j_no2: np.ndarray,
    k_no_o3: np.ndarray,
    k_so2: np.ndarray,
) -> np.ndarray:
    no = y[..., 0]
    o3 = y[..., 2]
    jac = np.zeros(y.shape[:-1] + (5, 5), dtype=np.float64)
    jac[..., 0, 0] = -k_no_o3 * o3
    jac[..., 0, 1] = j_no2
    jac[..., 0, 2] = -k_no_o3 * no
    jac[..., 1, 0] = k_no_o3 * o3
    jac[..., 1, 1] = -j_no2
    jac[..., 1, 2] = k_no_o3 * no
    jac[..., 2, 0] = -k_no_o3 * o3
    jac[..., 2, 1] = j_no2
    jac[..., 2, 2] = -k_no_o3 * no
    jac[..., 3, 3] = -k_so2
    jac[..., 4, 3] = k_so2
    return jac


def _project_nonnegative_families(y: np.ndarray) -> np.ndarray:
    """Restore non-negativity while keeping NO+NO2 and SO2+H2SO4 exact."""
    out = np.array(y, dtype=np.float64, copy=True)
    n_tot = out[..., 0] + out[..., 1]
    n_tot = np.maximum(n_tot, 0.0)
    no = out[..., 0]
    no2 = out[..., 1]
    neg_no = no < 0.0
    neg_no2 = no2 < 0.0
    no = np.where(neg_no, 0.0, no)
    no2 = np.where(neg_no, n_tot, no2)
    no2 = np.where(neg_no2, 0.0, no2)
    no = np.where(neg_no2, n_tot, no)
    both = (out[..., 0] < 0.0) & (out[..., 1] < 0.0)
    no = np.where(both, 0.0, no)
    no2 = np.where(both, n_tot, no2)
    out[..., 0] = no
    out[..., 1] = no2
    out[..., 2] = np.maximum(out[..., 2], 0.0)

    s_tot = np.maximum(out[..., 3] + out[..., 4], 0.0)
    so2 = out[..., 3]
    h2so4 = out[..., 4]
    neg_so2 = so2 < 0.0
    neg_h = h2so4 < 0.0
    so2 = np.where(neg_so2, 0.0, so2)
    h2so4 = np.where(neg_so2, s_tot, h2so4)
    h2so4 = np.where(neg_h, 0.0, h2so4)
    so2 = np.where(neg_h, s_tot, so2)
    both_s = (out[..., 3] < 0.0) & (out[..., 4] < 0.0)
    so2 = np.where(both_s, 0.0, so2)
    h2so4 = np.where(both_s, s_tot, h2so4)
    out[..., 3] = so2
    out[..., 4] = h2so4
    return out


def gas_phase_rosenbrock_step(
    tracers: dict[str, np.ndarray],
    t: np.ndarray,
    p: np.ndarray,
    cos_sza: np.ndarray,
    dt: float,
) -> dict[str, np.ndarray]:
    """One 2-stage L-stable Rosenbrock step for the NO–NO2–O3–SO2–H2SO4 core.

    The reduced photochemical mechanism is
    ``NO2 + hv -> NO + O3``, ``NO + O3 -> NO2``, and ``SO2 -> H2SO4``.
    ROS2 uses ``gamma = 1 + 1/sqrt(2)``. Total nitrogen (NO+NO2) and total
    sulfur (SO2+H2SO4) are conserved, and a family-preserving projection
    enforces non-negativity.
    """
    if dt <= 0.0:
        raise ValueError("dt must be positive")
    missing = [name for name in GAS_SPECIES if name not in tracers]
    if missing:
        raise KeyError(f"gas_phase_rosenbrock_step missing tracers: {missing}")

    y0 = np.stack([np.maximum(_c64(tracers[name]), 0.0) for name in GAS_SPECIES], axis=-1)
    temp = _c64(t)
    pres = _c64(p)
    if temp.shape != y0.shape[:-1] or pres.shape != y0.shape[:-1]:
        raise ValueError("t and p must match tracer spatial shape")
    mu = _c64(cos_sza)
    if mu.shape != temp.shape:
        mu = np.broadcast_to(mu, temp.shape).copy()

    j_no2, k_no_o3, k_so2 = _photochem_rates(temp, pres, mu)

    fn = _mojo_fn("mach_adom2kpp_ros2")
    if fn is not None:
        shape = temp.shape
        n_pts = int(temp.size)
        no_out = np.empty(shape, dtype=np.float64)
        no2_out = np.empty(shape, dtype=np.float64)
        o3_out = np.empty(shape, dtype=np.float64)
        so2_out = np.empty(shape, dtype=np.float64)
        h2s_out = np.empty(shape, dtype=np.float64)
        fn(
            no_out, no2_out, o3_out, so2_out, h2s_out,
            _c64(y0[..., 0]), _c64(y0[..., 1]), _c64(y0[..., 2]),
            _c64(y0[..., 3]), _c64(y0[..., 4]),
            j_no2, k_no_o3, k_so2,
            (n_pts, float(dt)),
        )
        out = {name: np.array(arr, dtype=np.float64, copy=True) for name, arr in tracers.items()}
        out["NO"] = no_out
        out["NO2"] = no2_out
        out["O3"] = o3_out
        out["SO2"] = so2_out
        out["H2SO4"] = h2s_out
        return out

    f0 = _chem_rhs(y0, j_no2, k_no_o3, k_so2)
    jac = _chem_jacobian(y0, j_no2, k_no_o3, k_so2)
    eye = np.eye(5, dtype=np.float64)
    amat = eye - (ROS2_GAMMA * dt) * jac
    k1 = np.linalg.solve(amat, f0[..., None])[..., 0]
    y_mid = y0 + dt * k1
    f_mid = _chem_rhs(y_mid, j_no2, k_no_o3, k_so2)
    k2 = np.linalg.solve(amat, (f_mid - 2.0 * k1)[..., None])[..., 0]
    y1 = y0 + dt * (1.5 * k1 + 0.5 * k2)
    y1 = _project_nonnegative_families(y1)

    # Re-impose family totals from the non-negative initial state so ROS2
    # roundoff cannot leak nitrogen or sulfur.
    n0 = y0[..., 0] + y0[..., 1]
    n1 = y1[..., 0] + y1[..., 1]
    scale_n = np.ones_like(n1)
    mask_n = n1 > 0.0
    scale_n[mask_n] = n0[mask_n] / n1[mask_n]
    y1[..., 0] *= scale_n
    y1[..., 1] *= scale_n
    y1[..., 0] = np.where(n1 > 0.0, y1[..., 0], 0.0)
    y1[..., 1] = np.where(n1 > 0.0, y1[..., 1], n0)

    s0 = y0[..., 3] + y0[..., 4]
    s1 = y1[..., 3] + y1[..., 4]
    scale_s = np.ones_like(s1)
    mask_s = s1 > 0.0
    scale_s[mask_s] = s0[mask_s] / s1[mask_s]
    y1[..., 3] *= scale_s
    y1[..., 4] *= scale_s
    y1[..., 3] = np.where(s1 > 0.0, y1[..., 3], 0.0)
    y1[..., 4] = np.where(s1 > 0.0, y1[..., 4], s0)

    out = {name: np.array(arr, dtype=np.float64, copy=True) for name, arr in tracers.items()}
    for i, name in enumerate(GAS_SPECIES):
        out[name] = np.ascontiguousarray(y1[..., i], dtype=np.float64)
    return out


def _relative_humidity(temperature: np.ndarray, pressure: np.ndarray, hu: np.ndarray) -> np.ndarray:
    temp = np.maximum(_c64(temperature), 150.0)
    pres = np.maximum(_c64(pressure), 1.0)
    qv = np.maximum(_c64(hu), 0.0)
    es = 611.2 * np.exp(17.67 * (temp - 273.15) / np.maximum(temp - 29.65, 1.0))
    es = np.minimum(es, 0.5 * pres)
    e = qv * pres / np.maximum(0.622 + 0.378 * qv, 1.0e-12)
    return np.clip(e / np.maximum(es, 1.0e-6), 0.01, 1.0)


def cam2bins_aerosol_step(
    tracers: dict[str, np.ndarray],
    t: np.ndarray,
    rh: np.ndarray,
    dt: float,
    bin_edges_um: tuple[float, float, float] = (0.005, 1.28, 5.12),
) -> dict[str, np.ndarray]:
    """CAM2BINS H2SO4 condensation onto fine/coarse sulfate and coagulation.

    Bin edges follow the operational GEM-MACH 3.2 ``aerosize`` triplet.
    Condensation uses a Fuchs-Sutugin-style first-order sink of gas-phase
    H2SO4 partitioned by inverse bin radius. Brownian coagulation transfers
    fine-mode sulfate mass into the coarse bin. Total sulfate
    ``H2SO4 + SO4_fine + SO4_coarse`` is conserved and all three fields
    remain non-negative.
    """
    if dt <= 0.0:
        raise ValueError("dt must be positive")
    needed = ("H2SO4", "SO4_fine", "SO4_coarse")
    missing = [name for name in needed if name not in tracers]
    if missing:
        raise KeyError(f"cam2bins_aerosol_step missing tracers: {missing}")
    if len(bin_edges_um) != 3 or not (bin_edges_um[0] < bin_edges_um[1] < bin_edges_um[2]):
        raise ValueError("bin_edges_um must be a strictly increasing triplet")

    h0 = np.maximum(_c64(tracers["H2SO4"]), 0.0)
    f0 = np.maximum(_c64(tracers["SO4_fine"]), 0.0)
    c0 = np.maximum(_c64(tracers["SO4_coarse"]), 0.0)
    temp = np.maximum(_c64(t), 150.0)
    relh = np.clip(_c64(rh), 0.01, 1.0)
    if temp.shape != h0.shape or relh.shape != h0.shape:
        raise ValueError("t and rh must match tracer shape")

    fn = _mojo_fn("mach_cam2bins_step")
    if fn is not None:
        h_out = np.empty_like(h0)
        f_out = np.empty_like(f0)
        c_out = np.empty_like(c0)
        fn(
            h_out, f_out, c_out, h0, f0, c0, temp, relh,
            (int(h0.size), float(dt), float(bin_edges_um[0]), float(bin_edges_um[1]), float(bin_edges_um[2])),
        )
        out = {name: np.array(arr, dtype=np.float64, copy=True) for name, arr in tracers.items()}
        out["H2SO4"] = h_out
        out["SO4_fine"] = f_out
        out["SO4_coarse"] = c_out
        return out

    r_fine = 0.5 * np.sqrt(bin_edges_um[0] * bin_edges_um[1])
    r_coarse = 0.5 * np.sqrt(bin_edges_um[1] * bin_edges_um[2])
    w_fine = 1.0 / r_fine
    w_coarse = 1.0 / r_coarse
    w_sum = w_fine + w_coarse

    # Diffusivity of H2SO4 vapour scales as T^1.75 (CAM sulfate kernel).
    k_cond = 4.0e-4 * (temp / 273.15) ** 1.75 * (0.35 + 0.65 * relh)
    decay = np.exp(-k_cond * dt)
    h1 = h0 * decay
    condensed = h0 - h1
    f1 = f0 + condensed * (w_fine / w_sum)
    c1 = c0 + condensed * (w_coarse / w_sum)

    k_coag = 2.5e-5 * (temp / 273.15) * (0.5 + 0.5 * relh)
    remain = np.exp(-k_coag * dt)
    transfer = f1 * (1.0 - remain)
    f2 = f1 - transfer
    c2 = c1 + transfer

    # Exact sulfate closure against the initial family total.
    s0 = h0 + f0 + c0
    s2 = h1 + f2 + c2
    scale = np.ones_like(s2)
    mask = s2 > 0.0
    scale[mask] = s0[mask] / s2[mask]
    h1 = h1 * scale
    f2 = f2 * scale
    c2 = c2 * scale
    empty = s2 <= 0.0
    h1 = np.where(empty, 0.0, h1)
    f2 = np.where(empty, 0.0, f2)
    c2 = np.where(empty, s0, c2)

    out = {name: np.array(arr, dtype=np.float64, copy=True) for name, arr in tracers.items()}
    out["H2SO4"] = np.ascontiguousarray(np.maximum(h1, 0.0), dtype=np.float64)
    out["SO4_fine"] = np.ascontiguousarray(np.maximum(f2, 0.0), dtype=np.float64)
    out["SO4_coarse"] = np.ascontiguousarray(np.maximum(c2, 0.0), dtype=np.float64)
    return out


def _surface_or_default(
    state: Any,
    config_value: Optional[np.ndarray],
    tracer_name: str,
    default: float,
) -> np.ndarray:
    ncol = int(state.u.shape[1])
    if config_value is not None:
        return _as_ncol(config_value, ncol, tracer_name)
    if tracer_name in state.tracers:
        field = _c64(state.tracers[tracer_name])
        if field.ndim == 2:
            return field[-1].copy()
        return _as_ncol(field, ncol, tracer_name)
    return np.full(ncol, default, dtype=np.float64)


def _column_ustar(state: Any, config: "MachColumnConfig") -> np.ndarray:
    if config.ustar is not None:
        return np.maximum(_as_ncol(config.ustar, state.ncol, "ustar"), 0.001)
    if "USTAR" in state.tracers:
        return np.maximum(_surface_or_default(state, None, "USTAR", 0.3), 0.001)
    wind = np.hypot(_c64(state.u)[-1], _c64(state.v)[-1])
    return np.maximum(0.08 * wind, 0.05)


def _column_cos_sza(state: Any, config: "MachColumnConfig") -> np.ndarray:
    nk, ncol = state.nk, state.ncol
    if config.cos_sza is not None:
        mu = _c64(config.cos_sza)
        if mu.ndim == 0:
            return np.full((nk, ncol), float(mu), dtype=np.float64)
        if mu.ndim == 1:
            return np.repeat(_as_ncol(mu, ncol, "cos_sza")[None, :], nk, axis=0)
        return _as_nk_ncol(mu, nk, ncol, "cos_sza")
    if "COS_SZA" in state.tracers:
        return _as_nk_ncol(state.tracers["COS_SZA"], nk, ncol, "COS_SZA")
    return np.full((nk, ncol), 0.55, dtype=np.float64)


def _column_kh(state: Any, config: "MachColumnConfig") -> np.ndarray:
    nk, ncol = state.nk, state.ncol
    if config.kh is not None:
        return np.maximum(_as_nk_ncol(config.kh, nk, ncol, "kh"), 0.0)
    if "KH" in state.tracers:
        return np.maximum(_as_nk_ncol(state.tracers["KH"], nk, ncol, "KH"), 0.0)
    p = np.maximum(_c64(state.p_m), 1.0)
    p_sfc = np.maximum(p[-1], 1.0)
    sigma = np.clip(p / p_sfc, 0.0, 1.0)
    return 0.5 + 12.0 * sigma**1.5


def _mass_thickness(state: Any) -> np.ndarray:
    return np.maximum(_c64(state.dp), 1.0) / GRAV


def _column_mass(q: np.ndarray, mass_thick: np.ndarray) -> np.ndarray:
    return np.sum(mass_thick * q, axis=0)


@dataclass
class MachColumnConfig:
    """GEM-MACH 3.2 column-operator switches and optional meteorology."""

    nk_start: int = 1
    bin_edges_um: tuple[float, float, float] = (0.005, 1.28, 5.12)
    enable_drydep: bool = True
    enable_vdiff: bool = True
    enable_gas_chem: bool = True
    enable_aerosol: bool = True
    kh: Optional[np.ndarray] = None
    ustar: Optional[np.ndarray] = None
    land_frac: Optional[np.ndarray] = None
    cos_sza: Optional[np.ndarray] = None
    sfc_emis_flux: dict[str, np.ndarray] = field(default_factory=dict)


def mach_column_operator(
    state: Any,
    dt: float,
    config: Optional[MachColumnConfig] = None,
) -> Any:
    """GEM-MACH 3.2 column operator in ``mach_main.F90`` splitting order.

    Sequence: ROBICHAUD3 dry-dep velocities, implicit vertical diffusion with
    emission/dry-dep surface fluxes, 2-stage Rosenbrock gas chemistry on
    levels ``nk_start..nk``, then CAM2BINS condensation and coagulation.
    Tendencies recover the post-operator state under the column-bus Euler
    update. Surface deposition fluxes are diagnosed from column-mass loss so
    nitrogen and sulfur families close under ``audit_column_operator``.
    """
    _, ColumnBusTendencies = _ensure_column_bus()
    if dt <= 0.0:
        raise ValueError("dt must be positive")
    cfg = MachColumnConfig() if config is None else config
    nk, ncol = int(state.nk), int(state.ncol)
    tracers0 = {name: _c64(arr) for name, arr in state.tracers.items()}
    tracers = {name: np.maximum(arr, 0.0) for name, arr in tracers0.items()}

    t = _c64(state.t)
    p = _c64(state.p_m)
    hu = _c64(state.hu)
    mass_thick = _mass_thickness(state)
    mu = _column_cos_sza(state, cfg)
    land = _surface_or_default(state, cfg.land_frac, "LAND", 1.0)
    t_sfc = t[-1]
    ustar = _column_ustar(state, cfg)

    vd = np.zeros(ncol, dtype=np.float64)
    if cfg.enable_drydep:
        vd = compute_gas_drydep_velocity(ustar, t_sfc, mu[-1], land)

    rho_sfc = np.maximum(p[-1], 1.0) / (RGASD * np.maximum(t_sfc, 150.0))
    # Mass-thickness coordinate: surface sink coefficient is rho * v_d.
    vd_mass = rho_sfc * vd

    gas_drydep_names = tuple(name for name in GAS_SPECIES if name in tracers)
    if cfg.enable_vdiff:
        kh = _column_kh(state, cfg)
        for name in list(tracers):
            if name in {"USTAR", "LAND", "COS_SZA", "KH"}:
                continue
            emis = None
            if name in cfg.sfc_emis_flux:
                # Convert kg m-2 s-1 emissions into the kinematic flux used
                # with mass thickness: E_kin = emission.
                emis = _as_ncol(cfg.sfc_emis_flux[name], ncol, f"emis[{name}]")
            vd_sp = vd_mass if (cfg.enable_drydep and name in gas_drydep_names) else None
            tracers[name] = implicit_vertical_chem_diffusion(
                tracers[name],
                kh,
                mass_thick,
                dt,
                sfc_emis_flux=emis,
                drydep_vel=vd_sp,
            )
    elif cfg.enable_drydep:
        m_sfc = mass_thick[-1]
        for name in gas_drydep_names:
            q = tracers[name][-1]
            tracers[name] = tracers[name].copy()
            tracers[name][-1] = q / (1.0 + dt * vd_mass / np.maximum(m_sfc, 1.0e-30))

    dep_flux: dict[str, np.ndarray] = {}
    for name in gas_drydep_names:
        mass0 = _column_mass(np.maximum(tracers0[name], 0.0), mass_thick)
        mass_diff = _column_mass(tracers[name], mass_thick)
        emis = np.zeros(ncol, dtype=np.float64)
        if name in cfg.sfc_emis_flux:
            emis = _as_ncol(cfg.sfc_emis_flux[name], ncol, f"emis[{name}]")
        dep_flux[name] = (mass0 - mass_diff) / dt + emis

    k0 = max(int(cfg.nk_start) - 1, 0)
    if cfg.enable_gas_chem and all(name in tracers for name in GAS_SPECIES) and k0 < nk:
        slab = {name: tracers[name][k0:].copy() for name in GAS_SPECIES}
        updated = gas_phase_rosenbrock_step(slab, t[k0:], p[k0:], mu[k0:], dt)
        for name in GAS_SPECIES:
            tracers[name] = tracers[name].copy()
            tracers[name][k0:] = updated[name]

    if cfg.enable_aerosol and all(name in tracers for name in ("H2SO4", "SO4_fine", "SO4_coarse")):
        rh = _relative_humidity(t, p, hu)
        aero_in = {
            "H2SO4": tracers["H2SO4"],
            "SO4_fine": tracers["SO4_fine"],
            "SO4_coarse": tracers["SO4_coarse"],
        }
        aero_out = cam2bins_aerosol_step(aero_in, t, rh, dt, bin_edges_um=cfg.bin_edges_um)
        tracers["H2SO4"] = aero_out["H2SO4"]
        tracers["SO4_fine"] = aero_out["SO4_fine"]
        tracers["SO4_coarse"] = aero_out["SO4_coarse"]

    inv_dt = 1.0 / dt
    dtracers: dict[str, np.ndarray] = {}
    for name, q0 in tracers0.items():
        q1 = tracers.get(name, q0)
        dtracers[name] = (q1 - q0) * inv_dt

    zeros = np.zeros_like(state.u, dtype=np.float64)
    return ColumnBusTendencies(
        du_dt=zeros.copy(),
        dv_dt=np.zeros_like(state.v, dtype=np.float64),
        dt_dt=np.zeros_like(state.t, dtype=np.float64),
        dhu_dt=np.zeros_like(state.hu, dtype=np.float64),
        dtracers_dt=dtracers,
        surface_dep_flux=dep_flux,
    )
