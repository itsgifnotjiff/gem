"""Phase 2 Python API for Dynamic 3D Semi-Lagrangian Advection (ADZ) & Bermejo-Conde.

Wraps the Mojo 1.2 kernels in `gem_mojo_kernels.advection`:
  - build_vsearch_table (O(1) adz_search_m vertical lookup)
  - pad_periodic_halo
  - compute_trajectories (adz_traject + staggered U/V adz_interp_traj)
  - advect_fields_tricubic (batched M-field non-uniform 3D tricubic)
  - advect_tracers_conservative (quasi-monotone clipping + Bermejo-Conde mass fixer)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

from ._mojo import get_kernels


@dataclass(frozen=True)
class VSearchTable:
    """O(1) uniform lookup table for non-uniform vertical levels (adz_search_m)."""

    z_levels: np.ndarray  # (nk,) float64
    table: np.ndarray     # (n_bins,) int32
    z_min: float
    z_max: float
    sig: float            # +1.0 if increasing (FISL-P zeta), -1.0 if decreasing (FISL-H z)
    ovdz_bin: float
    n_bins: int


@dataclass(frozen=True)
class DepartureCoords:
    """Mass-grid and staggered U/V departure coordinates in extended-array index space."""

    px_m: np.ndarray  # (nk, nj, ni) float64
    py_m: np.ndarray
    pz_m: np.ndarray
    px_u: Optional[np.ndarray] = None
    py_u: Optional[np.ndarray] = None
    pz_u: Optional[np.ndarray] = None
    px_v: Optional[np.ndarray] = None
    py_v: Optional[np.ndarray] = None
    pz_v: Optional[np.ndarray] = None


def build_vsearch_table(z_levels: np.ndarray, n_bins: int = 2048) -> VSearchTable:
    """Build GEM's O(1) vertical cell lookup table for arbitrary stretched levels."""
    z = np.ascontiguousarray(z_levels, dtype=np.float64)
    if z.ndim != 1 or z.size < 2:
        raise ValueError("z_levels must be 1D with at least 2 levels.")
    dz0 = float(z[1] - z[0])
    sig = 1.0 if dz0 > 0.0 else -1.0
    if not np.all(sig * np.diff(z) > 0.0):
        raise ValueError("z_levels must be strictly monotonic.")

    z0 = float(z[0])
    z_end = float(z[-1])
    z_min = float(min(z0, z_end))
    z_max = float(max(z0, z_end))
    ovdz_bin = float(n_bins - 1) / (z_end - z0)

    # Map each uniform bin center to its bracketing lower index kk in [0, nk - 2]
    z_bins = z0 + np.arange(n_bins, dtype=np.float64) / ovdz_bin
    if sig > 0.0:
        idx = np.searchsorted(z, z_bins, side="right") - 1
    else:
        idx = (z.size - 1) - (np.searchsorted(z[::-1], z_bins, side="left"))
        idx = np.where(z_bins <= z_end, z.size - 2, idx)
    table = np.clip(idx, 0, z.size - 2).astype(np.int32, copy=False)

    return VSearchTable(
        z_levels=z,
        table=np.ascontiguousarray(table),
        z_min=z_min,
        z_max=z_max,
        sig=sig,
        ovdz_bin=ovdz_bin,
        n_bins=n_bins,
    )


def pad_periodic_halo(arr: np.ndarray, hx: int, hy: int) -> np.ndarray:
    """Wrap periodic halos along the last two axes (j, i) for 3D or 4D arrays."""
    if arr.ndim == 3:
        return np.ascontiguousarray(np.pad(arr, ((0, 0), (hy, hy), (hx, hx)), mode="wrap"))
    if arr.ndim == 4:
        return np.ascontiguousarray(np.pad(arr, ((0, 0), (0, 0), (hy, hy), (hx, hx)), mode="wrap"))
    raise ValueError(f"Expected 3D or 4D array, got shape {arr.shape}")


def compute_trajectories(
    u_arr: np.ndarray,
    v_arr: np.ndarray,
    w_arr: np.ndarray,
    u_dep_ext: np.ndarray,
    v_dep_ext: np.ndarray,
    w_dep_ext: np.ndarray,
    vsearch: VSearchTable,
    hx: int,
    hy: int,
    dt: float,
    inv_dx: float,
    inv_dy: float,
    b_a: float = 0.5,
    n_iter: int = 2,
    compute_staggered_uv: bool = True,
) -> DepartureCoords:
    """Solve mass-grid departure points and optional staggered U/V departure points."""
    u_a = np.ascontiguousarray(u_arr, dtype=np.float64)
    v_a = np.ascontiguousarray(v_arr, dtype=np.float64)
    w_a = np.ascontiguousarray(w_arr, dtype=np.float64)
    u_d = np.ascontiguousarray(u_dep_ext, dtype=np.float64)
    v_d = np.ascontiguousarray(v_dep_ext, dtype=np.float64)
    w_d = np.ascontiguousarray(w_dep_ext, dtype=np.float64)

    nk, nj, ni = u_a.shape
    _, nj_ext, ni_ext = u_d.shape

    # Initialize departure guess at arrival indices
    kk, jj, ii = np.meshgrid(
        np.arange(nk, dtype=np.float64),
        np.arange(nj, dtype=np.float64) + hy,
        np.arange(ni, dtype=np.float64) + hx,
        indexing="ij",
    )
    px_m = np.ascontiguousarray(ii)
    py_m = np.ascontiguousarray(jj)
    pz_m = np.ascontiguousarray(kk)

    dt_a = dt * b_a
    dt_d = dt - dt_a

    k = get_kernels()
    k.adz_traject(
        px_m, py_m, pz_m,
        u_a, v_a, w_a,
        u_d, v_d, w_d,
        vsearch.z_levels, vsearch.table,
        (
            nk, nj, ni, nj_ext, ni_ext, hx, hy, int(n_iter),
            float(dt_a), float(dt_d), float(dt_a), float(dt_d),
            float(inv_dx), float(inv_dy),
            float(vsearch.z_min), float(vsearch.z_max),
            float(vsearch.sig), float(vsearch.ovdz_bin), int(vsearch.n_bins),
        ),
    )

    if not compute_staggered_uv:
        return DepartureCoords(px_m=px_m, py_m=py_m, pz_m=pz_m)

    # Pad departure coordinates with 2-cell halo (adjusting periodic index wrap shift)
    px_e = pad_periodic_halo(px_m, 2, 2)
    px_e[:, :, :2] -= ni
    px_e[:, :, -2:] += ni
    py_e = pad_periodic_halo(py_m, 2, 2)
    py_e[:, :2, :] -= nj
    py_e[:, -2:, :] += nj
    pz_e = pad_periodic_halo(pz_m, 2, 2)

    px_u = np.empty_like(px_m)
    py_u = np.empty_like(py_m)
    pz_u = np.empty_like(pz_m)
    px_v = np.empty_like(px_m)
    py_v = np.empty_like(py_m)
    pz_v = np.empty_like(pz_m)

    k.adz_interp_traj_uv(
        px_u, py_u, pz_u, px_v, py_v, pz_v,
        px_e, py_e, pz_e,
        (nk, nj, ni, 1.0, float(ni_ext - 3), 1.0, float(nj_ext - 3)),
    )
    return DepartureCoords(
        px_m=px_m, py_m=py_m, pz_m=pz_m,
        px_u=px_u, py_u=py_u, pz_u=pz_u,
        px_v=px_v, py_v=py_v, pz_v=pz_v,
    )


def advect_fields_tricubic(
    fields_ext: np.ndarray,
    px: np.ndarray,
    py: np.ndarray,
    pz: np.ndarray,
    z_levels: np.ndarray,
) -> np.ndarray:
    """Batched 3D non-uniform tricubic Lagrange advection via Mojo kernel.

    Accepts either a single 3D array (nk, nj_ext, ni_ext) or a 4D batch
    (n_fields, nk, nj_ext, ni_ext) and returns matching (nk, nj, ni) or
    (n_fields, nk, nj, ni) in float64.
    """
    squeeze = fields_ext.ndim == 3
    src = fields_ext[None, ...] if squeeze else fields_ext
    src64 = np.ascontiguousarray(src, dtype=np.float64)
    px64 = np.ascontiguousarray(px, dtype=np.float64)
    py64 = np.ascontiguousarray(py, dtype=np.float64)
    pz64 = np.ascontiguousarray(pz, dtype=np.float64)
    zl64 = np.ascontiguousarray(z_levels, dtype=np.float64)

    n_fields, nk, nj_ext, ni_ext = src64.shape
    _, nj, ni = px64.shape
    out = np.empty((n_fields, nk, nj, ni), dtype=np.float64)

    k = get_kernels()
    k.tricubic_batched_3d(
        out, src64, px64, py64, pz64, zl64,
        (n_fields, nk, nj, ni, nj_ext, ni_ext),
    )
    return out[0] if squeeze else out


def advect_tracers_conservative(
    tracer_ext: np.ndarray,
    tracer_prev_interior: np.ndarray,
    air_mass_prev: np.ndarray,
    air_mass_curr: np.ndarray,
    area_mask: np.ndarray,
    px: np.ndarray,
    py: np.ndarray,
    pz: np.ndarray,
    z_levels: np.ndarray,
    mono: bool = True,
    conserve: str = "BC",
    p_exp: float = 1.0,
    min_val: float = 0.0,
) -> np.ndarray:
    """Quasi-monotone + Bermejo-Conde (2002) mass-conserving 3D SL tracer advection.

    Mirrors `tricublin_mono_zyx_n` + `Bermejo_Conde.F90` in float64:
      1. Single-pass Mojo `tricubic_mono_3d` -> (H_cub, L_lin, q_min, q_max).
      2. Quasi-monotone clipping: H_mono = clip(H_cub, q_min, q_max) (if mono=True).
      3. Bermejo-Conde additive correction weighted by |H_mono - L_lin|^p_exp
         respecting mass-deficit sign, conserving global tracer mass to < 1e-14.
    """
    src64 = np.ascontiguousarray(tracer_ext, dtype=np.float64)
    px64 = np.ascontiguousarray(px, dtype=np.float64)
    py64 = np.ascontiguousarray(py, dtype=np.float64)
    pz64 = np.ascontiguousarray(pz, dtype=np.float64)
    zl64 = np.ascontiguousarray(z_levels, dtype=np.float64)

    nk, nj_ext, ni_ext = src64.shape
    _, nj, ni = px64.shape

    q_cub = np.empty((nk, nj, ni), dtype=np.float64)
    q_lin = np.empty((nk, nj, ni), dtype=np.float64)
    q_min = np.empty((nk, nj, ni), dtype=np.float64)
    q_max = np.empty((nk, nj, ni), dtype=np.float64)

    k = get_kernels()
    k.tricubic_mono_3d(
        q_cub, q_lin, q_min, q_max, src64, px64, py64, pz64, zl64,
        (nk, nj, ni, nj_ext, ni_ext),
    )

    q_out = np.clip(q_cub, q_min, q_max) if mono else q_cub
    q_out = np.maximum(q_out, min_val)

    if conserve.upper() != "BC":
        return q_out

    # Deterministic float64 global mass deficit (Bermejo_Conde.F90)
    w_area = np.asarray(area_mask, dtype=np.float64)[None, :, :]
    m_prev_w = w_area * np.asarray(air_mass_prev, dtype=np.float64)
    m_curr_w = w_area * np.asarray(air_mass_curr, dtype=np.float64)

    mass_prev = float(np.sum(m_prev_w * np.asarray(tracer_prev_interior, dtype=np.float64)))
    mass_curr = float(np.sum(m_curr_w * q_out))
    deficit = mass_prev - mass_curr

    if abs(deficit) <= 1e-30 * max(abs(mass_prev), 1.0):
        return q_out

    # Bermejo-Conde additive weights w = |H - L|^p (respecting sign / positivity)
    hl = q_out - q_lin
    if deficit > 0.0:
        w_bc = np.where(hl > 0.0, np.abs(hl) ** p_exp, 0.0)
    else:
        w_bc = np.where((hl < 0.0) & (q_out > min_val), np.abs(hl) ** p_exp, 0.0)

    denom = float(np.sum(m_curr_w * w_bc))
    if denom <= 1e-30:
        # Fallback to uniform positive-cell weighting if |H - L| == 0 everywhere
        w_bc = np.where(q_out > min_val, 1.0, 0.0) if deficit < 0.0 else np.ones_like(q_out)
        denom = float(np.sum(m_curr_w * w_bc))

    if denom > 1e-30:
        lam = deficit / denom
        q_corr = q_out + lam * w_bc
        if deficit < 0.0:
            # Guard against pushing any cell below min_val; redistribute any remainder
            below = q_corr < min_val
            if np.any(below):
                q_corr = np.maximum(q_corr, min_val)
                rem = mass_prev - float(np.sum(m_curr_w * q_corr))
                pos_mask = q_corr > min_val
                pos_mass = float(np.sum(m_curr_w * np.where(pos_mask, q_corr - min_val, 0.0)))
                if pos_mass > 1e-30:
                    q_corr = np.where(
                        pos_mask, q_corr + rem * (q_corr - min_val) / pos_mass, q_corr
                    )
        q_out = q_corr

    return q_out
