"""Phase 5.2 global dry-air mass fixer (`psadj_init` / `psadj_hlt`).

GEM stores the hydrostatic surface log-pressure as
    s = ln(pi_s / p_ref),    p_ref = Cstv_pref_8 = 1e5 Pa.
The dry-air mass integral is the area-weighted sum of surface pressure
    M = sum_ij  area_mask(i,j) * p_ref * exp(s_ij)
with Yin-Yang overlap cells down-weighted by `geomh_area_mask_8` so they
are not double-counted (`psadj_hlt.F90`, `dry_sfc_pressure_hlt_8.F90`).

`apply_psadj` restores a target mass by a uniform additive correction in
pressure space (Cstv_psadj_8 = 1), then converts back to s. All reductions
and the correction accumulate in float64.
"""

from __future__ import annotations

from typing import Optional

import numpy as np

PREF: float = 100000.0


def _as_f64(arr: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(arr, dtype=np.float64)


def _broadcast_mask(s: np.ndarray, area_mask: np.ndarray) -> np.ndarray:
    """Broadcast a LAM (nj, ni) or Yin-Yang (2, nj, ni) mask onto s."""
    w = _as_f64(area_mask)
    if w.shape == s.shape:
        return w
    if s.ndim == 3 and s.shape[0] == 2 and w.shape == s.shape[1:]:
        return np.broadcast_to(w[None, :, :], s.shape)
    if s.ndim == 2 and w.ndim == 3 and w.shape[0] == 2:
        raise ValueError(
            f"LAM s shape {s.shape} is incompatible with Yin-Yang area_mask {w.shape}"
        )
    try:
        return np.broadcast_to(w, s.shape)
    except ValueError as exc:
        raise ValueError(
            f"area_mask shape {w.shape} cannot broadcast to s shape {s.shape}"
        ) from exc


def surface_pressure_from_s(s: np.ndarray, pref: float = PREF) -> np.ndarray:
    """Convert FISL-P log-surface-pressure s to pi_s = p_ref * exp(s)."""
    return float(pref) * np.exp(_as_f64(s))


def compute_dry_air_mass(
    s: np.ndarray,
    area_mask: np.ndarray,
    pref: float = PREF,
    dry_factor: Optional[np.ndarray] = None,
) -> float:
    """Area-weighted global dry-air mass from surface log-pressure s.

    Supports LAM ``s`` of shape ``(nj, ni)`` with mask ``(nj, ni)`` and
    Yin-Yang ``s`` of shape ``(2, nj, ni)`` with mask ``(2, nj, ni)``.
    Optional ``dry_factor`` (same shape as ``s``) multiplies surface
    pressure, matching the ``(1 - sum q)`` dry fraction in
    ``dry_sfc_pressure_hlt_8.F90`` when a column-mean moisture load is known.
    """
    s64 = _as_f64(s)
    if s64.ndim not in (2, 3):
        raise ValueError(f"s must be (nj, ni) or (2, nj, ni), got {s64.shape}")
    w = _broadcast_mask(s64, area_mask)
    ps = float(pref) * np.exp(s64)
    if dry_factor is not None:
        ps = ps * _as_f64(dry_factor)
    return float(np.sum(w * ps, dtype=np.float64))


def psadj_init(
    s: np.ndarray,
    area_mask: np.ndarray,
    pref: float = PREF,
    dry_factor: Optional[np.ndarray] = None,
) -> float:
    """Snapshot the target dry-air mass at the start of ``dynstep`` (`psadj_init`)."""
    return compute_dry_air_mass(s, area_mask, pref=pref, dry_factor=dry_factor)


def apply_psadj(
    s: np.ndarray,
    target_mass: float,
    area_mask: np.ndarray,
    pref: float = PREF,
    dry_factor: Optional[np.ndarray] = None,
    n_iter: int = 2,
) -> np.ndarray:
    """Restore global dry-air mass by a uniform surface-pressure correction.

    Matches the LAM/global additive fixer in ``psadj_hlt.F90``:
        pi_s <- pi_s + (M_target - M_current) / sum(area_mask)
        s    <- ln(pi_s / p_ref)
    A second residual mop-up keeps the float64 relative mass error < 1e-14.
    Returns a new array; the input ``s`` is not mutated.
    """
    s64 = _as_f64(s).copy()
    w = _broadcast_mask(s64, area_mask)
    area = float(np.sum(w, dtype=np.float64))
    if area <= 0.0:
        raise ValueError(f"area_mask sums to non-positive value ({area})")

    pref64 = float(pref)
    target = float(target_mass)
    factor = None if dry_factor is None else _as_f64(dry_factor)

    for _ in range(max(1, int(n_iter))):
        ps = pref64 * np.exp(s64)
        weighted = ps if factor is None else ps * factor
        mass = float(np.sum(w * weighted, dtype=np.float64))
        if factor is None:
            delta = (target - mass) / area
            ps = ps + delta
        else:
            # Correct wet pressure so the dry-weighted integral hits target.
            dry_area = float(np.sum(w * factor, dtype=np.float64))
            if dry_area <= 0.0:
                raise ValueError("dry_factor * area_mask sums to a non-positive value")
            delta = (target - mass) / dry_area
            ps = ps + delta
        if np.any(ps <= 0.0):
            raise ValueError("psadj produced non-positive surface pressure")
        s64 = np.log(ps / pref64)

    return np.ascontiguousarray(s64, dtype=np.float64)
