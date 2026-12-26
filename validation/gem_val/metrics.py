"""Exact GEM diagnostic error norms and conservation metrics (all float64).

Matches the area-weighted L1, L2, Linf, and Lmass definitions in:
  - src/gemdyn/src/canonical/wil_diagnostics.F90
  - src/gemdyn/src/canonical/dcmip_diagnostics.F90
  - src/gemdyn/src/base/psadj_hlt.F90
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np


@dataclass(frozen=True)
class FieldErrorMetrics:
    """Quantitative parity report for a single field vs. a reference."""

    name: str
    shape: tuple[int, ...]
    ref_dtype: str
    cand_dtype: str
    l1_rel: float
    l2_rel: float
    linf_rel: float
    l2_abs: float
    linf_abs: float
    lmass_rel: float
    max_abs_diff: float
    ref_min: float
    ref_max: float
    cand_min: float
    cand_max: float
    n_nonfinite: int
    worst_level_k: Optional[int] = None
    level_l2_rel: tuple[float, ...] = field(default_factory=tuple)

    @property
    def is_finite(self) -> bool:
        return self.n_nonfinite == 0 and np.isfinite(self.l2_rel) and np.isfinite(self.linf_abs)


@dataclass(frozen=True)
class ConservationMetrics:
    """Global mass and tracer conservation audit."""

    dry_air_mass_initial: float
    dry_air_mass_final: float
    dry_air_mass_rel_drift: float
    tracer_mass_rel_drifts: dict[str, float] = field(default_factory=dict)
    tracer_negativity_violations: dict[str, int] = field(default_factory=dict)


def _broadcast_area_weights(
    shape: tuple[int, ...],
    area_mask: Optional[np.ndarray],
) -> np.ndarray:
    """Broadcast 2D/3D Yin-Yang or LAM area weights to match field shape in float64."""
    if area_mask is None:
        return np.ones(shape, dtype=np.float64)
    w = np.asarray(area_mask, dtype=np.float64)
    if w.shape == shape:
        return w
    # Standard LAM 3D (nk, nj, ni) with 2D (nj, ni) area_mask
    if len(shape) == 3 and w.shape == shape[1:]:
        return np.broadcast_to(w[None, :, :], shape)
    # Standard Yin-Yang 4D (2, nk, nj, ni) with 3D (2, nj, ni) area_mask
    if len(shape) == 4 and w.shape == (shape[0], shape[2], shape[3]):
        return np.broadcast_to(w[:, None, :, :], shape)
    # 1D vertical or custom broadcastable shape
    return np.broadcast_to(w, shape)


def compute_field_metrics(
    name: str,
    candidate: np.ndarray,
    reference: np.ndarray,
    area_mask: Optional[np.ndarray] = None,
    zero_floor: float = 1e-30,
) -> FieldErrorMetrics:
    """Compute area-weighted GEM error norms between candidate and reference."""
    cand_arr = np.asarray(candidate)
    ref_arr = np.asarray(reference)
    if cand_arr.shape != ref_arr.shape:
        raise ValueError(
            f"Field '{name}' shape mismatch: candidate {cand_arr.shape} vs reference {ref_arr.shape}"
        )

    c64 = cand_arr.astype(np.float64, copy=False)
    r64 = ref_arr.astype(np.float64, copy=False)

    n_nonfinite = int(
        (c64.size - np.sum(np.isfinite(c64))) + (r64.size - np.sum(np.isfinite(r64)))
    )
    if n_nonfinite > 0:
        return FieldErrorMetrics(
            name=name,
            shape=tuple(c64.shape),
            ref_dtype=str(ref_arr.dtype),
            cand_dtype=str(cand_arr.dtype),
            l1_rel=float("nan"),
            l2_rel=float("nan"),
            linf_rel=float("nan"),
            l2_abs=float("nan"),
            linf_abs=float("nan"),
            lmass_rel=float("nan"),
            max_abs_diff=float("nan"),
            ref_min=float(np.nanmin(r64)) if np.any(np.isfinite(r64)) else float("nan"),
            ref_max=float(np.nanmax(r64)) if np.any(np.isfinite(r64)) else float("nan"),
            cand_min=float(np.nanmin(c64)) if np.any(np.isfinite(c64)) else float("nan"),
            cand_max=float(np.nanmax(c64)) if np.any(np.isfinite(c64)) else float("nan"),
            n_nonfinite=n_nonfinite,
        )

    w = _broadcast_area_weights(c64.shape, area_mask)
    diff = c64 - r64
    abs_diff = np.abs(diff)

    sum_w = float(np.sum(w))
    if sum_w <= 0.0:
        raise ValueError(f"Area weights sum to non-positive value ({sum_w}) for field '{name}'.")

    err_1 = float(np.sum(w * abs_diff))
    ref_1 = float(np.sum(w * np.abs(r64)))
    err_2 = float(np.sqrt(np.sum(w * diff * diff)))
    ref_2 = float(np.sqrt(np.sum(w * r64 * r64)))
    err_inf = float(np.max(abs_diff)) if abs_diff.size else 0.0
    ref_inf = float(np.max(np.abs(r64))) if r64.size else 0.0

    # When reference is identically zero, fall back to absolute norm
    l1_rel = err_1 / ref_1 if ref_1 > zero_floor else err_1
    l2_rel = err_2 / ref_2 if ref_2 > zero_floor else err_2
    linf_rel = err_inf / ref_inf if ref_inf > zero_floor else err_inf
    l2_abs = float(np.sqrt(np.sum(w * diff * diff) / sum_w))

    ref_mass = float(np.sum(w * r64))
    err_mass = float(np.sum(w * diff))
    lmass_rel = abs(err_mass) / abs(ref_mass) if abs(ref_mass) > zero_floor else abs(err_mass)

    # Per-vertical-level L2 diagnostic for 3D (nk, nj, ni) or Yin-Yang 4D (2, nk, nj, ni)
    worst_k: Optional[int] = None
    level_l2: list[float] = []
    if c64.ndim in (3, 4):
        k_axis = 0 if c64.ndim == 3 else 1
        nk = c64.shape[k_axis]
        for k in range(nk):
            slc = (k,) if c64.ndim == 3 else (slice(None), k)
            dk = diff[slc]
            rk = r64[slc]
            wk = w[slc]
            ek2 = float(np.sqrt(np.sum(wk * dk * dk)))
            rk2 = float(np.sqrt(np.sum(wk * rk * rk)))
            level_l2.append(ek2 / rk2 if rk2 > zero_floor else ek2)
        worst_k = int(np.argmax(level_l2))

    return FieldErrorMetrics(
        name=name,
        shape=tuple(c64.shape),
        ref_dtype=str(ref_arr.dtype),
        cand_dtype=str(cand_arr.dtype),
        l1_rel=l1_rel,
        l2_rel=l2_rel,
        linf_rel=linf_rel,
        l2_abs=l2_abs,
        linf_abs=err_inf,
        lmass_rel=lmass_rel,
        max_abs_diff=err_inf,
        ref_min=float(np.min(r64)) if r64.size else 0.0,
        ref_max=float(np.max(r64)) if r64.size else 0.0,
        cand_min=float(np.min(c64)) if c64.size else 0.0,
        cand_max=float(np.max(c64)) if c64.size else 0.0,
        n_nonfinite=0,
        worst_level_k=worst_k,
        level_l2_rel=tuple(level_l2),
    )


def compute_conservation_metrics(
    ps_initial: np.ndarray,
    ps_final: np.ndarray,
    area_mask: np.ndarray,
    tracers_initial: Optional[dict[str, np.ndarray]] = None,
    tracers_final: Optional[dict[str, np.ndarray]] = None,
    dp_initial: Optional[np.ndarray] = None,
    dp_final: Optional[np.ndarray] = None,
    negativity_tol: float = -1e-12,
) -> ConservationMetrics:
    """Compute global dry-air surface pressure mass drift and tracer mass conservation."""
    w2d = np.asarray(area_mask, dtype=np.float64)
    p0 = np.asarray(ps_initial, dtype=np.float64)
    p1 = np.asarray(ps_final, dtype=np.float64)

    m0 = float(np.sum(w2d * p0))
    m1 = float(np.sum(w2d * p1))
    rel_drift = abs(m1 - m0) / abs(m0) if abs(m0) > 1e-30 else abs(m1 - m0)

    tr_drifts: dict[str, float] = {}
    tr_neg: dict[str, int] = {}
    if tracers_initial and tracers_final:
        for name, q0 in tracers_initial.items():
            if name not in tracers_final:
                continue
            q0_64 = np.asarray(q0, dtype=np.float64)
            q1_64 = np.asarray(tracers_final[name], dtype=np.float64)
            w_nd = _broadcast_area_weights(q0_64.shape, w2d)
            if dp_initial is not None and dp_final is not None:
                mass0 = float(np.sum(w_nd * np.asarray(dp_initial, dtype=np.float64) * q0_64))
                mass1 = float(np.sum(w_nd * np.asarray(dp_final, dtype=np.float64) * q1_64))
            else:
                mass0 = float(np.sum(w_nd * q0_64))
                mass1 = float(np.sum(w_nd * q1_64))
            tr_drifts[name] = (
                abs(mass1 - mass0) / abs(mass0) if abs(mass0) > 1e-30 else abs(mass1 - mass0)
            )
            tr_neg[name] = int(np.sum(q1_64 < negativity_tol))

    return ConservationMetrics(
        dry_air_mass_initial=m0,
        dry_air_mass_final=m1,
        dry_air_mass_rel_drift=rel_drift,
        tracer_mass_rel_drifts=tr_drifts,
        tracer_negativity_violations=tr_neg,
    )


def compute_fast_pair_metrics(
    candidate: np.ndarray,
    reference: np.ndarray,
) -> dict[str, float]:
    """Fast unweighted pair summary using `boreal.stat.pair_metrics` when installed.

    Falls back to pure NumPy float64 if `boreal-stat` is not present.
    For official GEM area-weighted / Yin-Yang masked regression gates, always
    use `compute_field_metrics()`.
    """
    try:
        from boreal.stat import pair_metrics  # type: ignore[import-not-found]

        res = pair_metrics(np.asarray(reference), np.asarray(candidate))
        return {str(k): float(v) for k, v in dict(res).items()}
    except ImportError:
        c64 = np.asarray(candidate, dtype=np.float64)
        r64 = np.asarray(reference, dtype=np.float64)
        diff = c64 - r64
        rmse = float(np.sqrt(np.mean(diff * diff)))
        mae = float(np.mean(np.abs(diff)))
        max_abs = float(np.max(np.abs(diff))) if diff.size else 0.0
        bias = float(np.mean(diff))
        return {"rmse": rmse, "mae": mae, "max_abs": max_abs, "bias": bias}

