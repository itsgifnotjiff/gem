"""Column-bus contract validator for rpnphy and GEM-MACH (mach).

Verifies that any atmospheric physics (rpnphy) or air-quality chemistry/aerosol
(GEM-MACH 3.2: ADOM2KPP + CAM2BINS or CAM12BINS) implementation obeys:
  1. Strict column independence (shuffling horizontal columns produces identical
     per-column tendencies — mandatory for safe GPU batching across (j, i)).
  2. Non-negativity of moisture & chemical/aerosol mixing ratios after applying dt.
  3. Column mass / water / element conservation within tolerance.
  4. Finiteness (zero NaN/Inf).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Optional

import numpy as np


@dataclass
class ColumnBusState:
    """Minimal column-independent state passed from gemdyn into rpnphy / mach.

    All 3D arrays use (nk, ncol) layout (flattened horizontal columns).
    """

    u: np.ndarray        # (nk, ncol) m/s
    v: np.ndarray        # (nk, ncol) m/s
    t: np.ndarray        # (nk, ncol) K
    hu: np.ndarray       # (nk, ncol) specific humidity kg/kg
    p_m: np.ndarray      # (nk, ncol) momentum-level pressure Pa
    dp: np.ndarray       # (nk, ncol) layer pressure thickness Pa (>0)
    tracers: dict[str, np.ndarray] = field(default_factory=dict)  # each (nk, ncol)

    @property
    def nk(self) -> int:
        return int(self.u.shape[0])

    @property
    def ncol(self) -> int:
        return int(self.u.shape[1])

    def permute_columns(self, perm: np.ndarray) -> "ColumnBusState":
        return ColumnBusState(
            u=self.u[:, perm].copy(),
            v=self.v[:, perm].copy(),
            t=self.t[:, perm].copy(),
            hu=self.hu[:, perm].copy(),
            p_m=self.p_m[:, perm].copy(),
            dp=self.dp[:, perm].copy(),
            tracers={k: v[:, perm].copy() for k, v in self.tracers.items()},
        )


@dataclass
class ColumnBusTendencies:
    """Tendencies returned by a column physics or GEM-MACH chemistry operator."""

    du_dt: np.ndarray
    dv_dt: np.ndarray
    dt_dt: np.ndarray
    dhu_dt: np.ndarray
    dtracers_dt: dict[str, np.ndarray] = field(default_factory=dict)
    surface_precip_flux: Optional[np.ndarray] = None  # (ncol,) kg/(m^2 s)
    surface_dep_flux: dict[str, np.ndarray] = field(default_factory=dict)  # (ncol,)


ColumnOperator = Callable[[ColumnBusState, float], ColumnBusTendencies]


@dataclass(frozen=True)
class ColumnBusAuditReport:
    passed: bool
    column_independence_max_diff: float
    negativity_violations: dict[str, int]
    nonfinite_fields: tuple[str, ...]
    water_mass_rel_error: Optional[float]
    tracer_mass_rel_errors: dict[str, float]
    reasons: tuple[str, ...]


def audit_column_operator(
    operator: ColumnOperator,
    state: ColumnBusState,
    dt: float,
    g: float = 9.80616,
    non_negative_tracers: Optional[tuple[str, ...]] = None,
    conserved_tracer_groups: Optional[dict[str, tuple[str, ...]]] = None,
    check_total_water: bool = False,
    water_species: tuple[str, ...] = ("QC", "QR"),
    perm_tol: float = 1e-13,
    mass_tol: float = 1e-11,
    neg_tol: float = -1e-15,
    seed: int = 42,
) -> ColumnBusAuditReport:
    """Run all scientific & GPU-safety invariants on a column physics/chemistry op."""
    reasons: list[str] = []
    tend = operator(state, dt)

    # 1. Finiteness audit
    nonfinite: list[str] = []
    for fname, arr in [
        ("du_dt", tend.du_dt),
        ("dv_dt", tend.dv_dt),
        ("dt_dt", tend.dt_dt),
        ("dhu_dt", tend.dhu_dt),
    ]:
        if not np.all(np.isfinite(arr)):
            nonfinite.append(fname)
    for tname, tarr in tend.dtracers_dt.items():
        if not np.all(np.isfinite(tarr)):
            nonfinite.append(f"dtracers_dt[{tname}]")
    if nonfinite:
        reasons.append(f"Non-finite tendencies: {', '.join(nonfinite)}")

    # 2. Column-permutation invariance (proves zero hidden horizontal coupling)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(state.ncol)
    inv_perm = np.argsort(perm)
    tend_perm = operator(state.permute_columns(perm), dt)

    max_perm_diff = 0.0
    for a, b in [
        (tend.du_dt, tend_perm.du_dt[:, inv_perm]),
        (tend.dv_dt, tend_perm.dv_dt[:, inv_perm]),
        (tend.dt_dt, tend_perm.dt_dt[:, inv_perm]),
        (tend.dhu_dt, tend_perm.dhu_dt[:, inv_perm]),
    ]:
        max_perm_diff = max(max_perm_diff, float(np.max(np.abs(a - b))))
    for tname, a in tend.dtracers_dt.items():
        b = tend_perm.dtracers_dt[tname][:, inv_perm]
        max_perm_diff = max(max_perm_diff, float(np.max(np.abs(a - b))))
    if max_perm_diff > perm_tol:
        reasons.append(
            f"Column-independence violated: max permutation diff={max_perm_diff:.3e} > {perm_tol:.3e}"
        )

    # 3. Non-negativity after explicit Euler tendency update
    neg_counts: dict[str, int] = {}
    hu_next = state.hu.astype(np.float64) + dt * tend.dhu_dt.astype(np.float64)
    n_hu_neg = int(np.sum(hu_next < neg_tol))
    if n_hu_neg > 0:
        neg_counts["HU"] = n_hu_neg
        reasons.append(f"HU negativity violation: {n_hu_neg} cells < {neg_tol}")

    tr_check = non_negative_tracers if non_negative_tracers is not None else tuple(state.tracers)
    for tname in tr_check:
        if tname in state.tracers and tname in tend.dtracers_dt:
            q_next = state.tracers[tname].astype(np.float64) + dt * tend.dtracers_dt[tname].astype(
                np.float64
            )
            n_neg = int(np.sum(q_next < neg_tol))
            if n_neg > 0:
                neg_counts[tname] = n_neg
                reasons.append(f"Tracer '{tname}' negativity violation: {n_neg} cells < {neg_tol}")

    # 4. Total column water conservation (optional, for microphysics/convection)
    water_rel_err: Optional[float] = None
    if check_total_water:
        dp_g = state.dp.astype(np.float64) / g
        w0 = np.sum(dp_g * state.hu.astype(np.float64), axis=0)
        w1 = np.sum(dp_g * hu_next, axis=0)
        for sp in water_species:
            if sp in state.tracers:
                q0 = state.tracers[sp].astype(np.float64)
                dq = tend.dtracers_dt.get(sp, np.zeros_like(q0)).astype(np.float64)
                w0 = w0 + np.sum(dp_g * q0, axis=0)
                w1 = w1 + np.sum(dp_g * (q0 + dt * dq), axis=0)
        if tend.surface_precip_flux is not None:
            w1 = w1 + dt * tend.surface_precip_flux.astype(np.float64)
        denom = float(np.sum(np.abs(w0)))
        water_rel_err = float(np.sum(np.abs(w1 - w0)) / denom) if denom > 1e-30 else 0.0
        if water_rel_err > mass_tol:
            reasons.append(
                f"Total water conservation error={water_rel_err:.3e} > tol={mass_tol:.3e}"
            )

    # 5. Conserved chemical/aerosol tracer families (e.g. total sulfur, total nitrogen)
    tr_mass_errs: dict[str, float] = {}
    if conserved_tracer_groups:
        dp_g = state.dp.astype(np.float64) / g
        for family, members in conserved_tracer_groups.items():
            m0 = np.zeros(state.ncol, dtype=np.float64)
            m1 = np.zeros(state.ncol, dtype=np.float64)
            for sp in members:
                if sp in state.tracers:
                    q0 = state.tracers[sp].astype(np.float64)
                    dq = tend.dtracers_dt.get(sp, np.zeros_like(q0)).astype(np.float64)
                    m0 += np.sum(dp_g * q0, axis=0)
                    m1 += np.sum(dp_g * (q0 + dt * dq), axis=0)
                if sp in tend.surface_dep_flux:
                    m1 += dt * tend.surface_dep_flux[sp].astype(np.float64)
            denom = float(np.sum(np.abs(m0)))
            err = float(np.sum(np.abs(m1 - m0)) / denom) if denom > 1e-30 else 0.0
            tr_mass_errs[family] = err
            if err > mass_tol:
                reasons.append(
                    f"Tracer family '{family}' mass error={err:.3e} > tol={mass_tol:.3e}"
                )

    return ColumnBusAuditReport(
        passed=len(reasons) == 0,
        column_independence_max_diff=max_perm_diff,
        negativity_violations=neg_counts,
        nonfinite_fields=tuple(nonfinite),
        water_mass_rel_error=water_rel_err,
        tracer_mass_rel_errors=tr_mass_errs,
        reasons=tuple(reasons),
    )
