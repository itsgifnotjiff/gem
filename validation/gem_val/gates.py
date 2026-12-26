"""Per-stage regression tolerance gates matching doc/mojo_dycore/03_validation_and_verification.md."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping, Optional

import numpy as np

from .metrics import FieldErrorMetrics, compute_field_metrics
from .schema import StageName


@dataclass(frozen=True)
class ToleranceSpec:
    """Acceptance thresholds for a stage or field."""

    l2_rel_f64: float
    linf_rel_f64: float
    l2_rel_f32: float
    linf_rel_f32: float
    lmass_rel_max: Optional[float] = None

    def for_dtypes(self, ref_dtype: str, cand_dtype: str) -> tuple[float, float]:
        """Select f32 or f64 tolerance automatically based on lowest storage precision."""
        if "float32" in (ref_dtype, cand_dtype):
            return self.l2_rel_f32, self.linf_rel_f32
        return self.l2_rel_f64, self.linf_rel_f64


# Default regression gates aligned with 03_validation_and_verification.md
DEFAULT_STAGE_TOLERANCES: dict[str, ToleranceSpec] = {
    StageName.GRID.value: ToleranceSpec(1e-13, 1e-12, 1e-6, 1e-5),
    StageName.RHS.value: ToleranceSpec(1e-13, 1e-12, 1e-6, 1e-5),
    StageName.ADZ.value: ToleranceSpec(1e-12, 1e-11, 1e-6, 1e-5),
    StageName.PRE.value: ToleranceSpec(1e-12, 1e-11, 1e-6, 1e-5),
    StageName.NLI.value: ToleranceSpec(1e-12, 1e-11, 1e-6, 1e-5),
    StageName.SOL.value: ToleranceSpec(1e-10, 1e-9, 1e-5, 1e-4),
    StageName.BAC.value: ToleranceSpec(1e-12, 1e-11, 1e-6, 1e-5),
    StageName.HZD.value: ToleranceSpec(1e-12, 1e-11, 1e-6, 1e-5, lmass_rel_max=1e-14),
    StageName.YYG.value: ToleranceSpec(1e-12, 1e-11, 1e-6, 1e-5),
    StageName.PSADJ.value: ToleranceSpec(1e-13, 1e-12, 1e-6, 1e-5, lmass_rel_max=1e-14),
    StageName.TRACERS.value: ToleranceSpec(1e-12, 1e-11, 1e-6, 1e-5, lmass_rel_max=1e-14),
    StageName.PHY_BUS.value: ToleranceSpec(1e-11, 1e-10, 1e-5, 1e-4),
    StageName.MACH_BUS.value: ToleranceSpec(1e-10, 1e-9, 1e-5, 1e-4),
    StageName.CANONICAL.value: ToleranceSpec(1e-11, 1e-10, 1e-5, 1e-4),
}


@dataclass(frozen=True)
class GateOutcome:
    """Pass/fail result for one field against its tolerance gate."""

    metrics: FieldErrorMetrics
    l2_tol: float
    linf_tol: float
    passed: bool
    reasons: tuple[str, ...] = field(default_factory=tuple)


@dataclass(frozen=True)
class StageGateReport:
    """Aggregated regression gate report for one GEM stage."""

    stage: str
    passed: bool
    outcomes: tuple[GateOutcome, ...]
    missing_in_candidate: tuple[str, ...] = field(default_factory=tuple)
    extra_in_candidate: tuple[str, ...] = field(default_factory=tuple)

    @property
    def n_passed(self) -> int:
        return sum(1 for o in self.outcomes if o.passed)

    @property
    def n_failed(self) -> int:
        return sum(1 for o in self.outcomes if not o.passed)


def evaluate_stage(
    stage: str,
    candidate_arrays: Mapping[str, np.ndarray],
    reference_arrays: Mapping[str, np.ndarray],
    area_mask: Optional[np.ndarray] = None,
    tolerance_override: Optional[ToleranceSpec] = None,
    per_field_tolerances: Optional[Mapping[str, ToleranceSpec]] = None,
) -> StageGateReport:
    """Evaluate every tensor in a stage against strict regression tolerances."""
    base_tol = tolerance_override or DEFAULT_STAGE_TOLERANCES.get(
        stage, ToleranceSpec(1e-12, 1e-11, 1e-6, 1e-5)
    )
    missing = tuple(sorted(k for k in reference_arrays if k not in candidate_arrays))
    extra = tuple(sorted(k for k in candidate_arrays if k not in reference_arrays))

    outcomes: list[GateOutcome] = []
    for name in sorted(reference_arrays):
        if name not in candidate_arrays:
            continue
        m = compute_field_metrics(
            name=name,
            candidate=candidate_arrays[name],
            reference=reference_arrays[name],
            area_mask=area_mask,
        )
        tol = (per_field_tolerances or {}).get(name, base_tol)
        l2_tol, linf_tol = tol.for_dtypes(m.ref_dtype, m.cand_dtype)

        reasons: list[str] = []
        if not m.is_finite:
            reasons.append(f"non-finite values detected ({m.n_nonfinite})")
        else:
            if m.l2_rel > l2_tol:
                reasons.append(f"L2_rel={m.l2_rel:.3e} > tol={l2_tol:.3e}")
            if m.linf_rel > linf_tol:
                reasons.append(f"Linf_rel={m.linf_rel:.3e} > tol={linf_tol:.3e}")
            if tol.lmass_rel_max is not None and m.lmass_rel > tol.lmass_rel_max:
                reasons.append(f"Lmass_rel={m.lmass_rel:.3e} > tol={tol.lmass_rel_max:.3e}")

        outcomes.append(
            GateOutcome(
                metrics=m,
                l2_tol=l2_tol,
                linf_tol=linf_tol,
                passed=len(reasons) == 0,
                reasons=tuple(reasons),
            )
        )

    stage_passed = len(missing) == 0 and all(o.passed for o in outcomes)
    return StageGateReport(
        stage=stage,
        passed=stage_passed,
        outcomes=tuple(outcomes),
        missing_in_candidate=missing,
        extra_in_candidate=extra,
    )
