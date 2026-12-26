"""GEM / GEM-MACH Formalization and Regression-Validation Harness."""

from .schema import (
    BorealIOAdapter,
    FixtureBundle,
    FixtureManifest,
    IOAdapter,
    NpzAdapter,
    RawFortranBinaryAdapter,
    StageName,
    Staggering,
    TensorContract,
    TensorSpec,
)
from .metrics import (
    ConservationMetrics,
    FieldErrorMetrics,
    compute_conservation_metrics,
    compute_fast_pair_metrics,
    compute_field_metrics,
)
from .gates import (
    GateOutcome,
    StageGateReport,
    ToleranceSpec,
    DEFAULT_STAGE_TOLERANCES,
    evaluate_stage,
)

__all__ = [
    "BorealIOAdapter",
    "ConservationMetrics",
    "DEFAULT_STAGE_TOLERANCES",
    "FieldErrorMetrics",
    "FixtureBundle",
    "FixtureManifest",
    "GateOutcome",
    "IOAdapter",
    "NpzAdapter",
    "RawFortranBinaryAdapter",
    "StageGateReport",
    "StageName",
    "Staggering",
    "TensorContract",
    "TensorSpec",
    "ToleranceSpec",
    "compute_conservation_metrics",
    "compute_fast_pair_metrics",
    "compute_field_metrics",
    "evaluate_stage",
]
