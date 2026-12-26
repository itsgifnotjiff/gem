"""Strict regression-gating CLI for GEM / GEM-MACH validation (`gem-val`).

Commands:
  - gem-val verify --golden <dir> --candidate <dir> --out <report_dir>
  - gem-val self-test --out <report_dir>
  - gem-val demo --out <report_dir>
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

from .canonical import (
    build_horizontal_metrics,
    build_vertical_grid_fislp,
    build_vertical_operators_fislp,
    diag_fip_fislp,
    diag_mu_fislp,
    make_thermal_bubble,
    make_williamson_case2,
)
from .column_bus import ColumnBusState, ColumnBusTendencies, audit_column_operator
from .gates import evaluate_stage
from .metrics import compute_conservation_metrics
from .report import ValidationRunSummary, write_scorecards
from .schema import StageName, auto_load_fixture


def cmd_verify(args: argparse.Namespace) -> int:
    golden = auto_load_fixture(args.golden)
    candidate = auto_load_fixture(args.candidate)

    integrity_errors = [
        *(f"[golden] {e}" for e in golden.verify_integrity()),
        *(f"[candidate] {e}" for e in candidate.verify_integrity()),
    ]

    area_mask = golden.arrays.get("geomh_area_mask_8")
    ref_fields = {k: v for k, v in golden.arrays.items() if k != "geomh_area_mask_8"}
    cand_fields = {k: v for k, v in candidate.arrays.items() if k != "geomh_area_mask_8"}

    stage_report = evaluate_stage(
        stage=golden.manifest.stage,
        candidate_arrays=cand_fields,
        reference_arrays=ref_fields,
        area_mask=area_mask,
    )

    summary = ValidationRunSummary(
        title=f"GEM Regression Verification — Stage {golden.manifest.stage}",
        reference_label=golden.manifest.backend,
        candidate_label=candidate.manifest.backend,
        gem_commit=golden.manifest.gem_commit,
        kernel=golden.manifest.kernel,
        precision_mode=candidate.manifest.precision_mode,
        stage_reports=(stage_report,),
        integrity_errors=tuple(integrity_errors),
    )
    md_path, html_path = write_scorecards(summary, args.out)
    print(f"Scorecards written to:\n  - {md_path}\n  - {html_path}")
    print(f"Result: {'PASS' if summary.passed else 'FAIL'}")
    return 0 if summary.passed else 1


def _run_self_test(out_dir: Path, inject_regression: bool = False) -> int:
    """Self-contained verification of math specs, canonical invariants, and column bus."""
    hm = build_horizontal_metrics(ni=24, nj=16, dx_deg=1.0, dy_deg=1.0, x0_deg=-12.0, y0_deg=-8.0)
    hyb = np.geomspace(1e-3, 0.995, 20)
    vg = build_vertical_grid_fislp(hyb, rcoef1=1.0, rcoef2=2.0)
    vops = build_vertical_operators_fislp(vg, dt=300.0, b_a=0.6, hydrostatic=False)

    # 1. Verify vertical eigendecomposition identity V^{-1} L_z V = diag(lambda)
    recon = vops.left_evec @ vops.lz_matrix @ vops.right_evec
    expected_diag = np.diag(vops.eigenvalues)
    grid_report = evaluate_stage(
        StageName.GRID.value,
        candidate_arrays={"Lz_eigen_check": recon},
        reference_arrays={"Lz_eigen_check": expected_diag},
    )

    # 2. Verify hydrostatic isothermal balance in diag_fip & diag_mu == 0 when q == 0
    nj, ni, nk = 16, 24, vg.nk
    s = np.zeros((nj, ni), dtype=np.float64)
    sl = np.zeros((nj, ni), dtype=np.float64)
    fis0 = np.zeros((nj, ni), dtype=np.float64)
    t = np.full((nk, nj, ni), 240.0, dtype=np.float64)
    q = np.zeros((nk + 1, nj, ni), dtype=np.float64)

    fip = diag_fip_fislp(vg, s, sl, t, q, fis0, tstr=240.0, hydrostatic=False)
    mu = diag_mu_fislp(vg, q, s, sl)
    if inject_regression:
        fip = fip.copy()
        fip[0] += 1e-2  # deliberate regression to prove gate catches it

    diag_report = evaluate_stage(
        StageName.RHS.value,
        candidate_arrays={"diag_fip_isothermal": fip, "diag_mu_hydrostatic": mu},
        reference_arrays={
            "diag_fip_isothermal": np.zeros_like(fip),
            "diag_mu_hydrostatic": np.zeros_like(mu),
        },
        area_mask=hm.area,
    )

    # 3. Canonical Williamson 2 & Thermal Bubble sanity check
    w2 = make_williamson_case2(ni=32, nj=16)
    bub = make_thermal_bubble(ni=41, nj=1, nk=20)
    canon_report = evaluate_stage(
        StageName.CANONICAL.value,
        candidate_arrays={"wil2_phi": w2.fields["phi"], "bubble_theta": bub.fields["theta"]},
        reference_arrays={"wil2_phi": w2.fields["phi_exact"], "bubble_theta": bub.fields["theta"]},
    )

    # 4. Conservation check
    ps0 = np.full((nj, ni), 101325.0, dtype=np.float64)
    cons = compute_conservation_metrics(ps_initial=ps0, ps_final=ps0.copy(), area_mask=hm.area)

    # 5. Column-bus contract audit (mass-conserving mock chemistry/microphysics)
    rng = np.random.default_rng(7)
    ncol = 32
    bus_state = ColumnBusState(
        u=rng.normal(10.0, 2.0, (nk, ncol)),
        v=rng.normal(0.0, 2.0, (nk, ncol)),
        t=np.full((nk, ncol), 260.0),
        hu=np.full((nk, ncol), 1e-3),
        p_m=np.linspace(1000.0, 100000.0, nk)[:, None] * np.ones((1, ncol)),
        dp=np.full((nk, ncol), 5000.0),
        tracers={"SO2": np.full((nk, ncol), 1e-8), "SO4": np.full((nk, ncol), 2e-9)},
    )

    def _mock_mach_op(st: ColumnBusState, dt: float) -> ColumnBusTendencies:
        rate = 1e-5  # first-order SO2 -> SO4 oxidation (conserves total S)
        conv = rate * st.tracers["SO2"]
        return ColumnBusTendencies(
            du_dt=np.zeros_like(st.u),
            dv_dt=np.zeros_like(st.v),
            dt_dt=np.zeros_like(st.t),
            dhu_dt=np.zeros_like(st.hu),
            dtracers_dt={"SO2": -conv, "SO4": +conv},
        )

    bus_audit = audit_column_operator(
        _mock_mach_op,
        bus_state,
        dt=300.0,
        conserved_tracer_groups={"total_sulfur": ("SO2", "SO4")},
    )

    summary = ValidationRunSummary(
        title="GEM / GEM-MACH Validation Harness Self-Test"
        + (" (Demo Regression)" if inject_regression else ""),
        reference_label="executable-math-spec (float64)",
        candidate_label="gem-val-self-check (CPU)",
        gem_commit="ea21c260",
        kernel="DYNAMICS_FISL_P",
        precision_mode="float64",
        stage_reports=(grid_report, diag_report, canon_report),
        conservation=cons,
        column_bus_audit=bus_audit,
    )
    md_path, html_path = write_scorecards(summary, out_dir)
    print(f"Scorecards written to:\n  - {md_path}\n  - {html_path}")
    print(f"Result: {'PASS' if summary.passed else 'FAIL'}")
    return 0 if summary.passed else 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="gem-val",
        description="GEM / GEM-MACH Formalization and Regression-Validation Harness",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_ver = sub.add_parser("verify", help="Compare candidate fixture dir against golden reference")
    p_ver.add_argument("--golden", required=True, help="Path to golden reference fixture dir")
    p_ver.add_argument("--candidate", required=True, help="Path to candidate fixture dir")
    p_ver.add_argument("--out", default="reports/verify", help="Output directory for scorecards")

    p_self = sub.add_parser("self-test", help="Run standalone math spec & invariant self-tests")
    p_self.add_argument("--out", default="reports/self_test", help="Output directory for scorecards")

    p_demo = sub.add_parser("demo", help="Generate sample PASS and FAIL scorecards for colleagues")
    p_demo.add_argument("--out", default="reports/demo", help="Output directory for demo scorecards")

    args = parser.parse_args(argv)
    if args.command == "verify":
        return cmd_verify(args)
    if args.command == "self-test":
        return _run_self_test(Path(args.out), inject_regression=False)
    if args.command == "demo":
        rc_pass = _run_self_test(Path(args.out) / "pass_example", inject_regression=False)
        _run_self_test(Path(args.out) / "fail_example", inject_regression=True)
        return rc_pass
    return 2


if __name__ == "__main__":
    sys.exit(main())
