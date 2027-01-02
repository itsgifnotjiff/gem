"""Offline regression tests against committed canonical fixtures (no HPC required)."""

from __future__ import annotations

from pathlib import Path

from gem_val.canonical.fislp_step import (
    FISLPState,
    fislp_bac,
    fislp_nli,
    fislp_pre,
    fislp_rhs,
    solve_helmholtz_direct_periodic,
)
from gem_val.canonical.grid_spec import (
    build_vertical_grid_fislp,
    build_vertical_operators_fislp,
)
from gem_val.gates import evaluate_stage
from gem_val.schema import auto_load_fixture

_FIXTURE_ROOT = Path(__file__).resolve().parents[1] / "fixtures" / "canonical"


def test_committed_canonical_fixtures_verify_cleanly() -> None:
    init = auto_load_fixture(_FIXTURE_ROOT / "synthetic_initial_state")
    ref_rhs = auto_load_fixture(_FIXTURE_ROOT / "fislp_bubble_rhs")
    ref_bac = auto_load_fixture(_FIXTURE_ROOT / "fislp_bubble_bac")

    a = init.arrays
    vg = build_vertical_grid_fislp(a["hyb"])
    vops = build_vertical_operators_fislp(vg, dt=float(init.manifest.dt), b_a=0.6, hydrostatic=False)
    st = FISLPState(
        u=a["u"],
        v=a["v"],
        w=a["w"],
        t=a["t"],
        zd=a["zd"],
        s=a["s"],
        sl=a["sl"],
        q=a["q"],
        fis0=a["fis0"],
    )

    inv_dx = inv_dy = 1.0e-3
    rhs = fislp_rhs(st, vg, vops, inv_dx, inv_dy, tstr=240.0, hydrostatic=False)
    rep_rhs = evaluate_stage("RHS", rhs, ref_rhs.arrays)
    assert rep_rhs.passed, f"Offline RHS fixture mismatch: {rep_rhs}"

    pre = fislp_pre(rhs, st.fis0, vg, vops, inv_dx, inv_dy, tstr=240.0)
    nl, rhs_sol = fislp_nli(st, pre["rc"], vg, vops, inv_dx, inv_dy, tstr=240.0, hydrostatic=False)
    lhs = solve_helmholtz_direct_periodic(rhs_sol, vops, inv_dx, inv_dy)
    st_next = fislp_bac(lhs, pre, nl, st.sl, st.fis0, vg, vops, inv_dx, inv_dy, tstr=240.0, hydrostatic=False)

    cand_bac = {
        "u": st_next.u,
        "v": st_next.v,
        "w": st_next.w,
        "t": st_next.t,
        "zd": st_next.zd,
        "s": st_next.s,
        "q": st_next.q,
    }
    rep_bac = evaluate_stage("BAC", cand_bac, ref_bac.arrays)
    assert rep_bac.passed, f"Offline BAC fixture mismatch: {rep_bac}"
