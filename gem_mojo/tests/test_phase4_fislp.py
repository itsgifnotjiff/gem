"""Phase 4.1–4.3 FISL-P core verification gated through gem_val.evaluate_stage()."""

from __future__ import annotations

import numpy as np

from gem_mojo.fislp import (
    FISLPState,
    fislp_bac,
    fislp_nli,
    fislp_pre,
    fislp_rhs,
    fislp_tstpdyn,
)
from gem_val import StageName, evaluate_stage
from gem_val.canonical.fislp_step import (
    FISLPState as RefState,
    fislp_bac as ref_bac,
    fislp_nli as ref_nli,
    fislp_pre as ref_pre,
    fislp_rhs as ref_rhs,
    fislp_tstpdyn as ref_tstpdyn,
    solve_helmholtz_direct_periodic,
)
from gem_val.canonical.grid_spec import (
    build_vertical_grid_fislp,
    build_vertical_operators_fislp,
)


def _as_ref(st: FISLPState) -> RefState:
    return RefState(
        u=st.u, v=st.v, w=st.w, t=st.t, zd=st.zd,
        s=st.s, sl=st.sl, q=st.q, fis0=st.fis0,
    )


def _perturbed_state(
    nk: int, nj: int, ni: int, tstr: float = 240.0, seed: int = 2026
) -> FISLPState:
    rng = np.random.default_rng(seed)
    return FISLPState(
        u=rng.normal(0.0, 2.0, (nk, nj, ni)),
        v=rng.normal(0.0, 2.0, (nk, nj, ni)),
        w=rng.normal(0.0, 0.05, (nk, nj, ni)),
        t=tstr + rng.normal(0.0, 4.0, (nk, nj, ni)),
        zd=rng.normal(0.0, 1.0e-4, (nk, nj, ni)),
        s=rng.normal(0.0, 0.01, (nj, ni)),
        sl=np.zeros((nj, ni), dtype=np.float64),
        q=rng.normal(0.0, 5.0e-4, (nk + 1, nj, ni)),
        fis0=rng.uniform(0.0, 500.0, (nj, ni)),
    )


def _rest_state(nk: int, nj: int, ni: int, tstr: float = 240.0) -> FISLPState:
    return FISLPState(
        u=np.zeros((nk, nj, ni), dtype=np.float64),
        v=np.zeros((nk, nj, ni), dtype=np.float64),
        w=np.zeros((nk, nj, ni), dtype=np.float64),
        t=np.full((nk, nj, ni), tstr, dtype=np.float64),
        zd=np.zeros((nk, nj, ni), dtype=np.float64),
        s=np.zeros((nj, ni), dtype=np.float64),
        sl=np.zeros((nj, ni), dtype=np.float64),
        q=np.zeros((nk + 1, nj, ni), dtype=np.float64),
        fis0=np.zeros((nj, ni), dtype=np.float64),
    )


def _grid(nk: int = 12, dt: float = 10.0, hydrostatic: bool = False):
    hyb = np.geomspace(1e-2, 0.99, nk)
    vg = build_vertical_grid_fislp(hyb)
    vops = build_vertical_operators_fislp(vg, dt=dt, b_a=0.6, hydrostatic=hydrostatic)
    return vg, vops


def test_fislp_rhs_parity_against_canonical():
    vg, vops = _grid(hydrostatic=False)
    st = _perturbed_state(vg.nk, 6, 8)
    inv_dx = inv_dy = 1.0e-3
    cand = fislp_rhs(st, vg, vops, inv_dx, inv_dy, tstr=240.0, hydrostatic=False)
    ref = ref_rhs(_as_ref(st), vg, vops, inv_dx, inv_dy, tstr=240.0, hydrostatic=False)
    rep = evaluate_stage(StageName.RHS.value, cand, ref)
    assert rep.passed, f"RHS parity failed: {rep}"


def test_fislp_rhs_hydrostatic_parity():
    vg, vops = _grid(hydrostatic=True)
    st = _perturbed_state(vg.nk, 5, 7, seed=11)
    st.q[:] = 0.0
    inv_dx = inv_dy = 2.0e-3
    cand = fislp_rhs(st, vg, vops, inv_dx, inv_dy, hydrostatic=True)
    ref = ref_rhs(_as_ref(st), vg, vops, inv_dx, inv_dy, hydrostatic=True)
    rep = evaluate_stage(StageName.RHS.value, cand, ref)
    assert rep.passed, f"Hydrostatic RHS parity failed: {rep}"


def test_fislp_pre_parity_against_canonical():
    vg, vops = _grid(hydrostatic=False)
    st = _perturbed_state(vg.nk, 6, 8, seed=3)
    inv_dx = inv_dy = 1.0e-3
    rhs = ref_rhs(_as_ref(st), vg, vops, inv_dx, inv_dy, hydrostatic=False)
    cand = fislp_pre(rhs, st.fis0, vg, vops, inv_dx, inv_dy)
    ref = ref_pre(rhs, st.fis0, vg, vops, inv_dx, inv_dy)
    rep = evaluate_stage(
        StageName.PRE.value,
        {"ru": cand["ru"], "rv": cand["rv"], "rc": cand["rc"], "rt": cand["rt"], "rf": cand["rf"]},
        {"ru": ref["ru"], "rv": ref["rv"], "rc": ref["rc"], "rt": ref["rt"], "rf": ref["rf"]},
    )
    assert rep.passed, f"PRE parity failed: {rep}"


def test_fislp_nli_parity_against_canonical():
    vg, vops = _grid(hydrostatic=False)
    st = _perturbed_state(vg.nk, 6, 8, seed=5)
    inv_dx = inv_dy = 1.0e-3
    rhs = ref_rhs(_as_ref(st), vg, vops, inv_dx, inv_dy, hydrostatic=False)
    pre = ref_pre(rhs, st.fis0, vg, vops, inv_dx, inv_dy)
    nl_c, rhs_c = fislp_nli(st, pre["rc"], vg, vops, inv_dx, inv_dy, hydrostatic=False)
    nl_r, rhs_r = ref_nli(_as_ref(st), pre["rc"], vg, vops, inv_dx, inv_dy, hydrostatic=False)
    cand = {**nl_c, "rhs_sol": rhs_c}
    ref = {**nl_r, "rhs_sol": rhs_r}
    rep = evaluate_stage(StageName.NLI.value, cand, ref)
    assert rep.passed, f"NLI parity failed: {rep}"


def test_fislp_nli_hydrostatic_parity():
    vg, vops = _grid(hydrostatic=True)
    st = _perturbed_state(vg.nk, 5, 7, seed=17)
    st.q[:] = 0.0
    inv_dx = inv_dy = 2.0e-3
    rhs = ref_rhs(_as_ref(st), vg, vops, inv_dx, inv_dy, hydrostatic=True)
    pre = ref_pre(rhs, st.fis0, vg, vops, inv_dx, inv_dy)
    nl_c, rhs_c = fislp_nli(st, pre["rc"], vg, vops, inv_dx, inv_dy, hydrostatic=True)
    nl_r, rhs_r = ref_nli(_as_ref(st), pre["rc"], vg, vops, inv_dx, inv_dy, hydrostatic=True)
    cand = {**nl_c, "rhs_sol": rhs_c}
    ref = {**nl_r, "rhs_sol": rhs_r}
    rep = evaluate_stage(StageName.NLI.value, cand, ref)
    assert rep.passed, f"Hydrostatic NLI parity failed: {rep}"


def test_fislp_bac_parity_against_canonical():
    vg, vops = _grid(hydrostatic=False)
    st = _perturbed_state(vg.nk, 6, 8, seed=9)
    inv_dx = inv_dy = 1.0e-3
    rhs = ref_rhs(_as_ref(st), vg, vops, inv_dx, inv_dy, hydrostatic=False)
    pre = ref_pre(rhs, st.fis0, vg, vops, inv_dx, inv_dy)
    nl, rhs_sol = ref_nli(_as_ref(st), pre["rc"], vg, vops, inv_dx, inv_dy, hydrostatic=False)
    lhs = solve_helmholtz_direct_periodic(rhs_sol, vops, inv_dx, inv_dy)
    cand_st = fislp_bac(lhs, pre, nl, st.sl, st.fis0, vg, vops, inv_dx, inv_dy, hydrostatic=False)
    ref_st = ref_bac(lhs, pre, nl, st.sl, st.fis0, vg, vops, inv_dx, inv_dy, hydrostatic=False)
    cand = {
        "u": cand_st.u, "v": cand_st.v, "w": cand_st.w, "t": cand_st.t,
        "zd": cand_st.zd, "s": cand_st.s, "q": cand_st.q,
    }
    ref = {
        "u": ref_st.u, "v": ref_st.v, "w": ref_st.w, "t": ref_st.t,
        "zd": ref_st.zd, "s": ref_st.s, "q": ref_st.q,
    }
    rep = evaluate_stage(StageName.BAC.value, cand, ref)
    assert rep.passed, f"BAC parity failed: {rep}"


def test_fislp_rest_state_invariance():
    """Isothermal rest state must remain invariant to < 1e-13 using the canonical solver."""
    vg, _ = _grid(nk=12, dt=10.0, hydrostatic=False)
    inv_dx = inv_dy = 1.0e-3
    for hydro in (True, False):
        vops = build_vertical_operators_fislp(vg, dt=10.0, b_a=0.6, hydrostatic=hydro)
        st = _rest_state(vg.nk, 4, 16)
        for _ in range(3):
            st = fislp_tstpdyn(
                st, vg, vops, inv_dx, inv_dy, tstr=240.0, hydrostatic=hydro,
                helmholtz_solver=solve_helmholtz_direct_periodic,
            )
        np.testing.assert_allclose(st.u, 0.0, atol=1e-13)
        np.testing.assert_allclose(st.v, 0.0, atol=1e-13)
        np.testing.assert_allclose(st.w, 0.0, atol=1e-13)
        np.testing.assert_allclose(st.t, 240.0, atol=1e-12)
        np.testing.assert_allclose(st.s, 0.0, atol=1e-13)
        np.testing.assert_allclose(st.q, 0.0, atol=1e-13)

        st_ref = RefState(
            u=np.zeros_like(st.u), v=np.zeros_like(st.v), w=np.zeros_like(st.w),
            t=np.full_like(st.t, 240.0), zd=np.zeros_like(st.zd),
            s=np.zeros_like(st.s), sl=np.zeros_like(st.sl),
            q=np.zeros_like(st.q), fis0=np.zeros_like(st.fis0),
        )
        for _ in range(3):
            st_ref = ref_tstpdyn(st_ref, vg, vops, inv_dx, inv_dy, hydrostatic=hydro)
        rep = evaluate_stage(
            StageName.BAC.value,
            {"u": st.u, "v": st.v, "w": st.w, "t": st.t, "s": st.s, "q": st.q},
            {"u": st_ref.u, "v": st_ref.v, "w": st_ref.w, "t": st_ref.t, "s": st_ref.s, "q": st_ref.q},
        )
        assert rep.passed, f"Rest-state BAC gate failed (hydro={hydro}): {rep}"


def test_fislp_five_step_warm_bubble():
    """5-step 2D non-hydrostatic warm bubble with the canonical Helmholtz solver."""
    hyb = np.geomspace(5e-2, 0.98, 16)
    vg = build_vertical_grid_fislp(hyb)
    vops = build_vertical_operators_fislp(vg, dt=2.0, b_a=0.6, hydrostatic=False)
    nk, nj, ni = vg.nk, 1, 21
    st = _rest_state(nk, nj, ni)
    x = np.arange(ni, dtype=np.float64) - 0.5 * (ni - 1)
    k_idx = np.arange(nk, dtype=np.float64) - (nk * 0.65)
    kk, xx = np.meshgrid(k_idx, x, indexing="ij")
    st.t[:, 0, :] += 1.0 * np.exp(-((xx / 3.0) ** 2 + (kk / 2.5) ** 2))

    st_ref = _as_ref(st).copy()
    inv_dx = inv_dy = 1.0 / 500.0
    for _ in range(5):
        st = fislp_tstpdyn(
            st, vg, vops, inv_dx, inv_dy, tstr=240.0, hydrostatic=False,
            helmholtz_solver=solve_helmholtz_direct_periodic,
        )
        st_ref = ref_tstpdyn(st_ref, vg, vops, inv_dx, inv_dy, hydrostatic=False)

    assert np.all(np.isfinite(st.w))
    assert np.all(np.isfinite(st.t))
    assert np.max(st.w[:, 0, ni // 2]) > 0.0
    np.testing.assert_allclose(st.t[:, 0, :], st.t[:, 0, ::-1], atol=1e-12)
    np.testing.assert_allclose(st.w[:, 0, :], st.w[:, 0, ::-1], atol=1e-12)

    rep = evaluate_stage(
        StageName.BAC.value,
        {"u": st.u, "v": st.v, "w": st.w, "t": st.t, "zd": st.zd, "s": st.s, "q": st.q},
        {
            "u": st_ref.u, "v": st_ref.v, "w": st_ref.w, "t": st_ref.t,
            "zd": st_ref.zd, "s": st_ref.s, "q": st_ref.q,
        },
    )
    assert rep.passed, f"5-step warm-bubble BAC gate failed: {rep}"
