"""Verification tests for the executable pure-NumPy float64 FISL-P reference stepper."""

import numpy as np

from gem_val.canonical import (
    FISLPState,
    apply_helmholtz_operator_periodic,
    build_vertical_grid_fislp,
    build_vertical_operators_fislp,
    fislp_tstpdyn,
    solve_helmholtz_direct_periodic,
)


def _make_rest_state(nk: int = 12, nj: int = 4, ni: int = 16, tstr: float = 240.0) -> FISLPState:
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


def test_helmholtz_direct_solver_exact_inverse():
    hyb = np.geomspace(1e-2, 0.99, 12)
    vg = build_vertical_grid_fislp(hyb)
    vops = build_vertical_operators_fislp(vg, dt=10.0, b_a=0.6, hydrostatic=False)
    rng = np.random.default_rng(42)
    rhs = rng.normal(0.0, 1.0, (vg.nk, 6, 8))

    inv_dx = 1.0 / 100.0
    inv_dy = 1.0 / 100.0
    p = solve_helmholtz_direct_periodic(rhs, vops, inv_dx, inv_dy)
    res = apply_helmholtz_operator_periodic(p, vops, inv_dx, inv_dy) - rhs
    rel_err = np.linalg.norm(res) / np.linalg.norm(rhs)
    assert rel_err < 1e-12


def test_fislp_rest_state_exact_invariance():
    hyb = np.geomspace(1e-2, 0.99, 12)
    vg = build_vertical_grid_fislp(hyb)
    for hydro in (True, False):
        vops = build_vertical_operators_fislp(vg, dt=10.0, b_a=0.6, hydrostatic=hydro)
        st = _make_rest_state(nk=vg.nk, nj=4, ni=16, tstr=240.0)
        for _ in range(3):
            st = fislp_tstpdyn(st, vg, vops, inv_dx=1e-3, inv_dy=1e-3, tstr=240.0, hydrostatic=hydro)
        np.testing.assert_allclose(st.u, 0.0, atol=1e-13)
        np.testing.assert_allclose(st.v, 0.0, atol=1e-13)
        np.testing.assert_allclose(st.w, 0.0, atol=1e-13)
        np.testing.assert_allclose(st.t, 240.0, atol=1e-12)
        np.testing.assert_allclose(st.s, 0.0, atol=1e-13)
        np.testing.assert_allclose(st.q, 0.0, atol=1e-13)


def test_fislp_warm_bubble_buoyant_ascent_and_symmetry():
    hyb = np.geomspace(5e-2, 0.98, 16)
    vg = build_vertical_grid_fislp(hyb)
    vops = build_vertical_operators_fislp(vg, dt=2.0, b_a=0.6, hydrostatic=False)

    nk, nj, ni = vg.nk, 1, 21
    st = _make_rest_state(nk=nk, nj=nj, ni=ni, tstr=240.0)
    x = np.arange(ni, dtype=np.float64) - 0.5 * (ni - 1)
    k_idx = np.arange(nk, dtype=np.float64) - (nk * 0.65)
    kk, xx = np.meshgrid(k_idx, x, indexing="ij")
    st.t[:, 0, :] += 1.0 * np.exp(-((xx / 3.0) ** 2 + (kk / 2.5) ** 2))

    for _ in range(5):
        st = fislp_tstpdyn(st, vg, vops, inv_dx=1.0 / 500.0, inv_dy=1.0 / 500.0, tstr=240.0, hydrostatic=False)

    assert np.all(np.isfinite(st.w))
    assert np.all(np.isfinite(st.t))
    # Warm bubble must induce upward vertical motion at center
    assert np.max(st.w[:, 0, ni // 2]) > 0.0
    # Left-right symmetry preserved to machine precision
    np.testing.assert_allclose(st.t[:, 0, :], st.t[:, 0, ::-1], atol=1e-12)
    np.testing.assert_allclose(st.w[:, 0, :], st.w[:, 0, ::-1], atol=1e-12)
