"""Phase 6.1–6.2 FISL-H metrics, 15-point matvec_hlt, and RHS rest-state tests.

Imports gem_mojo.fislh directly: package-level registration happens in Batch 2
Step 2 after the parallel merge.
"""

from __future__ import annotations

import numpy as np

from gem_mojo.fislh import (
    build_fislh_vertical_grid,
    compute_fislh_metrics,
    fislh_rhs,
    isothermal_rest_state,
    matvec_hlt_15pt,
    pack_helmholtz_stencil15,
)
from gem_mojo.solver import (
    jacobi_preconditioner,
    matvec_p,
    solve_helmholtz_fgmres,
)
from gem_val import StageName, ToleranceSpec, evaluate_stage

SOL_TIGHT = ToleranceSpec(1e-13, 1e-12, 1e-5, 1e-4)
RHS_TIGHT = ToleranceSpec(1e-13, 1e-12, 1e-5, 1e-4)
SOL_FGMRES = ToleranceSpec(1e-10, 1e-9, 1e-5, 1e-4)


def _z_m_levels(nk: int = 12, ztop: float = 22000.0, zbot: float = 400.0) -> np.ndarray:
    return np.linspace(ztop, zbot, nk, dtype=np.float64)


def _schar_mountain(
    nj: int,
    ni: int,
    dx: float,
    dy: float,
    h0: float = 250.0,
    a: float = 5000.0,
    lam: float = 4000.0,
) -> np.ndarray:
    x = (np.arange(ni, dtype=np.float64) - 0.5 * (ni - 1)) * dx
    y = (np.arange(nj, dtype=np.float64) - 0.5 * (nj - 1)) * dy
    xx, yy = np.meshgrid(x, y)
    r2 = (xx / a) ** 2 + (yy / a) ** 2
    return h0 * np.exp(-r2) * np.cos(np.pi * xx / lam) ** 2


def test_flat_terrain_metrics_limit():
    nk, nj, ni = 10, 8, 12
    dx = dy = 2000.0
    inv_dx = 1.0 / dx
    inv_dy = 1.0 / dy
    h_s = np.zeros((nj, ni), dtype=np.float64)
    vg = build_fislh_vertical_grid(_z_m_levels(nk), h_s)
    met = compute_fislh_metrics(vg, inv_dx, inv_dy)

    np.testing.assert_allclose(met.mc_Jx, 0.0, atol=1e-14)
    np.testing.assert_allclose(met.mc_Jy, 0.0, atol=1e-14)
    np.testing.assert_allclose(met.mc_Ix, 0.0, atol=1e-14)
    np.testing.assert_allclose(met.mc_Iy, 0.0, atol=1e-14)
    np.testing.assert_allclose(met.mc_Iz, 0.0, atol=1e-13)
    np.testing.assert_allclose(met.Jz, 1.0, atol=1e-13)
    np.testing.assert_allclose(met.mc_logJz, 0.0, atol=1e-13)

    dz = vg.zmom[1 : nk + 1] - vg.zmom[2 : nk + 2]
    np.testing.assert_allclose(met.mc_iJz, 1.0 / dz, rtol=0.0, atol=1e-14)


def test_schar_mountain_metrics_positive_jz_and_fd_jacobian():
    nk, nj, ni = 12, 16, 20
    dx = dy = 1000.0
    inv_dx = 1.0 / dx
    inv_dy = 1.0 / dy
    h_s = _schar_mountain(nj, ni, dx, dy)
    vg = build_fislh_vertical_grid(_z_m_levels(nk), h_s, rcoef1=1.0, rcoef2=2.0)
    met = compute_fislh_metrics(vg, inv_dx, inv_dy)

    assert np.all(met.Jz > 0.0)
    assert np.all(vg.zmom[:-1] > vg.zmom[1:])
    assert float(np.max(h_s)) > 50.0
    assert float(np.max(np.abs(met.mc_Jx))) > 1e-6

    zm = vg.zmom[1 : nk + 1]
    jx_fd = (np.roll(zm, -1, axis=-1) - zm) * inv_dx
    jy_fd = (np.roll(zm, -1, axis=-2) - zm) * inv_dy
    dz = vg.zmom[1 : nk + 1] - vg.zmom[2 : nk + 2]
    np.testing.assert_allclose(met.mc_Jx, jx_fd, rtol=0.0, atol=1e-14)
    np.testing.assert_allclose(met.mc_Jy, jy_fd, rtol=0.0, atol=1e-14)
    np.testing.assert_allclose(met.mc_iJz, 1.0 / dz, rtol=0.0, atol=1e-14)
    np.testing.assert_allclose(met.Jz, dz / (vg.z_m[1 : nk + 1] - vg.z_m[2 : nk + 2])[:, None, None], atol=1e-13)


def _lz_tridiag(nk: int, inv_dz: float = 1.0 / 800.0) -> np.ndarray:
    """Well-conditioned vertical Helmholtz block (no BLAS inverse)."""
    lz = np.zeros((nk, nk), dtype=np.float64)
    d2 = inv_dz * inv_dz
    for k in range(nk):
        lz[k, k] = -2.0 * d2 - 1.0e-4
        if k > 0:
            lz[k, k - 1] = d2
        if k < nk - 1:
            lz[k, k + 1] = d2
    return lz


def test_matvec_hlt_matches_matvec_p_when_cross_terms_vanish():
    nk, nj, ni = 10, 12, 14
    inv_dx = 1.0 / 25000.0
    inv_dy = 1.0 / 25000.0
    lz = _lz_tridiag(nk)
    rng = np.random.default_rng(2026)
    vec = rng.normal(0.0, 1.0, (nk, nj, ni))
    stencil = pack_helmholtz_stencil15(lz, inv_dx, inv_dy, nj, ni)
    assert np.max(np.abs(stencil[..., 5:9])) == 0.0
    assert np.max(np.abs(stencil[..., 11:15])) == 0.0

    ap15 = matvec_hlt_15pt(vec, stencil)
    ap7 = matvec_p(vec, lz, inv_dx, inv_dy)
    np.testing.assert_allclose(ap15, ap7, rtol=0.0, atol=1e-13)
    rep = evaluate_stage(
        StageName.SOL.value,
        {"matvec_hlt": ap15},
        {"matvec_hlt": ap7},
        tolerance_override=SOL_TIGHT,
    )
    assert rep.passed, f"15-pt vs 7-pt matvec parity failed: {rep}"


def test_matvec_hlt_plugs_into_fgmres():
    nk, nj, ni = 8, 10, 12
    inv_dx = 1.0 / 25000.0
    inv_dy = 1.0 / 25000.0
    lz = _lz_tridiag(nk)
    stencil = pack_helmholtz_stencil15(lz, inv_dx, inv_dy, nj, ni)
    rng = np.random.default_rng(11)
    rhs = rng.normal(0.0, 1.0, (nk, nj, ni))

    def matvec(p: np.ndarray) -> np.ndarray:
        return matvec_hlt_15pt(p, stencil)

    precond = jacobi_preconditioner(lz, inv_dx, inv_dy)
    sol = solve_helmholtz_fgmres(
        rhs,
        matvec=matvec,
        preconditioner=precond,
        tol=1e-12,
        restart=40,
        max_iter=500,
    )
    rel = float(np.linalg.norm(matvec(sol) - rhs) / np.linalg.norm(rhs))
    assert rel < 1e-10, f"FGMRES residual {rel:.3e} >= 1e-10"
    ap = matvec_p(sol, lz, inv_dx, inv_dy)
    rep = evaluate_stage(
        StageName.SOL.value,
        {"lhs_sol": ap},
        {"lhs_sol": rhs},
        tolerance_override=SOL_FGMRES,
    )
    assert rep.passed, f"FGMRES 15-pt residual gate failed: {rep}"


def test_fislh_rhs_isothermal_rest_state_is_zero():
    nk, nj, ni = 10, 8, 10
    inv_dx = inv_dy = 1.0 / 5000.0
    h_s = np.zeros((nj, ni), dtype=np.float64)
    vg = build_fislh_vertical_grid(_z_m_levels(nk), h_s)
    met = compute_fislh_metrics(vg, inv_dx, inv_dy)
    st = isothermal_rest_state(vg, tstr=240.0)
    rhs = fislh_rhs(st, vg, met, inv_dx, inv_dy, dt=300.0, b_a=0.6, tstr=240.0, hydrostatic=False)
    zeros = {name: np.zeros_like(val) for name, val in rhs.items()}
    for name, val in rhs.items():
        max_abs = float(np.max(np.abs(val)))
        assert max_abs < 1e-13, f"rest-state {name} max abs {max_abs:.3e} >= 1e-13"
    rep = evaluate_stage(
        StageName.RHS.value,
        rhs,
        zeros,
        tolerance_override=RHS_TIGHT,
    )
    assert rep.passed, f"FISL-H rest-state RHS failed: {rep}"
