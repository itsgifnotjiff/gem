"""Phase 3 3D Helmholtz solver (SOL) tests gated through gem_val.

Imports gem_mojo.solver directly: package-level registration happens in Step 2
after the parallel Phase 3-5 merge.
"""

from __future__ import annotations

import numpy as np
import pytest

from gem_mojo.solver import (
    helmholtz_relative_residual,
    jacobi_preconditioner,
    matvec_p,
    solve_helmholtz_direct,
    solve_helmholtz_fgmres,
    thomas_batch_y,
)
from gem_val import StageName, ToleranceSpec, evaluate_stage
from gem_val.canonical.fislp_step import (
    apply_helmholtz_operator_periodic,
    solve_helmholtz_direct_periodic,
)
from gem_val.canonical.grid_spec import (
    build_vertical_grid_fislp,
    build_vertical_operators_fislp,
)

SOL_TIGHT = ToleranceSpec(1e-12, 1e-11, 1e-5, 1e-4)
SOL_FGMRES = ToleranceSpec(1e-10, 1e-9, 1e-5, 1e-4)


def _operators(nk: int = 12, hydrostatic: bool = False):
    hyb = np.geomspace(1e-3, 0.995, nk)
    vg = build_vertical_grid_fislp(hyb, rcoef1=1.0, rcoef2=2.0)
    vops = build_vertical_operators_fislp(
        vg, dt=300.0, b_a=0.6, hydrostatic=hydrostatic
    )
    return vg, vops


def _grid(nk: int = 12, nj: int = 16, ni: int = 20):
    inv_dx = 1.0 / 25000.0
    inv_dy = 1.0 / 25000.0
    return nk, nj, ni, inv_dx, inv_dy


@pytest.mark.parametrize("hydrostatic", [True, False])
def test_matvec_p_matches_canonical_operator(hydrostatic: bool):
    nk, nj, ni, inv_dx, inv_dy = _grid()
    _, vops = _operators(nk=nk, hydrostatic=hydrostatic)
    rng = np.random.default_rng(2026)
    p = rng.normal(0.0, 1.0, (nk, nj, ni))

    ap = matvec_p(p, vops, inv_dx, inv_dy)
    ap_ref = apply_helmholtz_operator_periodic(p, vops, inv_dx, inv_dy)
    rep = evaluate_stage(
        StageName.SOL.value,
        {"matvec_p": ap},
        {"matvec_p": ap_ref},
        tolerance_override=SOL_TIGHT,
    )
    assert rep.passed, f"matvec_p parity failed: {rep}"


@pytest.mark.parametrize("hydrostatic", [True, False])
@pytest.mark.parametrize("method", ["fft", "thomas"])
def test_direct_solver_matches_canonical_and_residual(hydrostatic: bool, method: str):
    nk, nj, ni, inv_dx, inv_dy = _grid()
    _, vops = _operators(nk=nk, hydrostatic=hydrostatic)
    rng = np.random.default_rng(7)
    rhs = rng.normal(0.0, 1.0, (nk, nj, ni))

    p = solve_helmholtz_direct(rhs, vops, inv_dx, inv_dy, method=method)
    p_ref = solve_helmholtz_direct_periodic(rhs, vops, inv_dx, inv_dy)
    rep = evaluate_stage(
        StageName.SOL.value,
        {"lhs_sol": p},
        {"lhs_sol": p_ref},
        tolerance_override=SOL_TIGHT,
    )
    assert rep.passed, f"direct solver ({method}) parity failed: {rep}"

    rel = helmholtz_relative_residual(p, rhs, vops, inv_dx, inv_dy)
    assert rel < 1e-12, f"direct residual {rel:.3e} >= 1e-12"


@pytest.mark.parametrize("hydrostatic", [True, False])
def test_fgmres_residual_and_direct_parity(hydrostatic: bool):
    nk, nj, ni, inv_dx, inv_dy = _grid(nk=10, nj=12, ni=14)
    _, vops = _operators(nk=nk, hydrostatic=hydrostatic)
    rng = np.random.default_rng(11)
    rhs = rng.normal(0.0, 1.0, (nk, nj, ni))

    def matvec(p: np.ndarray) -> np.ndarray:
        return matvec_p(p, vops, inv_dx, inv_dy)

    precond = jacobi_preconditioner(vops, inv_dx, inv_dy)
    p = solve_helmholtz_fgmres(
        rhs,
        matvec=matvec,
        preconditioner=precond,
        tol=1e-12,
        restart=50,
        max_iter=600,
    )
    p_ref = solve_helmholtz_direct_periodic(rhs, vops, inv_dx, inv_dy)
    rel = helmholtz_relative_residual(p, rhs, vops, inv_dx, inv_dy)
    assert rel < 1e-10, f"FGMRES residual {rel:.3e} >= 1e-10"

    rep = evaluate_stage(
        StageName.SOL.value,
        {"lhs_sol": p},
        {"lhs_sol": p_ref},
        tolerance_override=SOL_FGMRES,
    )
    assert rep.passed, f"FGMRES vs direct parity failed: {rep}"


def test_fgmres_accepts_generic_matvec_callable():
    n = 24
    rng = np.random.default_rng(3)
    diag = np.linspace(2.0, 5.0, n)
    rhs = rng.normal(0.0, 1.0, (1, 1, n))

    def matvec(x: np.ndarray) -> np.ndarray:
        return diag.reshape(1, 1, n) * x

    sol = solve_helmholtz_fgmres(rhs, matvec=matvec, tol=1e-12, restart=24, max_iter=48)
    rel = float(np.linalg.norm(matvec(sol) - rhs) / np.linalg.norm(rhs))
    assert rel < 1e-12


def test_thomas_batch_y_noncyclic_and_cyclic():
    nk, nj, ni = 3, 8, 4
    rng = np.random.default_rng(99)
    a = rng.normal(0.1, 0.02, (nk, nj, ni))
    b = rng.normal(4.0, 0.1, (nk, nj, ni))
    c = rng.normal(0.1, 0.02, (nk, nj, ni))
    rhs = rng.normal(0.0, 1.0, (nk, nj, ni))

    a_nc = a.copy()
    c_nc = c.copy()
    a_nc[:, 0, :] = 0.0
    c_nc[:, -1, :] = 0.0
    sol = thomas_batch_y(rhs, a_nc, b, c_nc, cyclic=False)
    for k in range(nk):
        for i in range(ni):
            mat = np.diag(b[k, :, i])
            mat += np.diag(a_nc[k, 1:, i], k=-1)
            mat += np.diag(c_nc[k, :-1, i], k=1)
            x_ref = np.linalg.solve(mat, rhs[k, :, i])
            np.testing.assert_allclose(sol[k, :, i], x_ref, rtol=1e-12, atol=1e-12)

    sol_c = thomas_batch_y(rhs, a, b, c, cyclic=True)
    for k in range(nk):
        for i in range(ni):
            mat = np.diag(b[k, :, i])
            mat += np.diag(a[k, 1:, i], k=-1)
            mat += np.diag(c[k, :-1, i], k=1)
            mat[0, -1] = a[k, 0, i]
            mat[-1, 0] = c[k, -1, i]
            x_ref = np.linalg.solve(mat, rhs[k, :, i])
            np.testing.assert_allclose(sol_c[k, :, i], x_ref, rtol=1e-12, atol=1e-12)
