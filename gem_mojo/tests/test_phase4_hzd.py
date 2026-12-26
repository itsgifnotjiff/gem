"""Phase 4.4 horizontal diffusion (HZD) and vertical sponge verification.

Analytical reference: a periodic Fourier mode is an eigenfunction of the
Cartesian 5-point Laplacian, so one nabla^(2n) application damps the mode by
(1 - c * k_disc^(2n)). Candidate fields are gated with
gem_val.evaluate_stage(StageName.HZD), including Lmass_rel < 1e-14
(candidate-vs-reference mass).
"""

from __future__ import annotations

import numpy as np

from gem_mojo.diffusion import (
    apply_horizontal_diffusion,
    apply_vertical_sponge,
    cartesian_geom,
    diffusion_params_from_lnr,
    spherical_geom_q,
)
from gem_val import StageName, evaluate_stage


def _fourier_mode(nk: int, nj: int, ni: int, mx: int, my: int) -> np.ndarray:
    jj, ii = np.meshgrid(
        np.arange(nj, dtype=np.float64),
        np.arange(ni, dtype=np.float64),
        indexing="ij",
    )
    mode2d = np.cos(2.0 * np.pi * mx * ii / ni) * np.cos(2.0 * np.pi * my * jj / nj)
    scale = 1.0 + 0.15 * np.arange(nk, dtype=np.float64)
    return scale[:, None, None] * mode2d[None, :, :]


def _discrete_laplacian_eigenvalue(
    ni: int, nj: int, mx: int, my: int, dx: float, dy: float
) -> float:
    """Eigenvalue of the periodic 5-point Laplacian for the (mx, my) cosine mode."""
    lam_x = 2.0 * (np.cos(2.0 * np.pi * mx / ni) - 1.0) / (dx * dx)
    lam_y = 2.0 * (np.cos(2.0 * np.pi * my / nj) - 1.0) / (dy * dy)
    return float(lam_x + lam_y)


def _del2n_mode_factor(coef: float, lam: float, pwr: int, niter: int) -> float:
    """Modal damping of one Hzd nabla^(2n) step: 1 - coef^(pwr/2) * |lam|^(pwr/2)."""
    n = int(pwr) // 2
    damp = 1.0 - (coef ** n) * (abs(lam) ** n)
    return float(damp ** int(niter))


def _hzd_gate(name: str, candidate: np.ndarray, reference: np.ndarray) -> None:
    rep = evaluate_stage(
        StageName.HZD.value,
        {name: np.ascontiguousarray(candidate, dtype=np.float64)},
        {name: np.ascontiguousarray(reference, dtype=np.float64)},
    )
    assert rep.passed, f"HZD gate failed for {name}: {rep}"
    for outcome in rep.outcomes:
        assert outcome.metrics.l2_rel < 1e-12
        assert outcome.metrics.lmass_rel < 1e-14


def test_hzd_fourier_del2_del4_del6_match_analytical_damping():
    nk, nj, ni = 6, 32, 32
    mx, my = 3, 2
    dx = dy = 1.0
    offset = 2.5
    amp = 0.8
    mode = _fourier_mode(nk, nj, ni, mx, my)
    field0 = offset + amp * mode
    lam = _discrete_laplacian_eigenvalue(ni, nj, mx, my, dx, dy)

    cases = (
        (2, 0.04, 1),
        (4, 0.02, 1),
        (6, 0.01, 1),
        (4, 0.015, 3),
    )
    cand: dict[str, np.ndarray] = {}
    ref: dict[str, np.ndarray] = {}
    for pwr, coef, niter in cases:
        got = apply_horizontal_diffusion(
            field0, pwr=pwr, coef=coef, niter=niter, dx=dx, dy=dy
        )
        factor = _del2n_mode_factor(coef, lam, pwr, niter)
        expected = offset + amp * factor * mode
        key = f"del{pwr}_niter{niter}"
        cand[key] = got
        ref[key] = expected
        _hzd_gate(key, got, expected)

    report = evaluate_stage(StageName.HZD.value, cand, ref)
    assert report.passed, f"Combined HZD Fourier gate failed: {report}"


def test_hzd_lnr_setup_matches_hzd_exp5p_set_and_damps_mode():
    nk, nj, ni = 4, 24, 28
    mx, my = 2, 3
    dx = dy = 1.0
    lnr = 0.04
    pwr = 4
    coef, niter = diffusion_params_from_lnr(lnr, pwr, dx, dy)
    assert niter >= 1
    assert coef > 0.0

    offset = 1.25
    mode = _fourier_mode(nk, nj, ni, mx, my)
    field0 = offset + mode
    lam = _discrete_laplacian_eigenvalue(ni, nj, mx, my, dx, dy)
    got = apply_horizontal_diffusion(field0, pwr=pwr, lnr=lnr, dx=dx, dy=dy)
    expected = offset + _del2n_mode_factor(coef, lam, pwr, niter) * mode
    _hzd_gate("del4_lnr", got, expected)

    # Playbook form (1 - c * k^(2n)) with c = coef^(pwr/2), k^(2n) = |lam|^(pwr/2)
    n = pwr // 2
    playbook = (1.0 - (coef ** n) * (abs(lam) ** n)) ** niter
    np.testing.assert_allclose(
        _del2n_mode_factor(coef, lam, pwr, niter), playbook, rtol=0.0, atol=0.0
    )


def test_hzd_constant_field_and_mean_mass_preserved():
    nk, nj, ni = 5, 16, 20
    field0 = np.full((nk, nj, ni), 3.75, dtype=np.float64)
    got = apply_horizontal_diffusion(field0, pwr=6, coef=0.03, niter=2, dx=1.0, dy=1.0)
    _hzd_gate("constant", got, field0)
    mass0 = float(np.sum(field0))
    mass1 = float(np.sum(got))
    rel = abs(mass1 - mass0) / abs(mass0)
    assert rel < 1e-14


def test_hzd_spherical_geom_constant_is_invariant():
    """Hzd_geom_q rows sum to zero, so a constant field has vanishing Laplacian."""
    nj, ni = 8, 12
    dx_deg = 8.0
    dy_deg = 8.0
    y0 = np.deg2rad(-32.0)
    hy = np.deg2rad(dy_deg)
    y = y0 + np.arange(nj, dtype=np.float64) * hy
    yv = y + 0.5 * hy
    geom = spherical_geom_q(y, yv, np.deg2rad(dx_deg))
    np.testing.assert_allclose(geom.sum(axis=1), 0.0, atol=1e-12)

    # Interior row j=3: independent hzd_exp_geom.F90 reconstruction (no wrap).
    j = 3
    dx = np.deg2rad(dx_deg)
    aaa = (np.sin(yv[j]) - np.sin(yv[j - 1])) / (np.cos(y[j]) ** 2)
    bbb = (np.sin(y[j]) - np.sin(y[j - 1])) / (np.cos(yv[j - 1]) ** 2)
    ccc = (np.sin(y[j + 1]) - np.sin(y[j])) / (np.cos(yv[j]) ** 2)
    ddd = 1.0 / (dx * (np.sin(yv[j]) - np.sin(yv[j - 1])))
    west = ddd * aaa / dx
    south = ddd * dx / bbb
    north = ddd * dx / ccc
    np.testing.assert_allclose(geom[j, 1], west, rtol=0.0, atol=1e-14)
    np.testing.assert_allclose(geom[j, 2], west, rtol=0.0, atol=1e-14)
    np.testing.assert_allclose(geom[j, 3], south, rtol=0.0, atol=1e-14)
    np.testing.assert_allclose(geom[j, 4], north, rtol=0.0, atol=1e-14)

    field0 = np.full((3, nj, ni), 1.5, dtype=np.float64)
    got = apply_horizontal_diffusion(
        field0, pwr=2, coef=0.05, niter=2, geom=geom
    )
    _hzd_gate("spherical_constant", got, field0)


def test_vertical_sponge_zero_effect_below_vspng_nk():
    nk, nj, ni = 10, 20, 24
    vspng_nk = 4
    mx, my = 2, 2
    dx = dy = 1.0
    offset = 1.8
    mode = _fourier_mode(nk, nj, ni, mx, my)
    field0 = offset + 0.6 * mode
    coef = np.array([0.05, 0.035, 0.02, 0.01], dtype=np.float64)
    niter = 2

    got = apply_vertical_sponge(
        field0, vspng_nk=vspng_nk, coef=coef, niter=niter, dx=dx, dy=dy
    )
    np.testing.assert_array_equal(got[vspng_nk:], field0[vspng_nk:])

    lam = _discrete_laplacian_eigenvalue(ni, nj, mx, my, dx, dy)
    expected = field0.copy()
    for k in range(vspng_nk):
        factor = (1.0 + coef[k] * lam) ** niter
        expected[k] = offset + 0.6 * factor * mode[k]

    _hzd_gate("vspng", got, expected)
    below = float(np.max(np.abs(got[vspng_nk:] - field0[vspng_nk:])))
    assert below == 0.0


def test_vertical_sponge_riley_zeros_top_and_leaves_interior():
    nk, nj, ni = 8, 12, 14
    vspng_nk = 3
    rng = np.random.default_rng(2026)
    field0 = rng.normal(0.0, 1.0, (nk, nj, ni)).astype(np.float64)
    got = apply_vertical_sponge(field0, vspng_nk=vspng_nk, riley=True)
    np.testing.assert_array_equal(got[vspng_nk:], field0[vspng_nk:])
    np.testing.assert_array_equal(got[0], np.zeros((nj, ni), dtype=np.float64))

    from gem_mojo.diffusion import riley_sponge_weights

    weights = riley_sponge_weights(vspng_nk)
    expected = field0.copy()
    expected[:vspng_nk] *= weights[:, None, None]
    _hzd_gate("vspng_riley", got, expected)


def test_cartesian_geom_matches_canonical_five_point_weights():
    geom = cartesian_geom(4, dx=2.0, dy=0.5)
    sx = 1.0 / 4.0
    sy = 1.0 / 0.25
    np.testing.assert_array_equal(geom[:, 1], np.full(4, sx))
    np.testing.assert_array_equal(geom[:, 2], np.full(4, sx))
    np.testing.assert_array_equal(geom[:, 3], np.full(4, sy))
    np.testing.assert_array_equal(geom[:, 4], np.full(4, sy))
    np.testing.assert_allclose(geom[:, 0], -2.0 * (sx + sy))
