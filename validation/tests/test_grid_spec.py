"""Tests for the executable float64 FISL-P grid, vertical operators, and diagnostics."""

import numpy as np
import pytest

from gem_val.canonical import (
    build_horizontal_metrics,
    build_vertical_grid_fislp,
    build_vertical_operators_fislp,
    diag_fip_fislp,
    diag_mu_fislp,
)


def test_horizontal_metrics_positive_and_consistent():
    hm = build_horizontal_metrics(ni=32, nj=16, dx_deg=1.0, dy_deg=1.0, x0_deg=-16.0, y0_deg=-8.0)
    assert hm.area.shape == (16, 32)
    assert np.all(hm.area > 0.0)
    assert np.all(hm.inv_dx_m > 0.0)
    assert np.all(hm.inv_dy_m > 0.0)
    # Coriolis flips sign across equator
    assert hm.fcor_u[0, 0] < 0.0
    assert hm.fcor_u[-1, 0] > 0.0


def test_vertical_grid_weights_partition_of_unity():
    hyb = np.geomspace(1e-3, 0.995, 25)
    vg = build_vertical_grid_fislp(hyb, rcoef1=1.0, rcoef2=2.0)
    assert np.all(vg.dz_m > 0.0)
    assert np.all(vg.dz_t > 0.0)
    np.testing.assert_allclose(vg.wp_m + vg.wm_m, 1.0, rtol=0, atol=1e-14)
    np.testing.assert_allclose(vg.wp_t + vg.wm_t, 1.0, rtol=0, atol=1e-14)
    np.testing.assert_allclose(vg.wp_M + vg.wm_M, 1.0, rtol=0, atol=1e-14)
    np.testing.assert_allclose(vg.wpstar + vg.wmstar, 1.0, rtol=0, atol=1e-14)


def test_vertical_operators_eigendecomposition_exact():
    hyb = np.geomspace(1e-3, 0.995, 20)
    vg = build_vertical_grid_fislp(hyb, rcoef1=1.0, rcoef2=1.5)
    for hydro in (True, False):
        vops = build_vertical_operators_fislp(vg, dt=300.0, b_a=0.6, hydrostatic=hydro)
        recon = vops.left_evec @ vops.lz_matrix @ vops.right_evec
        np.testing.assert_allclose(recon, np.diag(vops.eigenvalues), rtol=1e-11, atol=1e-11)
        # All Helmholtz vertical eigenvalues must be negative for elliptic stability
        assert np.all(vops.eigenvalues < 0.0)


def test_diag_fip_and_mu_isothermal_rest_state():
    hyb = np.geomspace(1e-3, 0.995, 15)
    vg = build_vertical_grid_fislp(hyb)
    nj, ni, nk = 8, 10, vg.nk
    s = np.zeros((nj, ni), dtype=np.float64)
    sl = np.zeros((nj, ni), dtype=np.float64)
    fis0 = np.zeros((nj, ni), dtype=np.float64)
    t = np.full((nk, nj, ni), 240.0, dtype=np.float64)
    q = np.zeros((nk + 1, nj, ni), dtype=np.float64)

    fip_h = diag_fip_fislp(vg, s, sl, t, q, fis0, tstr=240.0, hydrostatic=True)
    fip_nh = diag_fip_fislp(vg, s, sl, t, q, fis0, tstr=240.0, hydrostatic=False)
    mu = diag_mu_fislp(vg, q, s, sl)

    np.testing.assert_allclose(fip_h, 0.0, atol=1e-13)
    np.testing.assert_allclose(fip_nh, 0.0, atol=1e-13)
    np.testing.assert_allclose(mu, 0.0, atol=1e-14)
