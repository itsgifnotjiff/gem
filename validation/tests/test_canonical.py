"""Tests for standalone canonical dynamical-core benchmark generators."""

import numpy as np

from gem_val.canonical import (
    make_dcmip_schar_mountain,
    make_dcmip_tracer_11,
    make_thermal_bubble,
    make_williamson_case1,
    make_williamson_case2,
)


def test_williamson_cases_shapes_and_bounds():
    c1 = make_williamson_case1(ni=48, nj=24)
    assert c1.fields["h"].shape == (1, 24, 48)
    assert np.min(c1.fields["h"]) >= 0.0
    assert np.max(c1.fields["h"]) <= 1000.0 + 1e-9

    c2 = make_williamson_case2(ni=48, nj=24)
    assert c2.fields["phi"].shape == (1, 24, 48)
    assert np.all(c2.fields["phi"] > 0.0)


def test_thermal_bubble_symmetry_and_positivity():
    bub = make_thermal_bubble(ni=41, nj=1, nk=30, theta0=303.15, dtheta_max=0.5)
    theta = bub.fields["theta"]
    assert theta.shape == (30, 1, 41)
    # Left-right symmetric around center column
    np.testing.assert_allclose(theta[:, 0, :], theta[:, 0, ::-1], atol=1e-13)
    assert np.min(theta) >= 303.15 - 1e-12
    assert np.max(theta) <= 303.65 + 1e-12


def test_schar_mountain_and_dcmip_tracer11():
    sch = make_dcmip_schar_mountain(ni=80, nj=1, nk=20)
    assert sch.fields["fis0"].shape == (1, 80)
    assert np.min(sch.fields["fis0"]) >= 0.0

    tr = make_dcmip_tracer_11(ni=48, nj=24, nk=12)
    q1, q2 = tr.fields["q1"], tr.fields["q2"]
    assert np.min(q1) >= 0.0
    # Verify exact nonlinear correlation q2 = 0.9 - 0.8 * q1^2
    np.testing.assert_allclose(q2, 0.9 - 0.8 * q1 * q1, atol=1e-14)
