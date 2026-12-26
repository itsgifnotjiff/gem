"""Phase 1 Mojo kernel parity tests gated through validation/gem_val (< 1e-13 L2)."""

import numpy as np
import pytest

import gem_mojo as gm
from gem_val import StageName, evaluate_stage
from gem_val.canonical import grid_spec as ref_spec


def test_mojo_horizontal_metrics_parity():
    hm_mojo = gm.build_horizontal_metrics(
        ni=48, nj=32, dx_deg=0.5, dy_deg=0.5, x0_deg=-12.0, y0_deg=-8.0
    )
    hm_ref = ref_spec.build_horizontal_metrics(
        ni=48, nj=32, dx_deg=0.5, dy_deg=0.5, x0_deg=-12.0, y0_deg=-8.0
    )

    cand = {
        "x": hm_mojo.x, "xu": hm_mojo.xu, "y": hm_mojo.y, "yv": hm_mojo.yv,
        "cy": hm_mojo.cy, "cyv": hm_mojo.cyv,
        "inv_dx_m": hm_mojo.inv_dx_m, "inv_dy_m": hm_mojo.inv_dy_m,
        "tyoa": hm_mojo.tyoa, "tyoav": hm_mojo.tyoav,
        "fcor_u": hm_mojo.fcor_u, "fcor_v": hm_mojo.fcor_v, "area": hm_mojo.area,
    }
    ref = {
        "x": hm_ref.x, "xu": hm_ref.xu, "y": hm_ref.y, "yv": hm_ref.yv,
        "cy": hm_ref.cy, "cyv": hm_ref.cyv,
        "inv_dx_m": hm_ref.inv_dx_m, "inv_dy_m": hm_ref.inv_dy_m,
        "tyoa": hm_ref.tyoa, "tyoav": hm_ref.tyoav,
        "fcor_u": hm_ref.fcor_u, "fcor_v": hm_ref.fcor_v, "area": hm_ref.area,
    }
    rep = evaluate_stage(StageName.GRID.value, cand, ref)
    assert rep.passed, f"Horizontal metrics parity failed: {rep}"


def test_mojo_vertical_grid_and_operators_parity():
    hyb = np.geomspace(1e-3, 0.995, 40)
    vg_mojo = gm.build_vertical_grid_fislp(hyb, rcoef1=1.0, rcoef2=2.5)
    vg_ref = ref_spec.build_vertical_grid_fislp(hyb, rcoef1=1.0, rcoef2=2.5)

    fields = (
        "a_m", "b_m", "a_t", "b_t", "z_m", "z_t", "z_x",
        "dz_m", "dz_t", "idz_m", "idz_t", "dbdz_m", "dbdz_t",
        "wp_m", "wm_m", "wp_t", "wm_t", "wp_M", "wm_M",
        "wp_A", "wm_A", "wp_C", "wm_C", "wpstar", "wmstar", "bzz", "onezero",
    )
    cand = {f: getattr(vg_mojo, f) for f in fields}
    ref = {f: getattr(vg_ref, f) for f in fields}
    rep = evaluate_stage(StageName.GRID.value, cand, ref)
    assert rep.passed, f"Vertical grid parity failed: {rep}"

    for hydro in (True, False):
        vo_mojo = gm.build_vertical_operators_fislp(vg_mojo, dt=300.0, b_a=0.6, hydrostatic=hydro)
        recon = vo_mojo.left_evec @ vo_mojo.lz_matrix @ vo_mojo.right_evec
        np.testing.assert_allclose(recon, np.diag(vo_mojo.eigenvalues), rtol=1e-11, atol=1e-11)


@pytest.mark.parametrize("hydrostatic", [True, False])
def test_mojo_diag_fip_and_mu_parity(hydrostatic: bool):
    hyb = np.geomspace(1e-3, 0.995, 30)
    vg_mojo = gm.build_vertical_grid_fislp(hyb, rcoef1=1.0, rcoef2=2.0)
    vg_ref = ref_spec.build_vertical_grid_fislp(hyb, rcoef1=1.0, rcoef2=2.0)

    rng = np.random.default_rng(2026)
    nk, nj, ni = vg_mojo.nk, 24, 32
    s = rng.normal(0.0, 0.02, (nj, ni))
    sl = np.zeros((nj, ni), dtype=np.float64)
    t = 240.0 + rng.normal(0.0, 15.0, (nk, nj, ni))
    q = rng.normal(0.0, 1e-3, (nk + 1, nj, ni))
    fis0 = rng.uniform(0.0, 20000.0, (nj, ni))

    fip_mojo = gm.diag_fip(vg_mojo, s, sl, t, q, fis0, tstr=240.0, hydrostatic=hydrostatic)
    fip_ref = ref_spec.diag_fip_fislp(vg_ref, s, sl, t, q, fis0, tstr=240.0, hydrostatic=hydrostatic)

    cand = {"diag_fip": fip_mojo}
    ref = {"diag_fip": fip_ref}
    if not hydrostatic:
        cand["diag_mu"] = gm.diag_mu(vg_mojo, q, s, sl)
        ref["diag_mu"] = ref_spec.diag_mu_fislp(vg_ref, q, s, sl)

    rep = evaluate_stage(StageName.RHS.value, cand, ref)
    assert rep.passed, f"Diagnostics parity failed (hydro={hydrostatic}): {rep}"
