"""Stage 3 GPU vs. CPU Mojo parity tests (skips cleanly when no compatible GPU is active)."""

from __future__ import annotations

import numpy as np
import pytest

from gem_mojo._mojo import get_kernels
from gem_mojo.diffusion import apply_horizontal_diffusion, cartesian_geom, diffusion_params_from_lnr
from gem_mojo.fislh import matvec_hlt_15pt
from gem_mojo.fislp import FISLPState, fislp_bac, fislp_pre, fislp_rhs
from gem_mojo.gpu import (
    gpu_available,
    gpu_diag_fip,
    gpu_diag_mu,
    gpu_fislp_bac,
    gpu_fislp_pre,
    gpu_fislp_rhs,
    gpu_hzd_del2n,
    gpu_matvec_hlt_15pt,
    gpu_matvec_p,
    gpu_tricubic_batched_3d,
)
from gem_mojo.grid import build_vertical_grid_fislp, build_vertical_operators_fislp, diag_fip, diag_mu
from gem_mojo.solver import matvec_p
from gem_val.gates import evaluate_stage
from gem_val.schema import StageName


def test_gpu_available_returns_bool() -> None:
    assert isinstance(gpu_available(), bool)


def test_gpu_api_exports_all_nine_kernels() -> None:
    for fn in (
        gpu_diag_fip,
        gpu_diag_mu,
        gpu_tricubic_batched_3d,
        gpu_matvec_p,
        gpu_matvec_hlt_15pt,
        gpu_hzd_del2n,
        gpu_fislp_rhs,
        gpu_fislp_pre,
        gpu_fislp_bac,
    ):
        assert callable(fn)


@pytest.mark.skipif(not gpu_available(), reason="No compatible MAX GPU accelerator active")
@pytest.mark.parametrize("hydrostatic", [True, False])
def test_gpu_diag_fip_matches_cpu_mojo(hydrostatic: bool) -> None:
    rng = np.random.default_rng(11)
    nk, nj, ni = 20, 16, 32
    vg = build_vertical_grid_fislp(np.geomspace(1e-2, 0.99, nk))
    s = rng.normal(0.0, 1e-3, (nj, ni))
    sl = np.zeros_like(s)
    t = 240.0 + rng.normal(0.0, 5.0, (nk, nj, ni))
    q = rng.normal(0.0, 1e-4, (nk + 1, nj, ni))
    fis0 = rng.uniform(0.0, 5000.0, (nj, ni))

    ref = diag_fip(vg, s, sl, t, q, fis0, tstr=240.0, hydrostatic=hydrostatic)
    cand = gpu_diag_fip(vg, s, sl, t, q, fis0, tstr=240.0, hydrostatic=hydrostatic)
    rep = evaluate_stage(StageName.GRID.value, {"fip": cand}, {"fip": ref})
    assert rep.passed, f"GPU diag_fip parity failed: {rep}"


@pytest.mark.skipif(not gpu_available(), reason="No compatible MAX GPU accelerator active")
def test_gpu_tricubic_batched_matches_cpu_mojo() -> None:
    rng = np.random.default_rng(22)
    n_fields, nk, nj, ni = 8, 16, 16, 32
    nj_ext, ni_ext = nj + 6, ni + 6
    src = rng.normal(0.0, 1.0, (n_fields, nk, nj_ext, ni_ext))
    px = rng.uniform(1.5, ni_ext - 3.5, (nk, nj, ni))
    py = rng.uniform(1.5, nj_ext - 3.5, (nk, nj, ni))
    pz = rng.uniform(0.2, nk - 1.2, (nk, nj, ni))
    z_lev = np.cumsum(np.linspace(0.5, 1.5, nk))

    ref = np.empty((n_fields, nk, nj, ni), dtype=np.float64)
    get_kernels().tricubic_batched_3d(ref, src, px, py, pz, z_lev, (n_fields, nk, nj, ni, nj_ext, ni_ext))
    cand = gpu_tricubic_batched_3d(src, px, py, pz, z_lev)
    rep = evaluate_stage(StageName.ADZ.value, {"out": cand}, {"out": ref})
    assert rep.passed, f"GPU tricubic_batched_3d parity failed: {rep}"


@pytest.mark.skipif(not gpu_available(), reason="No compatible MAX GPU accelerator active")
def test_gpu_matvec_p_and_hlt_match_cpu_mojo() -> None:
    rng = np.random.default_rng(33)
    nk, nj, ni = 16, 16, 32
    vg = build_vertical_grid_fislp(np.geomspace(1e-2, 0.99, nk))
    vops = build_vertical_operators_fislp(vg, dt=10.0, b_a=0.6, hydrostatic=False)
    p = rng.normal(0.0, 1.0, (nk, nj, ni))

    ref_p = matvec_p(p, vops, 1e-3, 1e-3)
    cand_p = gpu_matvec_p(p, vops, 1e-3, 1e-3)
    rep_p = evaluate_stage(StageName.SOL.value, {"ap": cand_p}, {"ap": ref_p})
    assert rep_p.passed, f"GPU matvec_p parity failed: {rep_p}"

    stencil = rng.normal(0.0, 0.1, (nk, nj, ni, 15))
    ref_h = matvec_hlt_15pt(p, stencil)
    cand_h = gpu_matvec_hlt_15pt(p, stencil)
    rep_h = evaluate_stage(StageName.SOL.value, {"prod": cand_h}, {"prod": ref_h})
    assert rep_h.passed, f"GPU matvec_hlt_15pt parity failed: {rep_h}"


@pytest.mark.skipif(not gpu_available(), reason="No compatible MAX GPU accelerator active")
def test_gpu_diag_mu_and_hzd_match_cpu_mojo() -> None:
    rng = np.random.default_rng(44)
    nk, nj, ni = 20, 16, 32
    vg = build_vertical_grid_fislp(np.geomspace(1e-2, 0.99, nk))
    s = rng.normal(0.0, 1e-3, (nj, ni))
    sl = rng.normal(0.0, 1e-4, (nj, ni))
    q = rng.normal(0.0, 1e-4, (nk + 1, nj, ni))

    ref_mu = diag_mu(vg, q, s, sl)
    cand_mu = gpu_diag_mu(vg, q, s, sl)
    rep_mu = evaluate_stage(StageName.GRID.value, {"mu": cand_mu}, {"mu": ref_mu})
    assert rep_mu.passed, f"GPU diag_mu parity failed: {rep_mu}"

    field = rng.normal(0.0, 1.0, (nk, nj, ni))
    geom = cartesian_geom(nj, 1000.0, 1000.0)
    coef, niter = diffusion_params_from_lnr(lnr=0.1, pwr=4, dx=1000.0, dy=1000.0)
    ref_hzd = apply_horizontal_diffusion(field, pwr=4, coef=coef, niter=niter, geom=geom)
    cand_hzd = gpu_hzd_del2n(field, geom, np.full(nk, coef), pwr=4, niter=niter)
    rep_hzd = evaluate_stage(StageName.HZD.value, {"field": cand_hzd}, {"field": ref_hzd})
    assert rep_hzd.passed, f"GPU hzd_del2n parity failed: {rep_hzd}"


@pytest.mark.skipif(not gpu_available(), reason="No compatible MAX GPU accelerator active")
@pytest.mark.parametrize("hydrostatic", [True, False])
def test_gpu_fislp_rhs_matches_cpu_mojo(hydrostatic: bool) -> None:
    rng = np.random.default_rng(55)
    nk, nj, ni = 16, 16, 32
    vg = build_vertical_grid_fislp(np.geomspace(1e-2, 0.99, nk))
    vops = build_vertical_operators_fislp(vg, dt=10.0, b_a=0.6, hydrostatic=hydrostatic)
    st = FISLPState(
        u=rng.normal(0.0, 5.0, (nk, nj, ni)),
        v=rng.normal(0.0, 5.0, (nk, nj, ni)),
        w=rng.normal(0.0, 0.2, (nk, nj, ni)),
        t=250.0 + rng.normal(0.0, 3.0, (nk, nj, ni)),
        zd=rng.normal(0.0, 1e-4, (nk, nj, ni)),
        s=rng.normal(0.0, 1e-3, (nj, ni)),
        sl=rng.normal(0.0, 1e-4, (nj, ni)),
        q=rng.normal(0.0, 1e-4, (nk + 1, nj, ni)),
        fis0=rng.uniform(0.0, 2000.0, (nj, ni)),
    )
    ref = fislp_rhs(st, vg, vops, 1e-3, 1e-3, tstr=240.0, hydrostatic=hydrostatic)
    cand = gpu_fislp_rhs(st, vg, vops, 1e-3, 1e-3, tstr=240.0, hydrostatic=hydrostatic)
    rep = evaluate_stage(StageName.RHS.value, cand, ref)
    assert rep.passed, f"GPU fislp_rhs parity failed: {rep}"

    ref_pre = fislp_pre(ref, st.fis0, vg, vops, 1e-3, 1e-3, tstr=240.0)
    cand_pre = gpu_fislp_pre(ref, st.fis0, vg, vops, 1e-3, 1e-3, tstr=240.0)
    rep_pre = evaluate_stage(StageName.PRE.value, cand_pre, ref_pre)
    assert rep_pre.passed, f"GPU fislp_pre parity failed: {rep_pre}"

    lhs_p = rng.normal(0.0, 10.0, (nk, nj, ni))
    nl_zero = {k: np.zeros((nk, nj, ni), dtype=np.float64) for k in ("nu", "nv", "nt", "nw", "nf")}
    ref_bac = fislp_bac(lhs_p, ref_pre, nl_zero, st.sl, st.fis0, vg, vops, 1e-3, 1e-3, tstr=240.0, hydrostatic=hydrostatic)
    cand_bac = gpu_fislp_bac(lhs_p, ref_pre, nl_zero, st.sl, st.fis0, vg, vops, 1e-3, 1e-3, tstr=240.0, hydrostatic=hydrostatic)
    rep_bac = evaluate_stage(
        StageName.BAC.value,
        {"u": cand_bac.u, "v": cand_bac.v, "w": cand_bac.w, "t": cand_bac.t, "zd": cand_bac.zd, "s": cand_bac.s, "q": cand_bac.q},
        {"u": ref_bac.u, "v": ref_bac.v, "w": ref_bac.w, "t": ref_bac.t, "zd": ref_bac.zd, "s": ref_bac.s, "q": ref_bac.q},
    )
    assert rep_bac.passed, f"GPU fislp_bac parity failed: {rep_bac}"
