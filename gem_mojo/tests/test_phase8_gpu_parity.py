"""Stage 3 GPU vs. CPU Mojo parity tests (skips cleanly when no compatible GPU is active)."""

from __future__ import annotations

import numpy as np
import pytest

from gem_mojo._mojo import get_kernels
from gem_mojo.fislh import matvec_hlt_15pt
from gem_mojo.gpu import (
    gpu_available,
    gpu_diag_fip,
    gpu_matvec_hlt_15pt,
    gpu_matvec_p,
    gpu_tricubic_batched_3d,
)
from gem_mojo.grid import build_vertical_grid_fislp, build_vertical_operators_fislp, diag_fip
from gem_mojo.solver import matvec_p
from gem_val.gates import evaluate_stage
from gem_val.schema import StageName


def test_gpu_available_returns_bool() -> None:
    assert isinstance(gpu_available(), bool)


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
    rep = evaluate_stage(StageName.DIAG.value, {"fip": cand}, {"fip": ref})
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
