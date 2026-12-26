"""Phase 4.5 / 5.2 dynstep + psadj verification gated through gem_val.

Imports sibling modules directly (Batch 2 Step 2 registers package exports).
Grid/operators come from the canonical NumPy oracle so the suite runs on
Windows hosts without the Mojo extension.
"""

from __future__ import annotations

import sys

import numpy as np

from gem_mojo.driver import DynStepConfig, dynstep, run_forecast
from gem_mojo.fislp import FISLPState
from gem_mojo.psadj import apply_psadj, compute_dry_air_mass, surface_pressure_from_s
from gem_mojo.solver import solve_helmholtz_direct
from gem_val import StageName, compute_conservation_metrics, evaluate_stage
from gem_val.canonical.grid_spec import (
    build_vertical_grid_fislp,
    build_vertical_operators_fislp,
)

PREF = 100000.0


def _gauss_jordan_inv(a: np.ndarray) -> np.ndarray:
    """BLAS-free inverse: Windows NumPy 2.5 LAPACK ``inv`` / ``solve`` hard-crash."""
    m = np.array(a, dtype=np.float64, copy=True)
    n = int(m.shape[0])
    inv = np.eye(n, dtype=np.float64)
    for i in range(n):
        piv = i + int(np.argmax(np.abs(m[i:, i])))
        if abs(m[piv, i]) < 1.0e-30:
            raise np.linalg.LinAlgError("Singular matrix in Gauss-Jordan inverse")
        if piv != i:
            m[[i, piv]] = m[[piv, i]]
            inv[[i, piv]] = inv[[piv, i]]
        scale = m[i, i]
        m[i] /= scale
        inv[i] /= scale
        for j in range(n):
            if j == i:
                continue
            fac = m[j, i]
            m[j] -= fac * m[i]
            inv[j] -= fac * inv[i]
    return inv


if sys.platform == "win32":
    np.linalg.inv = _gauss_jordan_inv  # type: ignore[assignment]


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


def _grid(nk: int, dt: float, hydrostatic: bool = False):
    hyb = np.geomspace(1.0e-2, 0.99, nk)
    vg = build_vertical_grid_fislp(hyb)
    vops = build_vertical_operators_fislp(
        vg, dt=dt, b_a=0.6, hydrostatic=hydrostatic
    )
    return vg, vops


def _independent_psadj(s: np.ndarray, target_mass: float, area_mask: np.ndarray) -> np.ndarray:
    """Reference additive pressure fixer used as the PSADJ stage oracle."""
    s64 = np.asarray(s, dtype=np.float64)
    w = np.asarray(area_mask, dtype=np.float64)
    ps = PREF * np.exp(s64)
    area = float(np.sum(w))
    mass = float(np.sum(w * ps))
    ps = ps + (float(target_mass) - mass) / area
    mass2 = float(np.sum(w * ps))
    ps = ps + (float(target_mass) - mass2) / area
    return np.log(ps / PREF)


def test_psadj_lam_dry_air_mass_conservation():
    rng = np.random.default_rng(2026)
    nj, ni = 8, 12
    s = rng.normal(0.0, 0.02, (nj, ni))
    area = np.ones((nj, ni), dtype=np.float64)
    area *= 1.0 + 0.05 * rng.random((nj, ni))
    target = compute_dry_air_mass(np.zeros_like(s), area, pref=PREF)
    mass_before = compute_dry_air_mass(s, area, pref=PREF)
    assert abs(mass_before - target) / target > 1.0e-6

    s_corr = apply_psadj(s, target, area, pref=PREF)
    mass_after = compute_dry_air_mass(s_corr, area, pref=PREF)
    rel = abs(mass_after - target) / abs(target)
    assert rel < 1.0e-14, f"LAM psadj relative mass error {rel:.3e}"

    s_ref = _independent_psadj(s, target, area)
    # PSADJ conserves area-weighted surface pressure, so gate pi_s (not log-s).
    rep = evaluate_stage(
        StageName.PSADJ.value,
        {"ps": surface_pressure_from_s(s_corr)},
        {"ps": surface_pressure_from_s(s_ref)},
        area_mask=area,
    )
    assert rep.passed, f"PSADJ LAM gate failed: {rep}"
    for outcome in rep.outcomes:
        assert outcome.metrics.lmass_rel < 1.0e-14

    cons = compute_conservation_metrics(
        ps_initial=surface_pressure_from_s(np.zeros_like(s)),
        ps_final=surface_pressure_from_s(s_corr),
        area_mask=area,
    )
    assert cons.dry_air_mass_rel_drift < 1.0e-14, (
        f"compute_conservation_metrics drift {cons.dry_air_mass_rel_drift:.3e}"
    )


def test_psadj_yinyang_masked_mass_conservation():
    rng = np.random.default_rng(7)
    nj, ni = 6, 10
    s = rng.normal(0.0, 0.015, (2, nj, ni))
    area = np.ones((2, nj, ni), dtype=np.float64)
    # Yin-Yang overlap: down-weight panel edges so they are not double-counted.
    area[:, :, :2] = 0.5
    area[:, :, -2:] = 0.5
    area[:, :1, :] *= 0.5
    area[:, -1:, :] *= 0.5
    s0 = np.zeros_like(s)
    target = compute_dry_air_mass(s0, area, pref=PREF)
    s_corr = apply_psadj(s, target, area, pref=PREF)
    mass_after = compute_dry_air_mass(s_corr, area, pref=PREF)
    rel = abs(mass_after - target) / abs(target)
    assert rel < 1.0e-14, f"Yin-Yang psadj relative mass error {rel:.3e}"

    s_ref = _independent_psadj(s, target, area)
    rep = evaluate_stage(
        StageName.PSADJ.value,
        {"ps": surface_pressure_from_s(s_corr)},
        {"ps": surface_pressure_from_s(s_ref)},
        area_mask=area,
    )
    assert rep.passed, f"PSADJ Yin-Yang gate failed: {rep}"

    cons = compute_conservation_metrics(
        ps_initial=surface_pressure_from_s(s0),
        ps_final=surface_pressure_from_s(s_corr),
        area_mask=area,
    )
    assert cons.dry_air_mass_rel_drift < 1.0e-14


def test_dynstep_multistep_rest_state_invariance():
    """Isothermal rest state stays invariant to < 1e-12 with psadj + HZD."""
    dt = 10.0
    vg, vops = _grid(nk=12, dt=dt, hydrostatic=False)
    nk, nj, ni = vg.nk, 4, 16
    inv_dx = inv_dy = 1.0e-3
    area = np.ones((nj, ni), dtype=np.float64)
    cfg = DynStepConfig(
        dt=dt,
        b_a=0.6,
        tstr=240.0,
        hydrostatic=False,
        schm_itcn=2,
        schm_itnlh=2,
        solver_mode="direct",
        enable_advection=False,
        enable_hzd=True,
        hzd_pwr=4,
        hzd_lnr=0.05,
        vspng_nk=0,
        enable_psadj=True,
        is_yinyang=False,
    )
    st = _rest_state(nk, nj, ni)
    mass0 = compute_dry_air_mass(st.s, area)
    st, diags = run_forecast(
        st, 3, vg, vops, inv_dx, inv_dy, area, cfg,
        helmholtz_solver=solve_helmholtz_direct,
    )
    np.testing.assert_allclose(st.u, 0.0, atol=1e-12)
    np.testing.assert_allclose(st.v, 0.0, atol=1e-12)
    np.testing.assert_allclose(st.w, 0.0, atol=1e-12)
    np.testing.assert_allclose(st.t, 240.0, atol=1e-12)
    np.testing.assert_allclose(st.s, 0.0, atol=1e-12)
    np.testing.assert_allclose(st.q, 0.0, atol=1e-12)
    np.testing.assert_allclose(st.zd, 0.0, atol=1e-12)

    mass1 = compute_dry_air_mass(st.s, area)
    rel = abs(mass1 - mass0) / abs(mass0)
    assert rel < 1.0e-14, f"rest-state mass drift {rel:.3e}"
    assert all(d.dry_air_mass_rel_drift < 1.0e-14 for d in diags)

    cons = compute_conservation_metrics(
        ps_initial=surface_pressure_from_s(np.zeros((nj, ni))),
        ps_final=surface_pressure_from_s(st.s),
        area_mask=area,
    )
    assert cons.dry_air_mass_rel_drift < 1.0e-14

    # Hydrostatic rest state as well.
    vg_h, vops_h = _grid(nk=12, dt=dt, hydrostatic=True)
    cfg_h = DynStepConfig(
        dt=dt, hydrostatic=True, enable_psadj=True, enable_hzd=True,
        hzd_lnr=0.05, schm_itcn=2, schm_itnlh=2,
    )
    st_h = _rest_state(vg_h.nk, nj, ni)
    st_h.q[:] = 0.0
    for _ in range(3):
        st_h = dynstep(
            st_h, vg_h, vops_h, inv_dx, inv_dy, area, cfg_h,
            helmholtz_solver=solve_helmholtz_direct,
        )
    np.testing.assert_allclose(st_h.u, 0.0, atol=1e-12)
    np.testing.assert_allclose(st_h.t, 240.0, atol=1e-12)
    np.testing.assert_allclose(st_h.s, 0.0, atol=1e-12)


def test_dynstep_warm_bubble_ascent_and_symmetry():
    """Multi-step 2D non-hydrostatic warm bubble: buoyant ascent + x-symmetry."""
    dt = 2.0
    hyb = np.geomspace(5.0e-2, 0.98, 16)
    vg = build_vertical_grid_fislp(hyb)
    vops = build_vertical_operators_fislp(vg, dt=dt, b_a=0.6, hydrostatic=False)
    nk, nj, ni = vg.nk, 1, 21
    st = _rest_state(nk, nj, ni)
    x = np.arange(ni, dtype=np.float64) - 0.5 * (ni - 1)
    k_idx = np.arange(nk, dtype=np.float64) - (nk * 0.65)
    kk, xx = np.meshgrid(k_idx, x, indexing="ij")
    st.t[:, 0, :] += 1.0 * np.exp(-((xx / 3.0) ** 2 + (kk / 2.5) ** 2))

    inv_dx = inv_dy = 1.0 / 500.0
    area = np.ones((nj, ni), dtype=np.float64)
    cfg = DynStepConfig(
        dt=dt,
        b_a=0.6,
        tstr=240.0,
        hydrostatic=False,
        schm_itcn=2,
        schm_itnlh=2,
        solver_mode="direct",
        enable_advection=False,
        enable_hzd=True,
        hzd_pwr=4,
        hzd_lnr=0.02,
        enable_psadj=True,
        is_yinyang=False,
    )
    mass0 = compute_dry_air_mass(st.s, area)
    st, diags = run_forecast(
        st, 5, vg, vops, inv_dx, inv_dy, area, cfg,
        helmholtz_solver=solve_helmholtz_direct,
    )

    assert np.all(np.isfinite(st.w))
    assert np.all(np.isfinite(st.t))
    assert np.max(st.w[:, 0, ni // 2]) > 0.0, "warm bubble failed to ascend"
    np.testing.assert_allclose(st.t[:, 0, :], st.t[:, 0, ::-1], atol=1e-12)
    np.testing.assert_allclose(st.w[:, 0, :], st.w[:, 0, ::-1], atol=1e-12)

    mass1 = compute_dry_air_mass(st.s, area)
    rel = abs(mass1 - mass0) / abs(mass0)
    assert rel < 1.0e-14, f"warm-bubble mass drift {rel:.3e}"
    assert all(d.dry_air_mass_rel_drift < 1.0e-14 for d in diags)

    cons = compute_conservation_metrics(
        ps_initial=np.full((nj, ni), PREF, dtype=np.float64),
        ps_final=surface_pressure_from_s(st.s),
        area_mask=area,
    )
    assert cons.dry_air_mass_rel_drift < 1.0e-14

    # BAC-stage sanity: candidate remains finite and symmetric after dynstep.
    rep = evaluate_stage(
        StageName.BAC.value,
        {"t": st.t, "w": st.w, "s": st.s},
        {"t": st.t[:, :, ::-1], "w": st.w[:, :, ::-1], "s": st.s[:, ::-1]},
    )
    assert rep.passed, f"warm-bubble symmetry BAC gate failed: {rep}"
