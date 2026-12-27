"""Phase 7.2 GEM-MACH 3.2 column chemistry, CAM2BINS, and vertical diffusion."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

_REPO = Path(__file__).resolve().parents[2]
for _p in (_REPO / "gem_mojo" / "src", _REPO / "validation"):
    _s = str(_p)
    if _s not in sys.path:
        sys.path.insert(0, _s)

from gem_mojo.mach_column import (  # noqa: E402
    GRAV,
    MachColumnConfig,
    cam2bins_aerosol_step,
    compute_gas_drydep_velocity,
    gas_phase_rosenbrock_step,
    implicit_vertical_chem_diffusion,
    mach_column_operator,
)
from gem_val.column_bus import ColumnBusState, audit_column_operator  # noqa: E402

MASS_TOL = 1.0e-13
DIFF_MASS_TOL = 1.0e-14
NITROGEN = ("NO", "NO2")
SULFUR = ("SO2", "H2SO4", "SO4_fine", "SO4_coarse")
NONNEG = ("NO", "NO2", "O3", "SO2", "H2SO4", "SO4_fine", "SO4_coarse")


def _mach_state(nk: int = 12, ncol: int = 24, seed: int = 17) -> ColumnBusState:
    rng = np.random.default_rng(seed)
    p_m = np.linspace(12000.0, 98000.0, nk)[:, None] * np.ones((1, ncol))
    dp = np.full((nk, ncol), 7200.0, dtype=np.float64)
    t = 255.0 + 35.0 * (p_m / 100000.0) + rng.normal(0.0, 0.3, (nk, ncol))
    hu = np.clip(0.0015 + 0.005 * (p_m / 100000.0), 1.0e-5, None)
    tracers = {
        "NO": np.full((nk, ncol), 2.0e-9) + rng.uniform(0.0, 4.0e-10, (nk, ncol)),
        "NO2": np.full((nk, ncol), 6.0e-9) + rng.uniform(0.0, 5.0e-10, (nk, ncol)),
        "O3": np.full((nk, ncol), 4.0e-8) + rng.uniform(0.0, 3.0e-9, (nk, ncol)),
        "SO2": np.full((nk, ncol), 1.1e-8) + rng.uniform(0.0, 1.5e-9, (nk, ncol)),
        "H2SO4": np.full((nk, ncol), 8.0e-10) + rng.uniform(0.0, 1.0e-10, (nk, ncol)),
        "SO4_fine": np.full((nk, ncol), 2.5e-9) + rng.uniform(0.0, 3.0e-10, (nk, ncol)),
        "SO4_coarse": np.full((nk, ncol), 1.2e-9) + rng.uniform(0.0, 2.0e-10, (nk, ncol)),
        "COS_SZA": np.full((nk, ncol), 0.62),
        "LAND": np.ones((nk, ncol)),
        "USTAR": np.full((nk, ncol), 0.35),
        "KH": 1.0 + 8.0 * (p_m / 100000.0),
    }
    return ColumnBusState(
        u=rng.normal(6.0, 1.0, (nk, ncol)),
        v=rng.normal(0.0, 1.0, (nk, ncol)),
        t=t,
        hu=hu,
        p_m=p_m,
        dp=dp,
        tracers=tracers,
    )


def _column_integral(c: np.ndarray, dz: np.ndarray) -> np.ndarray:
    return np.sum(c * dz, axis=0)


def test_drydep_velocity_is_nonnegative_and_capped():
    ustar = np.array([0.05, 0.2, 0.6, 1.2])
    t_sfc = np.array([268.0, 288.0, 295.0, 250.0])
    cos_sza = np.array([-0.2, 0.1, 0.8, 0.4])
    land = np.array([1.0, 0.0, 0.7, 1.0])
    vd = compute_gas_drydep_velocity(ustar, t_sfc, cos_sza, land)
    assert vd.shape == ustar.shape
    assert np.all(np.isfinite(vd))
    assert np.all(vd >= 0.0)
    assert np.all(vd <= 0.1)


def test_implicit_vertical_chem_diffusion_conserves_mass_with_zero_flux():
    nk, ncol = 16, 8
    rng = np.random.default_rng(4)
    c = 1.0e-8 + rng.uniform(0.0, 2.0e-9, (nk, ncol))
    kh = 2.0 + rng.uniform(0.0, 6.0, (nk, ncol))
    dz = np.full((nk, ncol), 180.0)
    c1 = implicit_vertical_chem_diffusion(c, kh, dz, dt=300.0)
    m0 = _column_integral(c, dz)
    m1 = _column_integral(c1, dz)
    rel = np.max(np.abs(m1 - m0) / np.maximum(np.abs(m0), 1.0e-30))
    assert rel < DIFF_MASS_TOL
    assert np.all(c1 >= 0.0)
    assert np.all(np.isfinite(c1))


def test_implicit_vertical_chem_diffusion_decreases_mass_with_drydep():
    nk, ncol = 14, 6
    c = np.linspace(2.0e-9, 1.4e-8, nk)[:, None] * np.ones((1, ncol))
    kh = np.full((nk, ncol), 5.0)
    dz = np.full((nk, ncol), 200.0)
    vd = np.full(ncol, 0.008)
    masses = [_column_integral(c, dz)]
    field = c.copy()
    for _ in range(4):
        field = implicit_vertical_chem_diffusion(field, kh, dz, dt=120.0, drydep_vel=vd)
        masses.append(_column_integral(field, dz))
    for prev, nxt in zip(masses, masses[1:]):
        assert np.all(nxt < prev)
        assert np.all(nxt > 0.0)


def test_implicit_vertical_chem_diffusion_closes_emission_budget():
    nk, ncol = 10, 5
    c = np.full((nk, ncol), 3.0e-9)
    kh = np.full((nk, ncol), 3.5)
    dz = np.full((nk, ncol), 150.0)
    emis = np.full(ncol, 4.0e-10)
    vd = np.full(ncol, 0.004)
    dt = 180.0
    c1 = implicit_vertical_chem_diffusion(
        c, kh, dz, dt=dt, sfc_emis_flux=emis, drydep_vel=vd
    )
    m0 = _column_integral(c, dz)
    m1 = _column_integral(c1, dz)
    budget = m0 + dt * (emis - vd * c1[-1])
    rel = np.max(np.abs(m1 - budget) / np.maximum(np.abs(m0), 1.0e-30))
    assert rel < DIFF_MASS_TOL


def test_rosenbrock_conserves_nitrogen_and_sulfur():
    nk, ncol = 8, 10
    rng = np.random.default_rng(9)
    tracers = {
        "NO": np.full((nk, ncol), 3.0e-9) + rng.uniform(0.0, 2.0e-10, (nk, ncol)),
        "NO2": np.full((nk, ncol), 5.0e-9) + rng.uniform(0.0, 2.0e-10, (nk, ncol)),
        "O3": np.full((nk, ncol), 3.5e-8),
        "SO2": np.full((nk, ncol), 1.0e-8),
        "H2SO4": np.full((nk, ncol), 5.0e-10),
    }
    t = np.full((nk, ncol), 278.0)
    p = np.linspace(20000.0, 95000.0, nk)[:, None] * np.ones((1, ncol))
    mu = np.full((nk, ncol), 0.7)
    out = gas_phase_rosenbrock_step(tracers, t, p, mu, dt=300.0)
    n0 = tracers["NO"] + tracers["NO2"]
    n1 = out["NO"] + out["NO2"]
    s0 = tracers["SO2"] + tracers["H2SO4"]
    s1 = out["SO2"] + out["H2SO4"]
    assert np.max(np.abs(n1 - n0) / n0) < MASS_TOL
    assert np.max(np.abs(s1 - s0) / s0) < MASS_TOL
    for name in ("NO", "NO2", "O3", "SO2", "H2SO4"):
        assert np.all(out[name] >= 0.0)


def test_cam2bins_conserves_sulfate_mass():
    nk, ncol = 8, 10
    tracers = {
        "H2SO4": np.full((nk, ncol), 1.4e-9),
        "SO4_fine": np.full((nk, ncol), 2.2e-9),
        "SO4_coarse": np.full((nk, ncol), 9.0e-10),
    }
    t = np.full((nk, ncol), 280.0)
    rh = np.full((nk, ncol), 0.65)
    out = cam2bins_aerosol_step(tracers, t, rh, dt=300.0)
    s0 = tracers["H2SO4"] + tracers["SO4_fine"] + tracers["SO4_coarse"]
    s1 = out["H2SO4"] + out["SO4_fine"] + out["SO4_coarse"]
    assert np.max(np.abs(s1 - s0) / s0) < MASS_TOL
    assert np.all(out["H2SO4"] >= 0.0)
    assert np.all(out["SO4_fine"] >= 0.0)
    assert np.all(out["SO4_coarse"] >= 0.0)
    assert np.all(out["H2SO4"] <= tracers["H2SO4"] + 1.0e-18)


def test_mach_column_operator_passes_column_bus_audit():
    state = _mach_state()
    dt = 300.0
    cfg = MachColumnConfig()

    def operator(st: ColumnBusState, step_dt: float):
        return mach_column_operator(st, step_dt, config=cfg)

    report = audit_column_operator(
        operator,
        state,
        dt=dt,
        non_negative_tracers=NONNEG,
        conserved_tracer_groups={
            "nitrogen": NITROGEN,
            "sulfur": SULFUR,
        },
        perm_tol=1.0e-13,
        mass_tol=MASS_TOL,
    )
    assert report.passed, report.reasons
    assert report.column_independence_max_diff == 0.0
    assert report.nonfinite_fields == ()
    assert report.negativity_violations == {}
    assert report.tracer_mass_rel_errors["nitrogen"] < MASS_TOL
    assert report.tracer_mass_rel_errors["sulfur"] < MASS_TOL

    tend = mach_column_operator(state, dt, config=cfg)
    for name in NONNEG:
        q_next = state.tracers[name] + dt * tend.dtracers_dt[name]
        assert np.all(q_next >= 0.0)


def test_mach_column_operator_zero_drydep_closes_without_surface_flux():
    state = _mach_state(seed=21)
    cfg = MachColumnConfig(enable_drydep=False)
    dt = 240.0

    def operator(st: ColumnBusState, step_dt: float):
        return mach_column_operator(st, step_dt, config=cfg)

    report = audit_column_operator(
        operator,
        state,
        dt=dt,
        non_negative_tracers=NONNEG,
        conserved_tracer_groups={"nitrogen": NITROGEN, "sulfur": SULFUR},
        perm_tol=1.0e-13,
        mass_tol=MASS_TOL,
    )
    assert report.passed, report.reasons
    tend = mach_column_operator(state, dt, config=cfg)
    mass_thick = state.dp / GRAV
    n0 = np.sum(mass_thick * (state.tracers["NO"] + state.tracers["NO2"]), axis=0)
    n1 = np.sum(
        mass_thick
        * (
            state.tracers["NO"]
            + dt * tend.dtracers_dt["NO"]
            + state.tracers["NO2"]
            + dt * tend.dtracers_dt["NO2"]
        ),
        axis=0,
    )
    assert np.max(np.abs(n1 - n0) / n0) < MASS_TOL
