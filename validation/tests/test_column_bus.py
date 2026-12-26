"""Tests for the rpnphy / GEM-MACH column-bus contract validator."""

import numpy as np

from gem_val.column_bus import (
    ColumnBusState,
    ColumnBusTendencies,
    audit_column_operator,
)


def _sample_state(nk: int = 16, ncol: int = 24) -> ColumnBusState:
    rng = np.random.default_rng(123)
    return ColumnBusState(
        u=rng.normal(5.0, 2.0, (nk, ncol)),
        v=rng.normal(0.0, 2.0, (nk, ncol)),
        t=np.full((nk, ncol), 270.0),
        hu=rng.uniform(1e-4, 1e-2, (nk, ncol)),
        p_m=np.linspace(1000.0, 100000.0, nk)[:, None] * np.ones((1, ncol)),
        dp=np.full((nk, ncol), 5000.0),
        tracers={
            "QC": rng.uniform(0.0, 1e-4, (nk, ncol)),
            "SO2": rng.uniform(1e-9, 1e-8, (nk, ncol)),
            "SO4": rng.uniform(1e-9, 1e-8, (nk, ncol)),
        },
    )


def test_column_bus_passes_valid_conserving_operator():
    state = _sample_state()

    def good_op(st: ColumnBusState, dt: float) -> ColumnBusTendencies:
        # Condense 5% of HU into QC and oxidize 1% of SO2 into SO4
        d_cond = 0.05 * st.hu / dt
        d_ox = 0.01 * st.tracers["SO2"] / dt
        return ColumnBusTendencies(
            du_dt=-1e-5 * st.u,
            dv_dt=-1e-5 * st.v,
            dt_dt=np.zeros_like(st.t),
            dhu_dt=-d_cond,
            dtracers_dt={"QC": +d_cond, "SO2": -d_ox, "SO4": +d_ox},
        )

    rep = audit_column_operator(
        good_op,
        state,
        dt=300.0,
        check_total_water=True,
        water_species=("QC",),
        conserved_tracer_groups={"sulfur": ("SO2", "SO4")},
    )
    assert rep.passed
    assert rep.column_independence_max_diff == 0.0
    assert rep.water_mass_rel_error is not None and rep.water_mass_rel_error < 1e-13
    assert rep.tracer_mass_rel_errors["sulfur"] < 1e-13


def test_column_bus_catches_horizontal_leakage_and_negativity():
    state = _sample_state()

    def leaky_op(st: ColumnBusState, dt: float) -> ColumnBusTendencies:
        # Deliberately couples neighboring columns (illegal for column physics/chem!)
        du = np.roll(st.u, 1, axis=1) - st.u
        # Deliberately drives SO2 negative
        dso2 = -2.0 * st.tracers["SO2"] / dt
        return ColumnBusTendencies(
            du_dt=du,
            dv_dt=np.zeros_like(st.v),
            dt_dt=np.zeros_like(st.t),
            dhu_dt=np.zeros_like(st.hu),
            dtracers_dt={"QC": np.zeros_like(st.hu), "SO2": dso2, "SO4": np.zeros_like(st.hu)},
        )

    rep = audit_column_operator(
        leaky_op,
        state,
        dt=300.0,
        conserved_tracer_groups={"sulfur": ("SO2", "SO4")},
    )
    assert not rep.passed
    assert rep.column_independence_max_diff > 0.0
    assert rep.negativity_violations["SO2"] > 0
    assert rep.tracer_mass_rel_errors["sulfur"] > 0.1
