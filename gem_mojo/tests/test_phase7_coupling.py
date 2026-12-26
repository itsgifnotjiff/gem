"""Phase 6.3 + 7.1 I/O bridge and column-bus coupling tests."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

_REPO = Path(__file__).resolve().parents[2]
for _p in (_REPO / "gem_mojo" / "src", _REPO / "validation"):
    _s = str(_p)
    if _s not in sys.path:
        sys.path.insert(0, _s)

from gem_mojo.io_bridge import (  # noqa: E402
    export_state_to_fixture,
    load_initial_state_from_fst,
    map_orography_to_fis0_sls,
)
from gem_mojo.physics_bus import (  # noqa: E402
    ColumnBusAdapter,
    SplitPhysicsCoupler,
    analytical_cos_sza,
    compute_cos_sza,
    coupling_coefficients,
    kessler_warm_rain_column,
    simple_so2_so4_column,
)
from gem_mojo.state import DynState  # noqa: E402
from gem_val import StageName, evaluate_stage  # noqa: E402
from gem_val.column_bus import ColumnBusState, audit_column_operator  # noqa: E402
from gem_val.schema import NpzAdapter  # noqa: E402


class _FakeArray:
    def __init__(self, values: np.ndarray, units: str = "") -> None:
        self.values = np.ascontiguousarray(values)
        self.attrs = {"units": units}


class FakeDataset:
    """Minimal xarray-like mapping used to mock boreal-io / genphysx Datasets."""

    def __init__(self, fields: dict[str, np.ndarray], coords: dict[str, np.ndarray] | None = None) -> None:
        self._fields = {k: _FakeArray(v) for k, v in fields.items()}
        self._coords = {k: _FakeArray(v) for k, v in (coords or {}).items()}
        self.data_vars = self._fields

    def __contains__(self, key: object) -> bool:
        return key in self._fields or key in self._coords

    def __getitem__(self, key: str) -> _FakeArray:
        if key in self._fields:
            return self._fields[key]
        return self._coords[key]


def _column_microphysics_state(nk: int = 12, ncol: int = 24, seed: int = 7) -> ColumnBusState:
    rng = np.random.default_rng(seed)
    p_top = np.linspace(8000.0, 95000.0, nk)[:, None]
    p_m = p_top * np.ones((1, ncol))
    dp = np.full((nk, ncol), 7000.0, dtype=np.float64)
    t = 250.0 + 40.0 * (p_m / 100000.0) + rng.normal(0.0, 0.4, (nk, ncol))
    hu = np.clip(0.002 + 0.006 * (p_m / 100000.0) + rng.normal(0.0, 2.0e-4, (nk, ncol)), 1.0e-5, None)
    qc = np.clip(rng.uniform(0.0, 1.5e-3, (nk, ncol)), 0.0, None)
    qr = np.clip(rng.uniform(0.0, 4.0e-4, (nk, ncol)), 0.0, None)
    return ColumnBusState(
        u=rng.normal(8.0, 1.5, (nk, ncol)),
        v=rng.normal(0.0, 1.5, (nk, ncol)),
        t=t,
        hu=hu,
        p_m=p_m,
        dp=dp,
        tracers={"QC": qc, "QR": qr},
    )


def _column_sulfur_state(nk: int = 12, ncol: int = 24, seed: int = 11) -> ColumnBusState:
    rng = np.random.default_rng(seed)
    p_m = np.linspace(8000.0, 95000.0, nk)[:, None] * np.ones((1, ncol))
    return ColumnBusState(
        u=rng.normal(5.0, 1.0, (nk, ncol)),
        v=rng.normal(0.0, 1.0, (nk, ncol)),
        t=np.full((nk, ncol), 270.0) + rng.normal(0.0, 1.0, (nk, ncol)),
        hu=np.full((nk, ncol), 2.0e-3),
        p_m=p_m,
        dp=np.full((nk, ncol), 6500.0),
        tracers={
            "SO2": np.full((nk, ncol), 1.2e-8) + rng.uniform(0.0, 2.0e-9, (nk, ncol)),
            "SO4": np.full((nk, ncol), 3.0e-9) + rng.uniform(0.0, 5.0e-10, (nk, ncol)),
        },
    )


def test_kessler_warm_rain_passes_column_bus_audit():
    state = _column_microphysics_state()
    report = audit_column_operator(
        kessler_warm_rain_column,
        state,
        dt=60.0,
        non_negative_tracers=("QC", "QR"),
        check_total_water=True,
        water_species=("QC", "QR"),
        perm_tol=1e-13,
        mass_tol=1e-13,
    )
    assert report.passed, report.reasons
    assert report.column_independence_max_diff == 0.0
    assert report.water_mass_rel_error is not None
    assert report.water_mass_rel_error < 1e-13
    assert report.nonfinite_fields == ()
    assert report.negativity_violations == {}


def test_simple_so2_so4_passes_column_bus_audit():
    state = _column_sulfur_state()
    report = audit_column_operator(
        simple_so2_so4_column,
        state,
        dt=300.0,
        non_negative_tracers=("SO2", "SO4"),
        conserved_tracer_groups={"total_sulfur": ("SO2", "SO4")},
        perm_tol=1e-13,
        mass_tol=1e-13,
    )
    assert report.passed, report.reasons
    assert report.column_independence_max_diff == 0.0
    assert report.tracer_mass_rel_errors["total_sulfur"] < 1e-13
    so2_next = state.tracers["SO2"] + 300.0 * simple_so2_so4_column(state, 300.0).dtracers_dt["SO2"]
    assert np.all(so2_next >= 0.0)
    assert np.all(so2_next <= state.tracers["SO2"] + 1e-18)


def test_split_coupling_weights_match_gem_namelist():
    assert coupling_coefficients("split", b_a=0.6, b_a_m=0.6) == (1.0, 1.0)
    assert coupling_coefficients("SPLIT") == (1.0, 1.0)
    assert coupling_coefficients("rhs") == (0.0, 0.0)
    assert coupling_coefficients("avg", b_a=0.6, b_a_m=0.5) == (0.5, 0.6)


def test_split_physics_coupler_applies_full_process_split():
    nk, nj, ni = 8, 4, 5
    rng = np.random.default_rng(3)
    state = DynState.zeros(nk, nj, ni, tstr=270.0)
    state.t = 270.0 + rng.normal(0.0, 1.0, (nk, nj, ni))
    state.u = rng.normal(4.0, 0.5, (nk, nj, ni))
    state.tracers = {
        "HU": np.full((nk, nj, ni), 4.0e-3),
        "QC": np.full((nk, nj, ni), 8.0e-4),
        "QR": np.full((nk, nj, ni), 1.0e-4),
        "SO2": np.full((nk, nj, ni), 1.0e-8),
        "SO4": np.full((nk, nj, ni), 2.0e-9),
    }
    p_m = np.linspace(10000.0, 90000.0, nk)[:, None, None] * np.ones((1, nj, ni))
    dp = np.full((nk, nj, ni), 8000.0)
    lat = np.linspace(40.0, 50.0, nj)
    lon = np.linspace(-80.0, -70.0, ni)
    coupler = SplitPhysicsCoupler(
        schm_phycpl="split",
        b_a=0.6,
        b_a_m=0.6,
        lat=lat,
        lon=lon,
        valid_time="2026-06-21T16:00:00Z",
    )
    result = coupler.apply(state, dt=60.0, p_m=p_m, dp=dp)
    assert result.phy_cplm == 1.0
    assert result.phy_cplt == 1.0
    np.testing.assert_array_equal(result.rhs_uu, 0.0)
    np.testing.assert_array_equal(result.rhs_vv, 0.0)
    np.testing.assert_array_equal(result.rhs_t, 0.0)
    assert result.cos_sza is not None
    assert result.cos_sza.shape == (nj, ni)
    assert np.all(np.isfinite(result.cos_sza))
    sulfur0 = state.tracers["SO2"] + state.tracers["SO4"]
    sulfur1 = result.state.tracers["SO2"] + result.state.tracers["SO4"]
    np.testing.assert_allclose(sulfur1, sulfur0, rtol=0.0, atol=1e-18)
    adapter = ColumnBusAdapter.from_state(state)
    packed = adapter.pack(state, p_m=p_m, dp=dp)
    assert packed.u.shape == (nk, nj * ni)
    restored = adapter.unflatten_3d(packed.t)
    np.testing.assert_array_equal(restored, state.t)


def test_solar_fallback_is_finite_and_bounded():
    lat = np.array([[45.0, 45.0], [46.0, 46.0]])
    lon = np.array([[-73.0, -72.0], [-73.0, -72.0]])
    cx, jn, backend = compute_cos_sza(lat, lon, "2026-06-21T16:00:00Z")
    assert backend in {"numpy-analytical", "boreal-solar"}
    assert cx.shape == lat.shape
    assert np.all(np.isfinite(cx))
    assert np.all(cx >= -1.0) and np.all(cx <= 1.0)
    cx2, _ = analytical_cos_sza(lat, lon, "2026-06-21T16:00:00Z")
    np.testing.assert_allclose(cx2, np.clip(cx2, -1.0, 1.0))


def test_mocked_fst_genphysx_dynstate_fixture_roundtrip(tmp_path: Path):
    nk, nj, ni = 6, 5, 7
    rng = np.random.default_rng(21)
    tt = 260.0 + rng.normal(0.0, 2.0, (nk, nj, ni))
    uu = rng.normal(3.0, 1.0, (nk, nj, ni))
    vv = rng.normal(0.0, 1.0, (nk, nj, ni))
    hu = np.full((nk, nj, ni), 3.0e-3)
    me = rng.uniform(10.0, 400.0, (nj, ni))
    mel = 0.85 * me
    mg = rng.uniform(0.0, 1.0, (nj, ni))
    p0 = np.full((nj, ni), 100800.0)

    fst_ds = FakeDataset(
        {
            "TT": tt,
            "UU": uu,
            "VV": vv,
            "WW": np.zeros((nk, nj, ni)),
            "ZD": np.zeros((nk, nj, ni)),
            "HU": hu,
            "P0": p0,
        }
    )
    genphysx_ds = FakeDataset(
        {"ME": me, "MEL": mel, "MG": mg, "J1": np.full((nj, ni), 40.0), "J2": np.full((nj, ni), 20.0)},
        coords={"lat": np.linspace(45.0, 49.0, nj), "lon": np.linspace(-75.0, -69.0, ni)},
    )

    def mock_open_fst(path, vars=None, chunks=False):
        assert str(path).endswith(".fst")
        assert chunks is False
        return [fst_ds]

    loaded = load_initial_state_from_fst(
        "mock_forecast.fst",
        genphysx_ds=genphysx_ds,
        vars=["TT", "UU", "VV", "HU", "P0"],
        open_fst_fn=mock_open_fst,
    )
    fis0_ref, sl_ref = map_orography_to_fis0_sls(me=me, mel=mel)
    np.testing.assert_allclose(loaded.state.t, tt)
    np.testing.assert_allclose(loaded.state.u, uu)
    np.testing.assert_allclose(loaded.state.fis0, fis0_ref)
    np.testing.assert_allclose(loaded.state.sl, sl_ref)
    np.testing.assert_allclose(loaded.state.fis0, 9.80616 * me)
    np.testing.assert_allclose(loaded.state.s, np.log(p0 / 100000.0))
    assert "HU" in loaded.state.tracers
    assert loaded.metadata["fis0_from_me"] is True
    assert loaded.metadata["sl_from_mel"] is True
    assert "MG" in loaded.metadata["surface"]

    out_dir = tmp_path / "phase7_fixture"
    export_state_to_fixture(
        loaded.state,
        {
            "stage": StageName.CANONICAL.value,
            "backend": "gem_mojo-io_bridge-mock",
            "dt": 300.0,
            "step": 0,
        },
        out_dir,
    )
    bundle = NpzAdapter().load(out_dir)
    assert bundle.verify_integrity() == []
    reference = {
        "UU": uu,
        "VV": vv,
        "TT": tt,
        "FIS0": fis0_ref,
        "SLS": sl_ref,
        "HU": hu,
        "S": np.log(p0 / 100000.0),
    }
    candidate = {k: bundle.arrays[k] for k in reference}
    report = evaluate_stage(StageName.CANONICAL.value, candidate, reference)
    assert report.passed, report
    for outcome in report.outcomes:
        assert outcome.metrics.l2_rel == 0.0
        assert outcome.metrics.linf_rel == 0.0
