"""Tests for GEM area-weighted diagnostic norms, conservation metrics, and SHA256 adapters."""

from pathlib import Path
import numpy as np
import pytest

from gem_val import (
    FixtureBundle,
    FixtureManifest,
    NpzAdapter,
    RawFortranBinaryAdapter,
    StageName,
    compute_conservation_metrics,
    compute_field_metrics,
    evaluate_stage,
)


def test_field_metrics_exact_and_area_weighted():
    ref = np.ones((4, 6, 8), dtype=np.float64) * 10.0
    cand = ref.copy()
    cand[2] += 1.0  # 10% error on level k=2 only

    area = np.ones((6, 8), dtype=np.float64)
    m = compute_field_metrics("T", cand, ref, area_mask=area)
    assert m.is_finite
    assert m.worst_level_k == 2
    assert pytest.approx(m.linf_rel, rel=1e-12) == 0.1
    assert pytest.approx(m.l2_rel, rel=1e-12) == 0.05  # sqrt(1/4) * 0.1


def test_field_metrics_yinyang_area_mask_ignores_overlap():
    # Shape (2, nk, nj, ni): Yin & Yang
    ref = np.ones((2, 3, 4, 4), dtype=np.float64)
    cand = ref.copy()
    cand[1, :, 0, :] += 100.0  # Huge difference in masked-out overlap strip

    area_mask = np.ones((2, 4, 4), dtype=np.float64)
    area_mask[1, 0, :] = 0.0  # Overlap masked out

    m = compute_field_metrics("phi", cand, ref, area_mask=area_mask)
    assert m.l2_rel == 0.0
    assert m.l1_rel == 0.0


def test_field_metrics_detects_nan():
    ref = np.ones((2, 4, 4), dtype=np.float64)
    cand = ref.copy()
    cand[0, 1, 1] = np.nan
    m = compute_field_metrics("u", cand, ref)
    assert not m.is_finite
    assert m.n_nonfinite == 1

    rep = evaluate_stage(StageName.RHS.value, {"u": cand}, {"u": ref})
    assert not rep.passed
    assert rep.n_failed == 1


def test_conservation_metrics_dry_mass_and_tracers():
    area = np.full((4, 4), 1e6, dtype=np.float64)
    ps0 = np.full((4, 4), 100000.0, dtype=np.float64)
    ps1 = ps0.copy()
    ps1[0, 0] += 1.0
    ps1[0, 1] -= 1.0  # Zero net mass change

    q0 = np.full((3, 4, 4), 1e-3, dtype=np.float64)
    q1 = q0.copy()
    q1[0, 0, 0] = -1e-6  # Negativity violation

    c = compute_conservation_metrics(
        ps0, ps1, area, tracers_initial={"HU": q0}, tracers_final={"HU": q1}
    )
    assert c.dry_air_mass_rel_drift == pytest.approx(0.0, abs=1e-15)
    assert c.tracer_negativity_violations["HU"] == 1


def test_npz_and_raw_binary_roundtrip_and_sha256(tmp_path: Path):
    arr_u = np.arange(24, dtype=np.float32).reshape(2, 3, 4)
    arr_p = np.linspace(0.0, 1.0, 24, dtype=np.float64).reshape(2, 3, 4)
    manifest = FixtureManifest(ni=4, nj=3, nk=2, stage=StageName.RHS.value)
    bundle = FixtureBundle(manifest=manifest, arrays={"u": arr_u, "p": arr_p})

    for adapter, sub in [(NpzAdapter(), "npz"), (RawFortranBinaryAdapter(), "raw")]:
        d = tmp_path / sub
        adapter.save(d, bundle)
        loaded = adapter.load(d)
        assert loaded.verify_integrity() == []
        np.testing.assert_array_equal(loaded.arrays["u"], arr_u)
        np.testing.assert_array_equal(loaded.arrays["p"], arr_p)

        # Tamper with array and ensure SHA256 catches corruption
        loaded.arrays["u"][0, 0, 0] = 999.0
        errs = loaded.verify_integrity()
        assert any("SHA256 mismatch" in e for e in errs)


def test_boreal_io_adapter_with_mocked_open_fst(monkeypatch, tmp_path: Path):
    import sys
    import types
    from gem_val import BorealIOAdapter

    class _FakeDA:
        def __init__(self, arr: np.ndarray, units: str):
            self.values = arr
            self.attrs = {"units": units}

    class _FakeDS:
        def __init__(self):
            self.data_vars = {
                "TT": _FakeDA(np.full((3, 4, 5), 250.0, dtype=np.float32), "K"),
                "P0": _FakeDA(np.full((4, 5), 101325.0, dtype=np.float32), "Pa"),
            }

    fake_boreal = types.ModuleType("boreal")
    fake_boreal_io = types.ModuleType("boreal.io")
    fake_boreal_io.open_fst = lambda path, vars=None, chunks=False: [_FakeDS()]
    fake_boreal.io = fake_boreal_io
    monkeypatch.setitem(sys.modules, "boreal", fake_boreal)
    monkeypatch.setitem(sys.modules, "boreal.io", fake_boreal_io)

    fst_file = tmp_path / "sample.fst"
    fst_file.write_bytes(b"")

    bundle = BorealIOAdapter(vars_to_load=["TT", "P0"]).load(fst_file)
    assert bundle.verify_integrity() == []
    assert bundle.manifest.nk == 3
    assert bundle.manifest.nj == 4
    assert bundle.manifest.ni == 5
    assert set(bundle.arrays) == {"TT", "P0"}

