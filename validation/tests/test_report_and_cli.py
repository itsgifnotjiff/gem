"""End-to-end tests for the regression-gating CLI and Markdown/HTML scorecard reports."""

from pathlib import Path
import numpy as np

from gem_val import FixtureBundle, FixtureManifest, NpzAdapter, StageName
from gem_val.cli import main as cli_main


def test_cli_self_test_passes_and_writes_scorecards(tmp_path: Path):
    out = tmp_path / "self_test"
    rc = cli_main(["self-test", "--out", str(out)])
    assert rc == 0
    md = (out / "scorecard.md").read_text(encoding="utf-8")
    html = (out / "scorecard.html").read_text(encoding="utf-8")
    assert "PASS — NO REGRESSIONS DETECTED" in md
    assert "PASS — NO REGRESSIONS" in html
    assert "Lz_eigen_check" in md


def test_cli_verify_passes_within_tol_and_fails_on_regression(tmp_path: Path):
    golden_dir = tmp_path / "golden"
    cand_ok_dir = tmp_path / "cand_ok"
    cand_bad_dir = tmp_path / "cand_bad"

    u_ref = np.ones((4, 6, 8), dtype=np.float32) * 15.0
    area = np.ones((6, 8), dtype=np.float64)
    m_ref = FixtureManifest(ni=8, nj=6, nk=4, stage=StageName.RHS.value, backend="fortran-gem")
    m_cand = FixtureManifest(ni=8, nj=6, nk=4, stage=StageName.RHS.value, backend="mojo-gpu")

    adapter = NpzAdapter()
    adapter.save(golden_dir, FixtureBundle(m_ref, {"orhsu": u_ref, "geomh_area_mask_8": area}))

    # Within float32 tolerance (< 1e-6)
    u_ok = u_ref + np.float32(1e-6)
    adapter.save(cand_ok_dir, FixtureBundle(m_cand, {"orhsu": u_ok, "geomh_area_mask_8": area}))
    rc_ok = cli_main(
        ["verify", "--golden", str(golden_dir), "--candidate", str(cand_ok_dir), "--out", str(tmp_path / "rep_ok")]
    )
    assert rc_ok == 0

    # Intentional regression (> 1e-6)
    u_bad = u_ref + np.float32(1e-2)
    adapter.save(cand_bad_dir, FixtureBundle(m_cand, {"orhsu": u_bad, "geomh_area_mask_8": area}))
    rc_bad = cli_main(
        ["verify", "--golden", str(golden_dir), "--candidate", str(cand_bad_dir), "--out", str(tmp_path / "rep_bad")]
    )
    assert rc_bad == 1
    assert "FAIL — REGRESSION DETECTED" in (tmp_path / "rep_bad" / "scorecard.md").read_text(encoding="utf-8")
