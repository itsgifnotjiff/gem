"""Tests for Stage 2 Fortran golden dump verification (compare_fortran_golden.py + gem_val_dump.F90)."""

from __future__ import annotations

import importlib.util
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

_SCRIPT_PATH = Path(__file__).resolve().parents[1] / "scripts" / "compare_fortran_golden.py"
_SPEC = importlib.util.spec_from_file_location("compare_fortran_golden", _SCRIPT_PATH)
assert _SPEC is not None and _SPEC.loader is not None
compare_mod = importlib.util.module_from_spec(_SPEC)
sys.modules["compare_fortran_golden"] = compare_mod
_SPEC.loader.exec_module(compare_mod)

_REPO_ROOT = Path(__file__).resolve().parents[2]
_FORTRAN_DUMP_SRC = _REPO_ROOT / "validation" / "fortran_hooks" / "gem_val_dump.F90"


def _write_npz_fixture(dest: Path, stage: str, backend: str, arrays: dict[str, np.ndarray]) -> None:
    from gem_val.schema import FixtureBundle, FixtureManifest, NpzAdapter, TensorSpec

    dest.mkdir(parents=True, exist_ok=True)
    metas = {
        name: TensorSpec(
            name=name,
            shape=tuple(int(s) for s in arr.shape),
            dtype=str(arr.dtype),
            staggering="M",
        )
        for name, arr in arrays.items()
    }
    manifest = FixtureManifest(
        schema_version="1.0.0",
        gem_commit="ea21c260",
        kernel="DYNAMICS_FISL_P",
        hydrostatic=False,
        is_yinyang=False,
        ni=4,
        nj=3,
        nk=2,
        halox=0,
        haloy=0,
        dt=10.0,
        step=1,
        stage=stage,
        backend=backend,
        precision_mode="float64",
        tensors=metas,
    )
    NpzAdapter().save(dest, FixtureBundle(manifest=manifest, arrays=arrays))


def test_compare_fortran_golden_passes_and_writes_sterile_reports(tmp_path: Path) -> None:
    rng = np.random.default_rng(7)
    arr = rng.normal(0.0, 1.0, (2, 3, 4)).astype(np.float64)
    g_dir = tmp_path / "golden" / "rhs"
    c_dir = tmp_path / "cand" / "rhs"
    out_dir = tmp_path / "out"

    _write_npz_fixture(g_dir, "RHS", "fortran-gem-5.2", {"orhsu": arr})
    _write_npz_fixture(c_dir, "RHS", "gem-mojo", {"orhsu": arr + 1e-14})

    rc = compare_mod.main(["--golden", str(tmp_path / "golden"), "--candidate", str(tmp_path / "cand"), "--out", str(out_dir)])
    assert rc == 0
    assert (out_dir / "parity_report.md").is_file()
    payload = json.loads((out_dir / "parity_results.json").read_text(encoding="utf-8"))
    assert payload["passed"] is True
    assert len(payload["stages"]) == 1


@pytest.mark.skipif(shutil.which("gfortran") is None, reason="gfortran not available")
def test_gem_val_dump_f90_compiles_with_big_endian_flag_and_roundtrips(tmp_path: Path) -> None:
    """Verify gem_val_dump.F90 writes little-endian binary even under -fconvert=big-endian."""
    driver = tmp_path / "driver.F90"
    dump_dir = tmp_path / "f90_rhs"
    dump_dir.mkdir()
    driver.write_text(
        f"""
program test_dump
   use, intrinsic :: iso_fortran_env, only: REAL32
   use gem_val_dump_mod
   implicit none
   real(kind=REAL32) :: a(4, 3, 2)
   integer :: i, j, k, u
   do k = 1, 2
      do j = 1, 3
         do i = 1, 4
            a(i, j, k) = real(i + 10*j + 100*k, REAL32)
         end do
      end do
   end do
   call gem_val_dump_3d_r4('{dump_dir.as_posix()}', 'orhsu', a)
   call gem_val_write_manifest_start(u, '{dump_dir.as_posix()}', 'RHS', 'DYNAMICS_FISL_P', &
        .false., .false., 4, 3, 2, 0, 0, 10.0d0, 1)
   call gem_val_write_manifest_tensor(u, 'orhsu', [2, 3, 4], 'float32', 'U', .true.)
   call gem_val_write_manifest_end(u)
end program test_dump
""",
        encoding="utf-8",
    )
    exe = tmp_path / "test_dump"
    subprocess.run(
        [
            "gfortran",
            "-ffree-line-length-none",
            "-fconvert=big-endian",
            str(_FORTRAN_DUMP_SRC),
            str(driver),
            "-J",
            str(tmp_path),
            "-o",
            str(exe),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    subprocess.run([str(exe)], check=True)

    # Expected C-order (nk=2, nj=3, ni=4) array matching Fortran (ni=4, nj=3, nk=2)
    expected = np.empty((2, 3, 4), dtype=np.float32)
    for k in range(2):
        for j in range(3):
            for i in range(4):
                expected[k, j, i] = float((i + 1) + 10 * (j + 1) + 100 * (k + 1))

    cand_dir = tmp_path / "cand_rhs"
    _write_npz_fixture(cand_dir, "RHS", "gem-mojo", {"orhsu": expected})

    out_dir = tmp_path / "parity_out"
    rc = compare_mod.main(["--golden", str(dump_dir), "--candidate", str(cand_dir), "--out", str(out_dir)])
    assert rc == 0
    payload = json.loads((out_dir / "parity_results.json").read_text(encoding="utf-8"))
    assert payload["passed"] is True
    assert payload["stages"][0]["outcomes"][0]["l2_rel"] == 0.0
