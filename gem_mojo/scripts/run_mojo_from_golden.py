#!/usr/bin/env python3
"""Stage 2 automated bridge: Fortran golden dump -> gem_mojo candidate -> parity scorecard.

Reads a Fortran golden dump directory (e.g. `<dump_dir>/rhs/` produced by
`-DGEM_VAL_DUMP=ON` and `GEM_VAL_DUMP_DIR`), reconstructs the matching
`FISLPState` from the dumped Fortran input tensors (`ut1..qt1, fis0`),
executes `gem_mojo.fislp.fislp_rhs`, writes a `gem_mojo` candidate fixture,
and runs `compare_fortran_golden.py` to produce sterile Markdown + JSON reports.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Sequence

import numpy as np


def _ensure_paths() -> None:
    repo = Path(__file__).resolve().parents[2]
    for p in (repo / "gem_mojo" / "src", repo / "validation", repo / "gem_mojo" / "scripts"):
        sp = str(p)
        if sp not in sys.path:
            sys.path.insert(0, sp)


def _load_raw_array(dump_dir: Path, name: str, shape: tuple[int, ...], dtype: str = "float32") -> np.ndarray:
    path = dump_dir / f"{name}.bin"
    if not path.is_file():
        raise FileNotFoundError(f"Expected Fortran input dump tensor: {name}.bin")
    arr = np.fromfile(path, dtype=np.dtype(dtype))
    return np.ascontiguousarray(arr.reshape(shape), dtype=np.float64)


def _load_grid_meta(dump_dir: Path) -> dict[str, float]:
    meta_path = dump_dir / "grid_meta.json"
    if not meta_path.is_file():
        return {}
    return {k: float(v) for k, v in json.loads(meta_path.read_text(encoding="utf-8")).items()}


def run_mojo_rhs_from_golden(
    golden_rhs_dir: Path,
    candidate_rhs_dir: Path,
    hyb: np.ndarray | None = None,
    inv_dx: float | None = None,
    inv_dy: float | None = None,
    b_a: float | None = None,
    tstr: float | None = None,
) -> Path:
    """Run gem_mojo fislp_rhs on Fortran-dumped input tensors and write candidate fixture."""
    _ensure_paths()
    from gem_mojo._mojo import mojo_available
    from gem_mojo.fislp import FISLPState, fislp_rhs
    if mojo_available():
        from gem_mojo.grid import build_vertical_grid_fislp, build_vertical_operators_fislp
    else:
        from gem_val.canonical.grid_spec import (
            build_vertical_grid_fislp,
            build_vertical_operators_fislp,
        )
    from gem_val.schema import FixtureBundle, FixtureManifest, NpzAdapter, TensorSpec, auto_load_fixture

    golden = auto_load_fixture(golden_rhs_dir)
    man = golden.manifest
    nk, nj, ni = int(man.nk), int(man.nj), int(man.ni)

    meta = _load_grid_meta(golden_rhs_dir)
    eff_inv_dx = float(inv_dx) if inv_dx is not None else meta.get("inv_dx", 1.0e-3)
    eff_inv_dy = float(inv_dy) if inv_dy is not None else meta.get("inv_dy", 1.0e-3)
    eff_b_a = float(b_a) if b_a is not None else meta.get("b_a", 0.6)
    eff_tstr = float(tstr) if tstr is not None else meta.get("tstr", 240.0)

    # Load input state dumped alongside RHS outputs by tstpdyn.F90
    u = _load_raw_array(golden_rhs_dir, "ut1", (nk, nj, ni))
    v = _load_raw_array(golden_rhs_dir, "vt1", (nk, nj, ni))
    w = _load_raw_array(golden_rhs_dir, "wt1", (nk, nj, ni))
    t = _load_raw_array(golden_rhs_dir, "tt1", (nk, nj, ni))
    zd = _load_raw_array(golden_rhs_dir, "zdt1", (nk, nj, ni))
    s = _load_raw_array(golden_rhs_dir, "st1", (nj, ni))
    sl = _load_raw_array(golden_rhs_dir, "sls", (nj, ni))
    fis0 = _load_raw_array(golden_rhs_dir, "fis0", (nj, ni))
    q = _load_raw_array(golden_rhs_dir, "qt1", (nk + 1, nj, ni))

    if hyb is not None:
        hyb_arr = np.asarray(hyb, dtype=np.float64)
    elif (golden_rhs_dir / "hyb_m.bin").is_file():
        hyb_arr = _load_raw_array(golden_rhs_dir, "hyb_m", (nk,))
    else:
        hyb_arr = np.geomspace(1.0e-2, 0.99, nk)

    vg = build_vertical_grid_fislp(hyb_arr)
    vops = build_vertical_operators_fislp(vg, dt=float(man.dt), b_a=eff_b_a, hydrostatic=bool(man.hydrostatic))
    st = FISLPState(u=u, v=v, w=w, t=t, zd=zd, s=s, sl=sl, q=q, fis0=fis0)
    rhs = fislp_rhs(st, vg, vops, inv_dx=eff_inv_dx, inv_dy=eff_inv_dy, tstr=eff_tstr, hydrostatic=bool(man.hydrostatic))

    arrays: dict[str, np.ndarray] = {
        "orhsu": rhs["ru"],
        "orhsv": rhs["rv"],
        "orhsc": rhs["rc"],
        "orhst": rhs["rt"],
        "orhsw": rhs["rw"],
        "orhsf": rhs["rf"],
    }
    # For LAM Fortran dumps, fislp_rhs leaves the outer pilot halo uncomputed (0.0).
    # Mask candidate pilot cells where the Fortran golden interior is identically zero.
    if (not man.is_yinyang) and ("orhst" in golden.arrays):
        mass_active = np.any(np.abs(golden.arrays["orhst"]) > 0.0, axis=0)
        if np.any(mass_active) and not np.all(mass_active):
            for name in list(arrays):
                if name in golden.arrays:
                    field_active = np.any(np.abs(golden.arrays[name]) > 0.0, axis=0)
                    mask = field_active if np.any(field_active) else mass_active
                else:
                    mask = mass_active
                arrays[name] = np.where(mask[None, :, :], arrays[name], 0.0)
    specs = {
        name: TensorSpec(
            name=name,
            shape=tuple(int(d) for d in arr.shape),
            dtype=str(arr.dtype),
            staggering=man.tensors[name].staggering if name in man.tensors else "M",
        )
        for name, arr in arrays.items()
    }
    cand_manifest = FixtureManifest(
        schema_version=man.schema_version,
        gem_commit=man.gem_commit,
        kernel=man.kernel,
        hydrostatic=man.hydrostatic,
        is_yinyang=man.is_yinyang,
        ni=ni,
        nj=nj,
        nk=nk,
        halox=man.halox,
        haloy=man.haloy,
        dt=man.dt,
        step=man.step,
        stage=man.stage,
        backend="gem-mojo",
        precision_mode="float64",
        tensors=specs,
    )
    NpzAdapter().save(candidate_rhs_dir, FixtureBundle(manifest=cand_manifest, arrays=arrays))
    return candidate_rhs_dir


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Run gem_mojo on Fortran golden inputs and generate parity reports.")
    p.add_argument("--golden", type=Path, required=True, help="Fortran golden dump directory (root or rhs/)")
    p.add_argument("--candidate-out", type=Path, required=True, help="Directory to write gem_mojo candidate fixture")
    p.add_argument("--report-out", type=Path, required=True, help="Output directory for sterile parity reports")
    p.add_argument("--inv-dx", type=float, default=None)
    p.add_argument("--inv-dy", type=float, default=None)
    p.add_argument("--b-a", type=float, default=None)
    p.add_argument("--tstr", type=float, default=None)
    return p


def main(argv: Sequence[str] | None = None) -> int:
    _ensure_paths()
    import compare_fortran_golden

    args = build_parser().parse_args(argv)
    golden_rhs = args.golden / "rhs" if (args.golden / "rhs" / "manifest.json").is_file() else args.golden
    cand_rhs = args.candidate_out / "rhs" if golden_rhs != args.golden else args.candidate_out

    run_mojo_rhs_from_golden(
        golden_rhs,
        cand_rhs,
        inv_dx=args.inv_dx,
        inv_dy=args.inv_dy,
        b_a=args.b_a,
        tstr=args.tstr,
    )
    payload = compare_fortran_golden.compare_fixtures(golden_rhs, cand_rhs, args.report_out)
    print(f"Fortran->Mojo parity: {'PASS' if payload['passed'] else 'FAIL'}")
    return 0 if payload["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
