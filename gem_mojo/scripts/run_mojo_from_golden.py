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


def run_mojo_rhs_from_golden(
    golden_rhs_dir: Path,
    candidate_rhs_dir: Path,
    hyb: np.ndarray | None = None,
    inv_dx: float = 1.0e-3,
    inv_dy: float = 1.0e-3,
    b_a: float = 0.6,
    tstr: float = 240.0,
) -> Path:
    """Run gem_mojo fislp_rhs on Fortran-dumped input tensors and write candidate fixture."""
    _ensure_paths()
    from gem_mojo.fislp import FISLPState, fislp_rhs
    from gem_mojo.grid import build_vertical_grid_fislp, build_vertical_operators_fislp
    from gem_val.schema import FixtureBundle, FixtureManifest, NpzAdapter, TensorSpec, auto_load_fixture

    golden = auto_load_fixture(golden_rhs_dir)
    man = golden.manifest
    nk, nj, ni = int(man.nk), int(man.nj), int(man.ni)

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

    if hyb is None:
        hyb_arr = np.geomspace(1.0e-2, 0.99, nk)
    else:
        hyb_arr = np.asarray(hyb, dtype=np.float64)

    vg = build_vertical_grid_fislp(hyb_arr)
    vops = build_vertical_operators_fislp(vg, dt=float(man.dt), b_a=b_a, hydrostatic=bool(man.hydrostatic))
    st = FISLPState(u=u, v=v, w=w, t=t, zd=zd, s=s, sl=sl, q=q, fis0=fis0)
    rhs = fislp_rhs(st, vg, vops, inv_dx=inv_dx, inv_dy=inv_dy, tstr=tstr, hydrostatic=bool(man.hydrostatic))

    arrays: dict[str, np.ndarray] = {
        "orhsu": rhs["ru"],
        "orhsv": rhs["rv"],
        "orhsc": rhs["rc"],
        "orhst": rhs["rt"],
        "orhsw": rhs["rw"],
        "orhsf": rhs["rf"],
    }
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
    p.add_argument("--inv-dx", type=float, default=1.0e-3)
    p.add_argument("--inv-dy", type=float, default=1.0e-3)
    p.add_argument("--b-a", type=float, default=0.6)
    p.add_argument("--tstr", type=float, default=240.0)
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
