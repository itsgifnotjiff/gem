#!/usr/bin/env python3
"""Generate compact, sterile, deterministic canonical fixtures for offline contributors.

Creates three small NPZ + manifest.json bundles under `validation/fixtures/canonical/`:
  - fislp_bubble_rhs/         (FISL-P RHS reference outputs on a 12x6x8 warm-bubble state)
  - fislp_bubble_bac/         (FISL-P 1-step BAC reference outputs on the same state)
  - synthetic_initial_state/  (mock initial state + surface fields for Phase 6.3 / 7 offline dev)

Zero HPC, Fortran GEM, or operational FST data required.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Sequence

import numpy as np


def _ensure_validation_path() -> Path:
    repo = Path(__file__).resolve().parents[2]
    val_root = repo / "validation"
    if str(val_root) not in sys.path:
        sys.path.insert(0, str(val_root))
    return val_root


def generate_all(out_root: Path) -> list[Path]:
    _ensure_validation_path()
    from gem_val.canonical.fislp_step import (
        FISLPState,
        fislp_bac,
        fislp_nli,
        fislp_pre,
        fislp_rhs,
        solve_helmholtz_direct_periodic,
    )
    from gem_val.canonical.grid_spec import (
        build_vertical_grid_fislp,
        build_vertical_operators_fislp,
    )
    from gem_val.schema import FixtureBundle, FixtureManifest, NpzAdapter, TensorSpec

    nk, nj, ni = 12, 6, 8
    dt = 10.0
    inv_dx = 1.0e-3
    inv_dy = 1.0e-3
    tstr = 240.0

    hyb = np.geomspace(1.0e-2, 0.99, nk)
    vg = build_vertical_grid_fislp(hyb)
    vops = build_vertical_operators_fislp(vg, dt=dt, b_a=0.6, hydrostatic=False)

    # Deterministic warm-bubble perturbation on an isothermal rest state
    x = np.arange(ni, dtype=np.float64) - 0.5 * (ni - 1)
    y = np.arange(nj, dtype=np.float64) - 0.5 * (nj - 1)
    k = np.arange(nk, dtype=np.float64) - (nk * 0.6)
    kk, yy, xx = np.meshgrid(k, y, x, indexing="ij")

    u = np.zeros((nk, nj, ni), dtype=np.float64)
    v = np.zeros((nk, nj, ni), dtype=np.float64)
    w = np.zeros((nk, nj, ni), dtype=np.float64)
    t = tstr + 1.0 * np.exp(-((xx / 2.0) ** 2 + (yy / 2.0) ** 2 + (kk / 2.5) ** 2))
    zd = np.zeros((nk, nj, ni), dtype=np.float64)
    s = np.zeros((nj, ni), dtype=np.float64)
    sl = np.zeros((nj, ni), dtype=np.float64)
    q = np.zeros((nk + 1, nj, ni), dtype=np.float64)
    fis0 = 9.80616 * 50.0 * np.exp(-((xx[0] / 2.5) ** 2 + (yy[0] / 2.5) ** 2))

    st = FISLPState(u=u, v=v, w=w, t=t, zd=zd, s=s, sl=sl, q=q, fis0=fis0)
    rhs = fislp_rhs(st, vg, vops, inv_dx, inv_dy, tstr=tstr, hydrostatic=False)
    pre = fislp_pre(rhs, fis0, vg, vops, inv_dx, inv_dy, tstr=tstr)
    nl, rhs_sol = fislp_nli(st, pre["rc"], vg, vops, inv_dx, inv_dy, tstr=tstr, hydrostatic=False)
    lhs = solve_helmholtz_direct_periodic(rhs_sol, vops, inv_dx, inv_dy)
    st_next = fislp_bac(lhs, pre, nl, sl, fis0, vg, vops, inv_dx, inv_dy, tstr=tstr, hydrostatic=False)

    adapter = NpzAdapter()
    written: list[Path] = []

    def _save(sub: str, stage: str, arrays: dict[str, np.ndarray]) -> Path:
        dest = out_root / sub
        specs = {
            name: TensorSpec(
                name=name,
                shape=tuple(int(d) for d in arr.shape),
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
            ni=ni,
            nj=nj,
            nk=nk,
            halox=0,
            haloy=0,
            dt=dt,
            step=1,
            stage=stage,
            backend="canonical-python-oracle",
            precision_mode="float64",
            tensors=specs,
        )
        adapter.save(dest, FixtureBundle(manifest=manifest, arrays=arrays))
        return dest

    written.append(
        _save(
            "fislp_bubble_rhs",
            "RHS",
            {
                "ru": rhs["ru"],
                "rv": rhs["rv"],
                "rc": rhs["rc"],
                "rt": rhs["rt"],
                "rw": rhs["rw"],
                "rf": rhs["rf"],
            },
        )
    )
    written.append(
        _save(
            "fislp_bubble_bac",
            "BAC",
            {
                "u": st_next.u,
                "v": st_next.v,
                "w": st_next.w,
                "t": st_next.t,
                "zd": st_next.zd,
                "s": st_next.s,
                "q": st_next.q,
            },
        )
    )
    written.append(
        _save(
            "synthetic_initial_state",
            "INIT",
            {
                "hyb": hyb,
                "u": u,
                "v": v,
                "w": w,
                "t": t,
                "zd": zd,
                "s": s,
                "sl": sl,
                "q": q,
                "fis0": fis0,
            },
        )
    )
    return written


def main(argv: Sequence[str] | None = None) -> int:
    val_root = _ensure_validation_path()
    p = argparse.ArgumentParser(description="Generate sterile offline canonical fixtures.")
    p.add_argument("--out", type=Path, default=val_root / "fixtures" / "canonical")
    args = p.parse_args(argv)
    dirs = generate_all(args.out)
    print(f"Generated {len(dirs)} canonical fixture bundles")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
