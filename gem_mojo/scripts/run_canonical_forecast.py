#!/usr/bin/env python3
"""Multi-step canonical FISL-P forecast driver and sterile scorecard generator.

Runs self-contained canonical multi-step forecasts through `gem_mojo.driver.run_forecast`
(Robert warm bubble + hydrostatic gravity-wave stability), verifies dry-air mass
conservation and numerical boundedness, and emits sterile Markdown + JSON scorecards
under `gem_mojo/reports/published/canonical_forecast/`.
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import numpy as np


def _ensure_paths() -> None:
    repo = Path(__file__).resolve().parents[2]
    for p in (repo / "gem_mojo" / "src", repo / "validation"):
        sp = str(p)
        if sp not in sys.path:
            sys.path.insert(0, sp)


def _warm_bubble_state(nk: int, nj: int, ni: int, tstr: float = 240.0) -> Any:
    from gem_mojo.fislp import FISLPState

    kk, jj, ii = np.meshgrid(
        np.arange(nk, dtype=np.float64),
        np.arange(nj, dtype=np.float64),
        np.arange(ni, dtype=np.float64),
        indexing="ij",
    )
    r2 = (
        ((ii - ni / 2.0) / (ni / 5.0)) ** 2
        + ((jj - nj / 2.0) / (nj / 5.0)) ** 2
        + ((kk - 0.7 * nk) / (nk / 4.0)) ** 2
    )
    t = tstr + 0.5 * np.exp(-r2)
    return FISLPState(
        u=np.zeros((nk, nj, ni), dtype=np.float64),
        v=np.zeros((nk, nj, ni), dtype=np.float64),
        w=np.zeros((nk, nj, ni), dtype=np.float64),
        t=t,
        zd=np.zeros((nk, nj, ni), dtype=np.float64),
        s=np.zeros((nj, ni), dtype=np.float64),
        sl=np.zeros((nj, ni), dtype=np.float64),
        q=np.zeros((nk + 1, nj, ni), dtype=np.float64),
        fis0=np.zeros((nj, ni), dtype=np.float64),
    )


def _gravity_wave_state(nk: int, nj: int, ni: int, tstr: float = 240.0) -> Any:
    from gem_mojo.fislp import FISLPState

    ii = np.arange(ni, dtype=np.float64)[None, None, :]
    wave = 0.25 * np.sin(2.0 * np.pi * ii / float(ni))
    t = np.broadcast_to(tstr + wave, (nk, nj, ni)).copy()
    return FISLPState(
        u=np.zeros((nk, nj, ni), dtype=np.float64),
        v=np.zeros((nk, nj, ni), dtype=np.float64),
        w=np.zeros((nk, nj, ni), dtype=np.float64),
        t=t,
        zd=np.zeros((nk, nj, ni), dtype=np.float64),
        s=np.zeros((nj, ni), dtype=np.float64),
        sl=np.zeros((nj, ni), dtype=np.float64),
        q=np.zeros((nk + 1, nj, ni), dtype=np.float64),
        fis0=np.zeros((nj, ni), dtype=np.float64),
    )


def run_canonical_suite(n_steps: int, out_dir: Path) -> dict[str, Any]:
    _ensure_paths()
    from gem_mojo._mojo import mojo_available
    from gem_mojo.driver import DynStepConfig, run_forecast
    if mojo_available():
        from gem_mojo.grid import build_vertical_grid_fislp, build_vertical_operators_fislp
    else:
        from gem_val.canonical.grid_spec import (
            build_vertical_grid_fislp,
            build_vertical_operators_fislp,
        )

    nk, nj, ni = 12, 16, 16
    hyb = np.geomspace(1.0e-2, 0.99, nk)
    inv_dx = 1.0e-3
    inv_dy = 1.0e-3

    cases = [
        (
            "robert_warm_bubble_nh",
            _warm_bubble_state(nk, nj, ni),
            DynStepConfig(
                dt=5.0, b_a=0.6, tstr=240.0, hydrostatic=False,
                schm_itcn=2, schm_itnlh=2, solver_mode="direct",
                enable_advection=False, enable_hzd=True, hzd_pwr=4, hzd_lnr=0.05,
                enable_psadj=True,
            ),
        ),
        (
            "hydrostatic_gravity_wave",
            _gravity_wave_state(nk, nj, ni),
            DynStepConfig(
                dt=10.0, b_a=0.6, tstr=240.0, hydrostatic=True,
                schm_itcn=2, schm_itnlh=2, solver_mode="direct",
                enable_advection=False, enable_hzd=True, hzd_pwr=4, hzd_lnr=0.05,
                enable_psadj=True,
            ),
        ),
    ]

    area_mask = np.ones((nj, ni), dtype=np.float64)
    results: list[dict[str, Any]] = []
    all_passed = True
    for name, st0, cfg in cases:
        vg = build_vertical_grid_fislp(hyb)
        vops = build_vertical_operators_fislp(vg, dt=cfg.dt, b_a=cfg.b_a, hydrostatic=cfg.hydrostatic)
        t0 = time.perf_counter()
        st_end, diags = run_forecast(
            st0, n_steps, vg, vops, inv_dx, inv_dy, area_mask, cfg
        )
        wall_ms = (time.perf_counter() - t0) * 1000.0

        max_mass_drift = max(abs(d.dry_air_mass_rel_drift) for d in diags)
        max_u = max(d.max_abs_u for d in diags)
        max_w = max(d.max_abs_w for d in diags)
        t_min = min(d.t_min for d in diags)
        t_max = max(d.t_max for d in diags)
        finite = bool(
            np.all(np.isfinite(st_end.u))
            and np.all(np.isfinite(st_end.t))
            and np.all(np.isfinite(st_end.s))
        )
        passed = finite and (max_mass_drift < 1.0e-12) and (t_min > 100.0) and (t_max < 400.0)
        all_passed = all_passed and passed
        results.append(
            {
                "case": name,
                "shape": f"{nk}x{nj}x{ni}",
                "steps": int(n_steps),
                "dt_s": float(cfg.dt),
                "hydrostatic": bool(cfg.hydrostatic),
                "passed": passed,
                "max_mass_rel_drift": float(f"{max_mass_drift:.3e}"),
                "max_abs_u": round(float(max_u), 4),
                "max_abs_w": round(float(max_w), 4),
                "t_range_k": [round(float(t_min), 3), round(float(t_max), 3)],
                "wall_ms": round(wall_ms, 2),
            }
        )

    payload = {
        "meta": {
            "backend": "mojo" if mojo_available() else "numpy-pydev",
            "n_steps": int(n_steps),
            "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "platform": f"{platform.system().lower()}-{platform.machine()}",
            "sterile": True,
        },
        "passed": all_passed,
        "cases": results,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "scorecard.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    lines = [
        "# GEM-Mojo Multi-Step Canonical Forecast Scorecard",
        "",
        f"- Backend: `{payload['meta']['backend']}`",
        f"- Steps: {n_steps}",
        f"- Overall: **{'PASS' if all_passed else 'FAIL'}**",
        f"- Timestamp (UTC): {payload['meta']['timestamp_utc']}",
        f"- Platform: {payload['meta']['platform']}",
        "",
        "| Case | Shape | dt (s) | Hydrostatic | Max Mass Rel Drift | Max |u| (m/s) | Max |w| (m/s) | T Range (K) | Status |",
        "| :--- | :--- | ---: | :--- | ---: | ---: | ---: | :--- | :--- |",
    ]
    for r in results:
        lines.append(
            f"| `{r['case']}` | {r['shape']} | {r['dt_s']:.1f} | {r['hydrostatic']} | "
            f"{r['max_mass_rel_drift']:.2e} | {r['max_abs_u']:.4f} | {r['max_abs_w']:.4f} | "
            f"{r['t_range_k'][0]:.2f}–{r['t_range_k'][1]:.2f} | {'PASS' if r['passed'] else 'FAIL'} |"
        )
    (out_dir / "scorecard.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return payload


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Run multi-step canonical FISL-P forecasts and write sterile scorecards.")
    p.add_argument("--steps", type=int, default=20)
    p.add_argument(
        "--out",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "reports" / "published" / "canonical_forecast",
    )
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    payload = run_canonical_suite(args.steps, args.out)
    print(f"Canonical forecast scorecard: {'PASS' if payload['passed'] else 'FAIL'}")
    return 0 if payload["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
