#!/usr/bin/env python3
"""Sterile Stage 3 GPU vs. CPU Mojo benchmark suite (medium + gdps grids).

Measures end-to-end latency (including host<->device transfer) and speedup of
the 4 Stage 3 MAX 26.7 GPU kernels against the compiled CPU Mojo kernels at
OMP_NUM_THREADS=NCPUS, emitting sterile bench_report.md and bench_results.json.
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np


GRID_PRESETS: dict[str, tuple[int, int, int, int]] = {
    "small": (16, 32, 32, 8),
    "medium": (40, 64, 64, 16),
    "gdps": (80, 128, 256, 16),
}


def _ensure_paths() -> None:
    repo = Path(__file__).resolve().parents[2]
    for p in (repo / "gem_mojo" / "src", repo / "validation"):
        sp = str(p)
        if sp not in sys.path:
            sys.path.insert(0, sp)


def _time_ms(fn: Callable[[], Any], iters: int) -> float:
    fn()  # warmup
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    return (time.perf_counter() - t0) * 1000.0 / float(iters)


def run_gpu_bench(grids: Sequence[str], iters: int, out_dir: Path) -> dict[str, Any]:
    _ensure_paths()
    from gem_mojo._mojo import get_kernels
    from gem_mojo.diffusion import apply_horizontal_diffusion, cartesian_geom, diffusion_params_from_lnr
    from gem_mojo.fislh import matvec_hlt_15pt
    from gem_mojo.fislp import FISLPState, fislp_rhs
    from gem_mojo.gpu import (
        gpu_available,
        gpu_diag_fip,
        gpu_diag_mu,
        gpu_fislp_rhs,
        gpu_hzd_del2n,
        gpu_matvec_hlt_15pt,
        gpu_matvec_p,
        gpu_tricubic_batched_3d,
    )
    from gem_mojo.grid import build_vertical_grid_fislp, build_vertical_operators_fislp, diag_fip, diag_mu
    from gem_mojo.solver import matvec_p

    if not gpu_available():
        raise RuntimeError(
            "No compatible MAX GPU accelerator active. "
            "Run on a GPU compute node (driver >= 580 or set MODULAR_NVPTX_COMPILER_PATH)."
        )

    rows: list[dict[str, Any]] = []
    steady_reps = 10
    for gname in grids:
        nk, nj, ni, n_tracers = GRID_PRESETS[gname]
        rng = np.random.default_rng(123)
        vg = build_vertical_grid_fislp(np.geomspace(1e-2, 0.99, nk))
        vops = build_vertical_operators_fislp(vg, dt=10.0, b_a=0.6, hydrostatic=False)

        s = rng.normal(0.0, 1e-3, (nj, ni))
        sl = np.zeros_like(s)
        t = 240.0 + rng.normal(0.0, 5.0, (nk, nj, ni))
        q = rng.normal(0.0, 1e-4, (nk + 1, nj, ni))
        fis0 = rng.uniform(0.0, 5000.0, (nj, ni))
        p = rng.normal(0.0, 1.0, (nk, nj, ni))
        stencil = rng.normal(0.0, 0.1, (nk, nj, ni, 15))
        geom = cartesian_geom(nj, 1000.0, 1000.0)
        hzd_coef, hzd_niter = diffusion_params_from_lnr(lnr=0.1, pwr=4, dx=1000.0, dy=1000.0)
        hzd_coef_arr = np.full(nk, hzd_coef, dtype=np.float64)

        st = FISLPState(
            u=rng.normal(0.0, 5.0, (nk, nj, ni)),
            v=rng.normal(0.0, 5.0, (nk, nj, ni)),
            w=rng.normal(0.0, 0.2, (nk, nj, ni)),
            t=t,
            zd=rng.normal(0.0, 1e-4, (nk, nj, ni)),
            s=s,
            sl=sl,
            q=q,
            fis0=fis0,
        )
        fip_pre = diag_fip(vg, s, sl, t, q, fis0, tstr=240.0, hydrostatic=False)
        mu_pre = diag_mu(vg, q, s, sl)

        nj_ext, ni_ext = nj + 6, ni + 6
        src = rng.normal(0.0, 1.0, (n_tracers, nk, nj_ext, ni_ext))
        px = rng.uniform(1.5, ni_ext - 3.5, (nk, nj, ni))
        py = rng.uniform(1.5, nj_ext - 3.5, (nk, nj, ni))
        pz = rng.uniform(0.2, nk - 1.2, (nk, nj, ni))
        z_lev = np.cumsum(np.linspace(0.5, 1.5, nk))

        cpu_tri_out = np.empty((n_tracers, nk, nj, ni), dtype=np.float64)
        cpu_tri_fn = get_kernels().tricubic_batched_3d
        cases: list[tuple[str, Callable[[], Any], Callable[[], Any], Callable[[], Any] | None]] = [
            (
                "diag_fip",
                lambda: diag_fip(vg, s, sl, t, q, fis0, tstr=240.0, hydrostatic=False),
                lambda: gpu_diag_fip(vg, s, sl, t, q, fis0, tstr=240.0, hydrostatic=False),
                None,
            ),
            (
                "diag_mu",
                lambda: diag_mu(vg, q, s, sl),
                lambda: gpu_diag_mu(vg, q, s, sl, n_repeats=1),
                lambda: gpu_diag_mu(vg, q, s, sl, n_repeats=1 + steady_reps),
            ),
            (
                "tricubic_batched_3d",
                lambda: cpu_tri_fn(cpu_tri_out, src, px, py, pz, z_lev, (n_tracers, nk, nj, ni, nj_ext, ni_ext)),
                lambda: gpu_tricubic_batched_3d(src, px, py, pz, z_lev, n_repeats=1),
                lambda: gpu_tricubic_batched_3d(src, px, py, pz, z_lev, n_repeats=1 + steady_reps),
            ),
            (
                "matvec_p",
                lambda: matvec_p(p, vops, 1e-3, 1e-3),
                lambda: gpu_matvec_p(p, vops, 1e-3, 1e-3, n_repeats=1),
                lambda: gpu_matvec_p(p, vops, 1e-3, 1e-3, n_repeats=1 + steady_reps),
            ),
            (
                "matvec_hlt_15pt",
                lambda: matvec_hlt_15pt(p, stencil),
                lambda: gpu_matvec_hlt_15pt(p, stencil, n_repeats=1),
                lambda: gpu_matvec_hlt_15pt(p, stencil, n_repeats=1 + steady_reps),
            ),
            (
                "hzd_del2n",
                lambda: apply_horizontal_diffusion(p, pwr=4, coef=hzd_coef, niter=hzd_niter, geom=geom),
                lambda: gpu_hzd_del2n(p, geom, hzd_coef_arr, pwr=4, niter=hzd_niter),
                None,
            ),
            (
                "fislp_rhs",
                lambda: fislp_rhs(st, vg, vops, 1e-3, 1e-3, tstr=240.0, hydrostatic=False),
                lambda: gpu_fislp_rhs(
                    st, vg, vops, 1e-3, 1e-3, tstr=240.0, hydrostatic=False,
                    fip=fip_pre, mu=mu_pre, n_repeats=1,
                ),
                lambda: gpu_fislp_rhs(
                    st, vg, vops, 1e-3, 1e-3, tstr=240.0, hydrostatic=False,
                    fip=fip_pre, mu=mu_pre, n_repeats=1 + steady_reps,
                ),
            ),
        ]
        for kname, cpu_fn, gpu_fn, gpu_rep_fn in cases:
            cpu_ms = _time_ms(cpu_fn, iters)
            gpu_ms = _time_ms(gpu_fn, iters)
            gpu_res_ms: float | None = None
            if gpu_rep_fn is not None:
                gpu_rep_ms = _time_ms(gpu_rep_fn, max(1, iters // 2))
                gpu_res_ms = max(1e-4, (gpu_rep_ms - gpu_ms) / float(steady_reps))
            rows.append(
                {
                    "grid": gname,
                    "shape": f"{nk}x{nj}x{ni}",
                    "kernel": kname,
                    "cpu_mojo_ms": round(cpu_ms, 4),
                    "gpu_mojo_ms": round(gpu_ms, 4),
                    "gpu_resident_ms": round(gpu_res_ms, 4) if gpu_res_ms is not None else None,
                    "speedup_e2e": round(cpu_ms / gpu_ms, 2),
                    "speedup_resident": round(cpu_ms / gpu_res_ms, 2) if gpu_res_ms is not None else None,
                }
            )

    payload = {
        "meta": {
            "grids": list(grids),
            "iters": int(iters),
            "steady_reps": steady_reps,
            "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "platform": f"{platform.system().lower()}-{platform.machine()}",
            "sterile": True,
        },
        "results": rows,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "bench_results.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    lines = [
        "# GEM-Mojo Stage 3 GPU vs. CPU Mojo Benchmark",
        "",
        f"- Grids: {', '.join(grids)}",
        f"- Iterations: {iters} (steady-state device-resident delta over {steady_reps} launches)",
        f"- Timestamp (UTC): {payload['meta']['timestamp_utc']}",
        f"- Platform: {payload['meta']['platform']}",
        "",
        "| Grid | Shape | Kernel | CPU Mojo ms | GPU E2E ms | GPU Resident ms | Speedup (E2E) | Speedup (Resident) |",
        "| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in rows:
        res_ms_s = f"{r['gpu_resident_ms']:.4f}" if r["gpu_resident_ms"] is not None else "—"
        res_sp_s = f"{r['speedup_resident']:.2f}x" if r["speedup_resident"] is not None else "—"
        lines.append(
            f"| `{r['grid']}` | {r['shape']} | `{r['kernel']}` | "
            f"{r['cpu_mojo_ms']:.4f} | {r['gpu_mojo_ms']:.4f} | {res_ms_s} | "
            f"{r['speedup_e2e']:.2f}x | {res_sp_s} |"
        )
    (out_dir / "bench_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return payload


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Run sterile Stage 3 GPU vs. CPU Mojo benchmarks.")
    p.add_argument("--grids", default="medium,gdps", help="comma-separated grid presets (small|medium|gdps)")
    p.add_argument("--iters", type=int, default=5)
    p.add_argument("--out", type=Path, required=True)
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    grids = [g.strip() for g in args.grids.split(",") if g.strip()]
    run_gpu_bench(grids, args.iters, args.out)
    print("Wrote GPU bench_report.md and bench_results.json (sterile mode)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
