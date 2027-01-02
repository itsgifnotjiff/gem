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
    from gem_mojo.fislh import matvec_hlt_15pt
    from gem_mojo.gpu import (
        gpu_available,
        gpu_diag_fip,
        gpu_matvec_hlt_15pt,
        gpu_matvec_p,
        gpu_tricubic_batched_3d,
    )
    from gem_mojo.grid import build_vertical_grid_fislp, build_vertical_operators_fislp, diag_fip
    from gem_mojo.solver import matvec_p

    if not gpu_available():
        raise RuntimeError(
            "No compatible MAX GPU accelerator active. "
            "Run on a GPU compute node (driver >= 580 or set MODULAR_NVPTX_COMPILER_PATH)."
        )

    rows: list[dict[str, Any]] = []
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

        nj_ext, ni_ext = nj + 6, ni + 6
        src = rng.normal(0.0, 1.0, (n_tracers, nk, nj_ext, ni_ext))
        px = rng.uniform(1.5, ni_ext - 3.5, (nk, nj, ni))
        py = rng.uniform(1.5, nj_ext - 3.5, (nk, nj, ni))
        pz = rng.uniform(0.2, nk - 1.2, (nk, nj, ni))
        z_lev = np.cumsum(np.linspace(0.5, 1.5, nk))

        cpu_tri_out = np.empty((n_tracers, nk, nj, ni), dtype=np.float64)
        cpu_tri_fn = get_kernels().tricubic_batched_3d
        cases = [
            (
                "diag_fip",
                lambda: diag_fip(vg, s, sl, t, q, fis0, tstr=240.0, hydrostatic=False),
                lambda: gpu_diag_fip(vg, s, sl, t, q, fis0, tstr=240.0, hydrostatic=False),
            ),
            (
                "tricubic_batched_3d",
                lambda: cpu_tri_fn(cpu_tri_out, src, px, py, pz, z_lev, (n_tracers, nk, nj, ni, nj_ext, ni_ext)),
                lambda: gpu_tricubic_batched_3d(src, px, py, pz, z_lev),
            ),
            (
                "matvec_p",
                lambda: matvec_p(p, vops, 1e-3, 1e-3),
                lambda: gpu_matvec_p(p, vops, 1e-3, 1e-3),
            ),
            (
                "matvec_hlt_15pt",
                lambda: matvec_hlt_15pt(p, stencil),
                lambda: gpu_matvec_hlt_15pt(p, stencil),
            ),
        ]
        for kname, cpu_fn, gpu_fn in cases:
            cpu_ms = _time_ms(cpu_fn, iters)
            gpu_ms = _time_ms(gpu_fn, iters)
            rows.append(
                {
                    "grid": gname,
                    "shape": f"{nk}x{nj}x{ni}",
                    "kernel": kname,
                    "cpu_mojo_ms": round(cpu_ms, 4),
                    "gpu_mojo_ms": round(gpu_ms, 4),
                    "speedup_gpu_vs_cpu": round(cpu_ms / gpu_ms, 2),
                }
            )

    payload = {
        "meta": {
            "grids": list(grids),
            "iters": int(iters),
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
        f"- Iterations: {iters}",
        f"- Timestamp (UTC): {payload['meta']['timestamp_utc']}",
        f"- Platform: {payload['meta']['platform']}",
        "",
        "| Grid | Shape | Kernel | CPU Mojo ms | GPU Mojo ms (incl. H2D/D2H) | Speedup (GPU vs CPU) |",
        "| :--- | :--- | :--- | ---: | ---: | ---: |",
    ]
    for r in rows:
        lines.append(
            f"| `{r['grid']}` | {r['shape']} | `{r['kernel']}` | "
            f"{r['cpu_mojo_ms']:.4f} | {r['gpu_mojo_ms']:.4f} | {r['speedup_gpu_vs_cpu']:.2f}x |"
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
