"""Full Phase 1-6 thread-scaling benchmark with Markdown/JSON scoreboard.

Sweeps OMP_NUM_THREADS so Mojo kernels honour `_effective_workers()` on PBS
Pro nodes. When compiled Mojo kernels are unavailable, each kernel uses a
float64 NumPy path. CLI:

    python scripts/bench_full_suite.py --grid small|medium|gdps \\
        --threads 1,4,8,16,32 --iters N --out DIR
"""

from __future__ import annotations

import argparse
import json
import math
import os
import platform
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Optional, Sequence

import numpy as np

KERNEL_NAMES: tuple[str, ...] = (
    "diag_fip",
    "diag_mu",
    "tricubic_batched_3d",
    "matvec_p",
    "solve_helmholtz_direct",
    "fislp_rhs",
    "apply_horizontal_diffusion",
    "yyg_exchange_scalar",
    "matvec_hlt_15pt",
)

GRID_PRESETS: dict[str, dict[str, float | int]] = {
    "small": {
        "nk": 8,
        "nj": 16,
        "ni": 16,
        "n_tracers": 4,
        "hx": 2,
        "hy": 2,
        "yy_ni": 20,
        "yy_nj": 16,
        "dx": 1.0e4,
        "dy": 1.0e4,
    },
    "medium": {
        "nk": 40,
        "nj": 64,
        "ni": 64,
        "n_tracers": 16,
        "hx": 3,
        "hy": 3,
        "yy_ni": 48,
        "yy_nj": 32,
        "dx": 1.0e4,
        "dy": 1.0e4,
    },
    "gdps": {
        "nk": 80,
        "nj": 256,
        "ni": 256,
        "n_tracers": 64,
        "hx": 4,
        "hy": 4,
        "yy_ni": 90,
        "yy_nj": 60,
        "dx": 1.0e4,
        "dy": 1.0e4,
    },
}

DEFAULT_THREADS = "1,4,8,16,32"
_THREAD_ENV = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
)
_MOJO_MARKERS = (
    "diag_fip_fislp",
    "diag_mu_fislp",
    "tricubic_batched_3d",
    "matvec_p_periodic",
)


def _repo_paths() -> tuple[Path, Path, Path]:
    gem_mojo = Path(__file__).resolve().parents[1]
    repo = gem_mojo.parent
    return repo, gem_mojo, gem_mojo / "src"


def ensure_sys_path() -> None:
    repo, _gem_mojo, src = _repo_paths()
    for path in (str(src), str(repo / "validation")):
        if path not in sys.path:
            sys.path.insert(0, path)


def parse_threads(spec: str) -> list[int]:
    values: list[int] = []
    for token in spec.split(","):
        token = token.strip()
        if not token:
            continue
        n = int(token)
        if n < 1:
            raise ValueError(f"thread count must be >= 1, got {n}")
        values.append(n)
    if not values:
        raise ValueError("at least one thread count is required")
    return values


def compiled_mojo_kernels_ready() -> bool:
    """True only when the compiled extension exports the Phase 1-2 entry points."""
    ensure_sys_path()
    try:
        from gem_mojo._mojo import get_kernels

        kernels = get_kernels()
    except Exception:
        return False
    return all(callable(getattr(kernels, name, None)) for name in _MOJO_MARKERS)


def _apply_thread_env(n_threads: int) -> dict[str, Optional[str]]:
    previous = {key: os.environ.get(key) for key in _THREAD_ENV}
    value = str(int(n_threads))
    for key in _THREAD_ENV:
        os.environ[key] = value
    return previous


def _restore_thread_env(previous: dict[str, Optional[str]]) -> None:
    for key, value in previous.items():
        if value is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = value


def _lagrange4_uniform(t: np.ndarray) -> np.ndarray:
    tm1 = t - 1.0
    tm2 = t - 2.0
    tp1 = t + 1.0
    w = np.empty(t.shape + (4,), dtype=np.float64)
    w[..., 0] = -t * tm1 * tm2 / 6.0
    w[..., 1] = tp1 * tm1 * tm2 / 2.0
    w[..., 2] = -tp1 * t * tm2 / 2.0
    w[..., 3] = tp1 * t * tm1 / 6.0
    return w


def _lagrange4_nonuniform(
    z: np.ndarray, z0: np.ndarray, z1: np.ndarray, z2: np.ndarray, z3: np.ndarray
) -> np.ndarray:
    dz0 = z - z0
    dz1 = z - z1
    dz2 = z - z2
    dz3 = z - z3
    w = np.empty(z.shape + (4,), dtype=np.float64)
    w[..., 0] = (dz1 * dz2 * dz3) / ((z0 - z1) * (z0 - z2) * (z0 - z3))
    w[..., 1] = (dz0 * dz2 * dz3) / ((z1 - z0) * (z1 - z2) * (z1 - z3))
    w[..., 2] = (dz0 * dz1 * dz3) / ((z2 - z0) * (z2 - z1) * (z2 - z3))
    w[..., 3] = (dz0 * dz1 * dz2) / ((z3 - z0) * (z3 - z1) * (z3 - z2))
    return w


def tricubic_batched_3d_numpy(
    fields_ext: np.ndarray,
    px: np.ndarray,
    py: np.ndarray,
    pz: np.ndarray,
    z_levels: np.ndarray,
) -> np.ndarray:
    """Float64 NumPy tricubic matching gem_mojo_kernels.advection indexing."""
    src = np.ascontiguousarray(fields_ext, dtype=np.float64)
    squeeze = src.ndim == 3
    if squeeze:
        src = src[None, ...]
    if src.ndim != 4:
        raise ValueError(f"fields_ext must be 3D or 4D, got {src.shape}")
    px64 = np.ascontiguousarray(px, dtype=np.float64)
    py64 = np.ascontiguousarray(py, dtype=np.float64)
    pz64 = np.ascontiguousarray(pz, dtype=np.float64)
    z_lev = np.ascontiguousarray(z_levels, dtype=np.float64)
    n_fields, nk, nj_ext, ni_ext = src.shape
    _, nj, ni = px64.shape

    ix = np.clip(np.floor(px64).astype(np.int64), 1, ni_ext - 3)
    iy = np.clip(np.floor(py64).astype(np.int64), 1, nj_ext - 3)
    iz = np.clip(np.floor(pz64).astype(np.int64), 0, nk - 2)
    wx = _lagrange4_uniform(px64 - ix.astype(np.float64))
    wy = _lagrange4_uniform(py64 - iy.astype(np.float64))
    tz = pz64 - iz.astype(np.float64)
    z_cubic = (iz >= 1) & (iz <= nk - 3)

    iz_c = np.clip(iz, 1, max(nk - 3, 1))
    z_phys = z_lev[iz_c] + tz * (z_lev[np.minimum(iz_c + 1, nk - 1)] - z_lev[iz_c])
    wz_cub = _lagrange4_nonuniform(
        z_phys,
        z_lev[np.maximum(iz_c - 1, 0)],
        z_lev[iz_c],
        z_lev[np.minimum(iz_c + 1, nk - 1)],
        z_lev[np.minimum(iz_c + 2, nk - 1)],
    )
    wz = np.zeros(pz64.shape + (4,), dtype=np.float64)
    wz[..., 1] = 1.0 - tz
    wz[..., 2] = tz
    wz = np.where(z_cubic[..., None], wz_cub, wz)
    k_base = np.where(z_cubic, iz - 1, iz)

    out = np.zeros((n_fields, nk, nj, ni), dtype=np.float64)
    x0 = ix - 1
    y0 = iy - 1
    for kz in range(4):
        kk = np.clip(k_base + kz, 0, nk - 1)
        for ky in range(4):
            jj = y0 + ky
            row = np.zeros((n_fields, nk, nj, ni), dtype=np.float64)
            for kx in range(4):
                ii = x0 + kx
                gathered = src[:, kk, jj, ii]
                row += wx[..., kx] * gathered
            out += wz[..., kz] * wy[..., ky] * row
    return out[0] if squeeze else out


def _time_call(fn: Callable[[], Any], n_iters: int) -> tuple[float, Any]:
    result = fn()
    t0 = time.perf_counter()
    for _ in range(n_iters):
        result = fn()
    elapsed = time.perf_counter() - t0
    if not math.isfinite(elapsed) or elapsed <= 0.0:
        elapsed = 1.0e-9
    return (elapsed / float(n_iters)) * 1.0e3, result


def _mcells_per_s(n_cells: int, ms: float) -> float:
    return float(n_cells) / (ms * 1.0e3)


@dataclass
class KernelCase:
    name: str
    phase: int
    n_cells: int
    candidate: Callable[[], Any]
    numpy_ref: Callable[[], Any]
    backend: str


@dataclass
class BenchRecord:
    kernel: str
    phase: int
    threads: int
    backend: str
    ms: float
    mcells_per_s: float
    numpy_ms: float
    speedup_vs_numpy: float
    n_cells: int

    def as_dict(self) -> dict[str, Any]:
        return {
            "kernel": self.kernel,
            "phase": self.phase,
            "threads": self.threads,
            "backend": self.backend,
            "ms": self.ms,
            "mcells_per_s": self.mcells_per_s,
            "numpy_ms": self.numpy_ms,
            "speedup_vs_numpy": self.speedup_vs_numpy,
            "n_cells": self.n_cells,
        }


def _build_cases(grid_name: str, mojo_ready: bool) -> tuple[list[KernelCase], dict[str, Any]]:
    ensure_sys_path()
    from gem_mojo.advection import advect_fields_tricubic, pad_periodic_halo
    from gem_mojo.diffusion import _del2n_numpy, apply_horizontal_diffusion, cartesian_geom
    from gem_mojo.fislh import _matvec_hlt_numpy, matvec_hlt_15pt, pack_helmholtz_stencil15
    from gem_mojo.fislp import FISLPState, _numpy_rhs, fislp_rhs
    from gem_mojo.solver import _matvec_p_numpy, matvec_p, solve_helmholtz_direct
    from gem_mojo.yinyang import (
        _exchange_scalar_numpy,
        build_yinyang_stencils,
        yyg_exchange_scalar,
    )
    from gem_val.canonical.fislp_step import solve_helmholtz_direct_periodic
    from gem_val.canonical.grid_spec import (
        build_vertical_grid_fislp,
        build_vertical_operators_fislp,
        diag_fip_fislp,
        diag_mu_fislp,
    )

    preset = GRID_PRESETS[grid_name]
    nk = int(preset["nk"])
    nj = int(preset["nj"])
    ni = int(preset["ni"])
    n_tracers = int(preset["n_tracers"])
    hx = int(preset["hx"])
    hy = int(preset["hy"])
    yy_ni = int(preset["yy_ni"])
    yy_nj = int(preset["yy_nj"])
    dx = float(preset["dx"])
    dy = float(preset["dy"])
    inv_dx = 1.0 / dx
    inv_dy = 1.0 / dy
    n_cells = nk * nj * ni

    hyb = np.geomspace(1.0e-3, 0.995, nk)
    vg = build_vertical_grid_fislp(hyb, rcoef1=1.0, rcoef2=2.0)
    vops = build_vertical_operators_fislp(vg, dt=300.0, b_a=0.6, hydrostatic=False)

    rng = np.random.default_rng(2026)
    s = rng.normal(0.0, 0.02, (nj, ni)).astype(np.float64)
    sl = np.zeros((nj, ni), dtype=np.float64)
    t = 240.0 + rng.normal(0.0, 8.0, (nk, nj, ni))
    q = rng.normal(0.0, 1.0e-3, (nk + 1, nj, ni))
    fis0 = rng.uniform(0.0, 500.0, (nj, ni))
    field = rng.normal(0.0, 1.0, (nk, nj, ni)).astype(np.float64)
    st = FISLPState(
        u=rng.normal(0.0, 2.0, (nk, nj, ni)),
        v=rng.normal(0.0, 2.0, (nk, nj, ni)),
        w=rng.normal(0.0, 0.05, (nk, nj, ni)),
        t=t,
        zd=rng.normal(0.0, 1.0e-4, (nk, nj, ni)),
        s=s,
        sl=sl,
        q=q,
        fis0=fis0,
    )

    z_lev = np.log(np.geomspace(1.0e-3, 0.995, nk)).astype(np.float64)
    tracers = rng.uniform(0.0, 1.0, (n_tracers, nk, nj, ni)).astype(np.float64)
    tracers_ext = pad_periodic_halo(tracers, hx, hy)
    px = rng.uniform(hx + 0.5, hx + ni - 1.5, (nk, nj, ni))
    py = rng.uniform(hy + 0.5, hy + nj - 1.5, (nk, nj, ni))
    pz = rng.uniform(1.0, max(nk - 2.0, 1.05), (nk, nj, ni))

    geom = cartesian_geom(nj, dx, dy)
    hzd_coef = np.full(nk, 1.0e-3, dtype=np.float64)
    stencil15 = pack_helmholtz_stencil15(vops.lz_matrix, inv_dx, inv_dy, nj, ni)
    yy_st = build_yinyang_stencils(ni=yy_ni, nj=yy_nj, pil_w=3, pil_e=3, pil_s=3, pil_n=3)
    yy_field = rng.normal(0.0, 1.0, (2, nk, yy_nj, yy_ni)).astype(np.float64)
    yy_cells = 2 * nk * yy_nj * yy_ni
    tracer_cells = n_tracers * n_cells

    backend = "mojo" if mojo_ready else "numpy"

    if mojo_ready:
        from gem_mojo.grid import diag_fip as mojo_diag_fip
        from gem_mojo.grid import diag_mu as mojo_diag_mu

        def cand_fip() -> Any:
            return mojo_diag_fip(vg, s, sl, t, q, fis0, tstr=240.0, hydrostatic=False)

        def cand_mu() -> Any:
            return mojo_diag_mu(vg, q, s, sl)

        def cand_tricubic() -> Any:
            return advect_fields_tricubic(tracers_ext, px, py, pz, z_lev)
    else:

        def cand_fip() -> Any:
            return diag_fip_fislp(vg, s, sl, t, q, fis0, tstr=240.0, hydrostatic=False)

        def cand_mu() -> Any:
            return diag_mu_fislp(vg, q, s, sl)

        def cand_tricubic() -> Any:
            return tricubic_batched_3d_numpy(tracers_ext, px, py, pz, z_lev)

    def np_fip() -> Any:
        return diag_fip_fislp(vg, s, sl, t, q, fis0, tstr=240.0, hydrostatic=False)

    def np_mu() -> Any:
        return diag_mu_fislp(vg, q, s, sl)

    def np_tricubic() -> Any:
        return tricubic_batched_3d_numpy(tracers_ext, px, py, pz, z_lev)

    def cand_matvec() -> Any:
        return matvec_p(field, vops, inv_dx, inv_dy)

    def np_matvec() -> Any:
        return _matvec_p_numpy(field, vops.lz_matrix, inv_dx, inv_dy)

    def cand_sol() -> Any:
        return solve_helmholtz_direct(field, vops, inv_dx, inv_dy, method="fft")

    def np_sol() -> Any:
        return solve_helmholtz_direct_periodic(field, vops, inv_dx, inv_dy)

    def cand_rhs() -> Any:
        return fislp_rhs(st, vg, vops, inv_dx, inv_dy, tstr=240.0, hydrostatic=False)

    def np_rhs() -> Any:
        return _numpy_rhs(st, vg, vops, inv_dx, inv_dy, 240.0, False)

    def cand_hzd() -> Any:
        return apply_horizontal_diffusion(field, pwr=4, coef=hzd_coef, niter=1, dx=dx, dy=dy, geom=geom)

    def np_hzd() -> Any:
        return _del2n_numpy(field, geom, hzd_coef, dpwr=2, niter=1)

    def cand_yy() -> Any:
        return yyg_exchange_scalar(yy_field, yy_st, inplace=False)

    def np_yy() -> Any:
        out = np.array(yy_field, copy=True, dtype=np.float64)
        _exchange_scalar_numpy(out, yy_st)
        return out

    def cand_hlt() -> Any:
        return matvec_hlt_15pt(field, stencil15)

    def np_hlt() -> Any:
        return _matvec_hlt_numpy(field, stencil15)

    cases = [
        KernelCase("diag_fip", 1, (nk + 1) * nj * ni, cand_fip, np_fip, backend),
        KernelCase("diag_mu", 1, n_cells, cand_mu, np_mu, backend),
        KernelCase("tricubic_batched_3d", 2, tracer_cells, cand_tricubic, np_tricubic, backend),
        KernelCase("matvec_p", 3, n_cells, cand_matvec, np_matvec, backend),
        KernelCase("solve_helmholtz_direct", 3, n_cells, cand_sol, np_sol, "numpy"),
        KernelCase("fislp_rhs", 4, n_cells, cand_rhs, np_rhs, backend),
        KernelCase("apply_horizontal_diffusion", 4, n_cells, cand_hzd, np_hzd, backend),
        KernelCase("yyg_exchange_scalar", 5, yy_cells, cand_yy, np_yy, backend),
        KernelCase("matvec_hlt_15pt", 6, n_cells, cand_hlt, np_hlt, backend),
    ]
    meta = {
        "grid": grid_name,
        "nk": nk,
        "nj": nj,
        "ni": ni,
        "n_tracers": n_tracers,
        "yy_nj": yy_nj,
        "yy_ni": yy_ni,
        "n_cells": n_cells,
        "mojo_kernels": mojo_ready,
        "backend": backend,
    }
    return cases, meta


def _assert_finite_result(name: str, result: Any) -> None:
    arrays: list[np.ndarray] = []
    if isinstance(result, dict):
        arrays.extend(np.asarray(v) for v in result.values())
    elif isinstance(result, (tuple, list)):
        arrays.extend(np.asarray(v) for v in result)
    else:
        arrays.append(np.asarray(result))
    for arr in arrays:
        if arr.dtype.kind not in "fc":
            continue
        if not np.isfinite(arr).all():
            raise RuntimeError(f"{name} produced non-finite values")


def _platform_label(sterile: bool) -> str:
    if sterile:
        sys_name = platform.system().lower() or "unknown"
        machine = platform.machine() or "unknown"
        return f"{sys_name}-{machine}"
    return platform.platform()


def run_suite(
    grid: str = "small",
    threads: Sequence[int] = (1, 4, 8, 16, 32),
    iters: int = 1,
    out_dir: Optional[Path] = None,
    sterile: bool = True,
) -> dict[str, Any]:
    if grid not in GRID_PRESETS:
        raise ValueError(f"unknown grid '{grid}' (use small|medium|gdps)")
    if iters < 1:
        raise ValueError("iters must be >= 1")

    mojo_ready = compiled_mojo_kernels_ready()
    cases, grid_meta = _build_cases(grid, mojo_ready)
    records: list[BenchRecord] = []
    previous_env = {key: os.environ.get(key) for key in _THREAD_ENV}

    try:
        for n_threads in threads:
            _apply_thread_env(int(n_threads))
            numpy_ms: dict[str, float] = {}
            for case in cases:
                ms_np, ref = _time_call(case.numpy_ref, iters)
                _assert_finite_result(f"{case.name}/numpy", ref)
                numpy_ms[case.name] = ms_np
            for case in cases:
                ms, cand = _time_call(case.candidate, iters)
                _assert_finite_result(case.name, cand)
                speedup = numpy_ms[case.name] / ms
                records.append(
                    BenchRecord(
                        kernel=case.name,
                        phase=case.phase,
                        threads=int(n_threads),
                        backend=case.backend,
                        ms=ms,
                        mcells_per_s=_mcells_per_s(case.n_cells, ms),
                        numpy_ms=numpy_ms[case.name],
                        speedup_vs_numpy=speedup,
                        n_cells=case.n_cells,
                    )
                )
    finally:
        _restore_thread_env(previous_env)

    payload = {
        "meta": {
            **grid_meta,
            "iters": int(iters),
            "threads": [int(t) for t in threads],
            "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "platform": _platform_label(sterile),
            "sterile": bool(sterile),
            "python": sys.version.split()[0],
            "omp_num_threads_respected": True,
            "kernels": list(KERNEL_NAMES),
        },
        "results": [rec.as_dict() for rec in records],
    }
    if out_dir is not None:
        write_scoreboard(Path(out_dir), payload)
    return payload


def render_markdown(payload: dict[str, Any]) -> str:
    meta = payload["meta"]
    lines = [
        "# GEM-Mojo full-suite thread-scaling benchmark",
        "",
        f"- Grid: `{meta['grid']}` (nk={meta['nk']}, nj={meta['nj']}, ni={meta['ni']})",
        f"- Yin-Yang panel: nj={meta['yy_nj']}, ni={meta['yy_ni']}",
        f"- Tracers: {meta['n_tracers']}",
        f"- Iterations: {meta['iters']}",
        f"- Threads: {', '.join(str(t) for t in meta['threads'])}",
        f"- Backend: `{meta['backend']}` (compiled Mojo kernels: {meta['mojo_kernels']})",
        f"- Timestamp (UTC): {meta['timestamp_utc']}",
        f"- Platform: {meta['platform']}",
        "",
        "Mojo kernels cap workers with `_effective_workers()`, which reads `OMP_NUM_THREADS`.",
        "",
    ]
    by_thread: dict[int, list[dict[str, Any]]] = {}
    for row in payload["results"]:
        by_thread.setdefault(int(row["threads"]), []).append(row)

    for n_threads in meta["threads"]:
        lines.append(f"## OMP_NUM_THREADS={n_threads}")
        lines.append("")
        lines.append(
            "| Kernel | Phase | Backend | ms | Mcells/s | NumPy ms | Speedup vs NumPy |"
        )
        lines.append("| :--- | ---: | :--- | ---: | ---: | ---: | ---: |")
        for row in by_thread[int(n_threads)]:
            lines.append(
                f"| `{row['kernel']}` | {row['phase']} | {row['backend']} | "
                f"{row['ms']:.4f} | {row['mcells_per_s']:.3f} | "
                f"{row['numpy_ms']:.4f} | {row['speedup_vs_numpy']:.2f}x |"
            )
        lines.append("")
    return "\n".join(lines) + "\n"


def write_scoreboard(out_dir: Path, payload: dict[str, Any]) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "bench_results.json"
    md_path = out_dir / "bench_report.md"
    json_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    md_path.write_text(render_markdown(payload), encoding="utf-8")
    return md_path, json_path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Phase 1-6 GEM-Mojo thread-scaling benchmark suite",
    )
    parser.add_argument("--grid", choices=sorted(GRID_PRESETS), default="small")
    parser.add_argument("--threads", default=DEFAULT_THREADS, help="comma-separated OMP_NUM_THREADS sweep")
    parser.add_argument("--iters", type=int, default=3)
    parser.add_argument("--out", type=Path, default=None, help="output directory for bench_report.md and bench_results.json")
    parser.add_argument(
        "--sterile",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="omit host/kernel-specific details from reports (default: enabled)",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    ensure_sys_path()
    args = build_parser().parse_args(argv)
    threads = parse_threads(args.threads)
    out_dir = args.out
    if out_dir is None:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        out_dir = Path(__file__).resolve().parents[1] / "reports" / f"bench_{stamp}"
    payload = run_suite(
        grid=args.grid,
        threads=threads,
        iters=args.iters,
        out_dir=out_dir,
        sterile=args.sterile,
    )
    print(render_markdown(payload), end="")
    if args.sterile:
        print("Wrote bench_report.md and bench_results.json (sterile mode)")
    else:
        print(f"Wrote {out_dir / 'bench_report.md'}")
        print(f"Wrote {out_dir / 'bench_results.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
