"""Phase 2 microbenchmark: 64-tracer GEM-MACH batched 3D tricubic SL advection."""

from __future__ import annotations

import time
import numpy as np

import gem_mojo as gm


def main() -> None:
    n_tracers = 64
    nk, nj, ni = 80, 128, 128
    hx, hy = 4, 4
    z_lev = np.log(np.geomspace(1e-4, 0.997, nk))

    rng = np.random.default_rng(42)
    tracers_ext = rng.uniform(0.0, 1.0, (n_tracers, nk, nj + 2 * hy, ni + 2 * hx))
    px = rng.uniform(hx + 0.5, hx + ni - 1.5, (nk, nj, ni))
    py = rng.uniform(hy + 0.5, hy + nj - 1.5, (nk, nj, ni))
    pz = rng.uniform(1.0, nk - 2.0, (nk, nj, ni))

    # Warmup
    _ = gm.advect_fields_tricubic(tracers_ext, px, py, pz, z_lev)

    n_iters = 5
    t0 = time.perf_counter()
    for _ in range(n_iters):
        _ = gm.advect_fields_tricubic(tracers_ext, px, py, pz, z_lev)
    elapsed_ms = (time.perf_counter() - t0) / n_iters * 1e3
    total_pts = n_tracers * nk * nj * ni
    print(
        f"Batched 3D Tricubic SL: {n_tracers} tracers x ({nk}, {nj}, {ni}) "
        f"= {total_pts / 1e6:.1f}M points in {elapsed_ms:.2f} ms "
        f"({total_pts / (elapsed_ms * 1e3):.1f} Mpts/s)"
    )


if __name__ == "__main__":
    main()
