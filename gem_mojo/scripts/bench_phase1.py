"""Phase 1 microbenchmark: Mojo diag_fip & diag_mu vs pure-NumPy reference."""

from __future__ import annotations

import time
import numpy as np

import gem_mojo as gm
from gem_val.canonical import grid_spec as ref_spec


def main() -> None:
    nk, nj, ni = 80, 256, 256
    hyb = np.geomspace(1e-4, 0.997, nk)
    vg_m = gm.build_vertical_grid_fislp(hyb, rcoef1=3.0, rcoef2=15.0)
    vg_r = ref_spec.build_vertical_grid_fislp(hyb, rcoef1=3.0, rcoef2=15.0)

    rng = np.random.default_rng(0)
    s = rng.normal(0.0, 0.02, (nj, ni))
    sl = np.zeros((nj, ni), dtype=np.float64)
    t = 240.0 + rng.normal(0.0, 15.0, (nk, nj, ni))
    q = rng.normal(0.0, 1e-3, (nk + 1, nj, ni))
    fis0 = rng.uniform(0.0, 20000.0, (nj, ni))
    ws = gm.Workspace.allocate(nk, nj, ni)

    # Warmup
    gm.diag_fip(vg_m, s, sl, t, q, fis0, out=ws.fip)
    gm.diag_mu(vg_m, q, s, sl, out=ws.mu)

    n_iters = 10
    t0 = time.perf_counter()
    for _ in range(n_iters):
        gm.diag_fip(vg_m, s, sl, t, q, fis0, out=ws.fip)
    t_mojo_fip = (time.perf_counter() - t0) / n_iters * 1e3

    t0 = time.perf_counter()
    for _ in range(n_iters):
        ref_spec.diag_fip_fislp(vg_r, s, sl, t, q, fis0)
    t_np_fip = (time.perf_counter() - t0) / n_iters * 1e3

    t0 = time.perf_counter()
    for _ in range(n_iters):
        gm.diag_mu(vg_m, q, s, sl, out=ws.mu)
    t_mojo_mu = (time.perf_counter() - t0) / n_iters * 1e3

    t0 = time.perf_counter()
    for _ in range(n_iters):
        ref_spec.diag_mu_fislp(vg_r, q, s, sl)
    t_np_mu = (time.perf_counter() - t0) / n_iters * 1e3

    print(f"Grid: ({nk}, {nj}, {ni}) = {nk * nj * ni:,} cells")
    print(f"diag_fip: Mojo = {t_mojo_fip:6.2f} ms | NumPy = {t_np_fip:6.2f} ms | Speedup = {t_np_fip / t_mojo_fip:5.1f}x")
    print(f"diag_mu : Mojo = {t_mojo_mu:6.2f} ms | NumPy = {t_np_mu:6.2f} ms | Speedup = {t_np_mu / t_mojo_mu:5.1f}x")


if __name__ == "__main__":
    main()
