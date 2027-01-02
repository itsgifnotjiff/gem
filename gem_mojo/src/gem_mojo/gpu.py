"""Stage 3 Python interface for MAX 26.7 / Mojo 1.2 GPU kernels.

All GPU entry points preserve the exact C-order float64 contracts of the CPU
kernels in ``gem_mojo``. On CPU-only hosts or environments without a compatible
GPU driver, ``gpu_available()`` returns ``False`` cleanly without raising.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ._mojo import get_kernels, mojo_available


def _c64(arr: Any) -> np.ndarray:
    return np.ascontiguousarray(arr, dtype=np.float64)


def gpu_available() -> bool:
    """Return True if compiled Mojo GPU kernels can initialize a DeviceContext."""
    if not mojo_available():
        return False
    try:
        mod = get_kernels()
        fn = getattr(mod, "gpu_available", None)
        return bool(fn()) if fn is not None else False
    except Exception:
        return False


def gpu_diag_fip(
    vg: Any,
    s: np.ndarray,
    sl: np.ndarray,
    t: np.ndarray,
    q: np.ndarray,
    fis0: np.ndarray,
    tstr: float = 240.0,
    hydrostatic: bool = False,
) -> np.ndarray:
    mod = get_kernels()
    t64 = _c64(t)
    nk, nj, ni = t64.shape
    fip = np.empty((nk + 1, nj, ni), dtype=np.float64)
    mod.gpu_diag_fip_fislp(
        fip,
        _c64(s),
        _c64(sl),
        t64,
        _c64(q),
        _c64(fis0),
        _c64(vg.dz_t),
        _c64(vg.dbdz_t),
        _c64(vg.dcdz_t),
        _c64(vg.wpstar),
        _c64(vg.wmstar),
        _c64(vg.wp_t),
        _c64(vg.wm_t),
        _c64(vg.onezero),
        (nk, nj, ni, float(tstr), 1 if hydrostatic else 0),
    )
    return fip


def gpu_tricubic_batched_3d(
    src: np.ndarray,
    px: np.ndarray,
    py: np.ndarray,
    pz: np.ndarray,
    z_levels: np.ndarray,
) -> np.ndarray:
    mod = get_kernels()
    src64 = _c64(src)
    n_fields, nk, nj_ext, ni_ext = src64.shape
    px64 = _c64(px)
    _, nj, ni = px64.shape
    out = np.empty((n_fields, nk, nj, ni), dtype=np.float64)
    mod.gpu_tricubic_batched_3d(
        out,
        src64,
        px64,
        _c64(py),
        _c64(pz),
        _c64(z_levels),
        (n_fields, nk, nj, ni, nj_ext, ni_ext),
    )
    return out


def gpu_matvec_p(
    p: np.ndarray,
    vops_or_lz: Any,
    inv_dx: float,
    inv_dy: float,
) -> np.ndarray:
    mod = get_kernels()
    p64 = _c64(p)
    lz = _c64(vops_or_lz.lz_matrix if hasattr(vops_or_lz, "lz_matrix") else vops_or_lz)
    nk, nj, ni = p64.shape
    ap = np.empty_like(p64)
    mod.gpu_matvec_p_periodic(ap, p64, lz, (nk, nj, ni, float(inv_dx), float(inv_dy)))
    return ap


def gpu_matvec_hlt_15pt(vec: np.ndarray, stencil: np.ndarray) -> np.ndarray:
    mod = get_kernels()
    v64 = _c64(vec)
    nk, nj, ni = v64.shape
    prod = np.empty_like(v64)
    mod.gpu_matvec_hlt_15pt_periodic(prod, v64, _c64(stencil), (nk, nj, ni))
    return prod
