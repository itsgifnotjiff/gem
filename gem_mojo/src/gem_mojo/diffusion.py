"""Phase 4.4 Python API for horizontal diffusion (HZD) and vertical sponge.

Wraps the Mojo 1.2 kernels in `gem_mojo_kernels.diffusion` when they are
registered, and otherwise evaluates the same float64 discrete operators
in NumPy so the HZD gate can run before Step 2 and on Windows hosts.

Operators:
  - 5-point periodic Laplacian (Cartesian or GEM spherical Hzd_geom)
  - iterated nabla^(2n) background diffusion (del^2, del^4, del^6)
  - top-of-model vertical sponge over Vspng_nk levels
"""

from __future__ import annotations

from typing import Optional, Union

import numpy as np

ArrayLike = Union[np.ndarray, float]


def _as_3d(field: np.ndarray) -> tuple[np.ndarray, bool]:
    arr = np.ascontiguousarray(field, dtype=np.float64)
    if arr.ndim == 2:
        return arr[None, ...], True
    if arr.ndim == 3:
        return arr, False
    raise ValueError(f"Expected 2D (nj, ni) or 3D (nk, nj, ni) field, got {arr.shape}")


def _coef_1d(coef: ArrayLike, nk: int) -> np.ndarray:
    c = np.asarray(coef, dtype=np.float64)
    if c.ndim == 0:
        return np.full(nk, float(c), dtype=np.float64)
    c = np.ascontiguousarray(c.reshape(-1), dtype=np.float64)
    if c.size == 1:
        return np.full(nk, float(c[0]), dtype=np.float64)
    if c.size != nk:
        raise ValueError(f"coef length {c.size} != nk {nk}")
    return c


def cartesian_geom(nj: int, dx: float, dy: float) -> np.ndarray:
    """Uniform Cartesian 5-point weights: L = dxx/dx^2 + dyy/dy^2."""
    if dx <= 0.0 or dy <= 0.0:
        raise ValueError("dx and dy must be positive.")
    sx = 1.0 / (dx * dx)
    sy = 1.0 / (dy * dy)
    geom = np.empty((nj, 5), dtype=np.float64)
    geom[:, 0] = -2.0 * (sx + sy)
    geom[:, 1] = sx
    geom[:, 2] = sx
    geom[:, 3] = sy
    geom[:, 4] = sy
    return geom


def spherical_geom_q(
    y: np.ndarray,
    yv: np.ndarray,
    dx_rad: float,
) -> np.ndarray:
    """Mass-point spherical 5-point weights matching hzd_exp_geom.F90 (Hzd_geom_q).

    `y` and `yv` are 1D latitude arrays [rad] at Q and V rows. Periodic wrap
    of j-neighbours uses the same arrays; callers should keep |lat| away from
    the poles or supply halo rows.
    """
    y64 = np.ascontiguousarray(y, dtype=np.float64).reshape(-1)
    yv64 = np.ascontiguousarray(yv, dtype=np.float64).reshape(-1)
    nj = y64.size
    if yv64.size < nj:
        raise ValueError("yv must cover every Q-row (length >= nj).")
    if dx_rad <= 0.0:
        raise ValueError("dx_rad must be positive.")

    # V-row j-1 for Q-row j is yv[j-1]; wrap for a closed periodic index space.
    yv_m = np.empty(nj, dtype=np.float64)
    yv_m[0] = yv64[nj - 1] if yv64.size == nj else yv64[-1]
    yv_m[1:] = yv64[: nj - 1]
    yv_p = yv64[:nj]

    sy = np.sin(y64)
    sy_m = np.empty(nj, dtype=np.float64)
    sy_m[0] = np.sin(y64[-1])
    sy_m[1:] = sy[:-1]
    sy_p = np.empty(nj, dtype=np.float64)
    sy_p[:-1] = sy[1:]
    sy_p[-1] = sy[0]

    cy = np.cos(y64)
    invcy2 = 1.0 / (cy * cy)
    cyv2_m = np.cos(yv_m) ** 2
    cyv2_p = np.cos(yv_p) ** 2

    aaa = (np.sin(yv_p) - np.sin(yv_m)) * invcy2
    bbb = (sy - sy_m) / cyv2_m
    ccc = (sy_p - sy) / cyv2_p
    ddd = 1.0 / (dx_rad * (np.sin(yv_p) - np.sin(yv_m)))

    geom = np.empty((nj, 5), dtype=np.float64)
    geom[:, 1] = ddd * aaa / dx_rad
    geom[:, 2] = geom[:, 1]
    geom[:, 3] = ddd * dx_rad / bbb
    geom[:, 4] = ddd * dx_rad / ccc
    geom[:, 0] = -(geom[:, 1] + geom[:, 2] + geom[:, 3] + geom[:, 4])
    return geom


def diffusion_params_from_lnr(
    lnr: float,
    pwr: int,
    dx: float,
    dy: float,
) -> tuple[float, int]:
    """GEM hzd_exp5p_set coefficients: (Hzd_coef, Hzd_niter) from Hzd_lnr / Hzd_pwr.

    Hzd_coef = (nutop / niter) * min(dx, dy)^2, with
    nutop = 1/4 * Hzd_lnr^(2/pwr) and niter = max(int(8*nutop + 0.9999999), 1).
    """
    lnr_c = min(max(float(lnr), 0.0), 0.9999999)
    pwr_c = int(pwr)
    pwr_c = pwr_c // 2
    pwr_c = min(max(2, pwr_c * 2), 8)
    if lnr_c <= 0.0 or pwr_c <= 0:
        return 0.0, 0
    nutop = 0.25 * (lnr_c ** (2.0 / float(pwr_c)))
    niter = max(int(8.0 * nutop + 0.9999999), 1)
    c = min(float(dx), float(dy))
    coef = (nutop / float(niter)) * (c * c)
    return float(coef), int(niter)


def build_vspng_coefficients(
    z_m: np.ndarray,
    vspng_nk: int,
    vspng_coeftop: float,
    dt: float,
    dx_rad: float,
    dy_rad: float,
    radius: float = 6.37122e6,
    dynamics: str = "FISL_P",
) -> tuple[np.ndarray, int]:
    """Vertical sponge profile matching vspng_set.F90.

    Returns (Vspng_coef_8[:vspng_nk], Vspng_niter). `z_m` is the momentum
    coordinate: FISL-P zeta = ln(pi*) with k=0 at model top, or FISL-H height.
    """
    zm = np.ascontiguousarray(z_m, dtype=np.float64).reshape(-1)
    nk_s = int(vspng_nk)
    if vspng_coeftop < 0.0 or nk_s <= 0:
        return np.zeros(0, dtype=np.float64), 0
    nk_s = min(nk_s, zm.size - 1 if zm.size > 1 else zm.size)
    if nk_s <= 0:
        return np.zeros(0, dtype=np.float64), 0

    pis2 = 0.5 * np.pi
    weigh = np.empty(nk_s, dtype=np.float64)
    if str(dynamics).upper() in ("FISL_H", "DYNAMICS_FISL_H", "H"):
        pbot = float(zm[nk_s])
        delp = float(zm[0] - pbot)
        for k in range(nk_s):
            weigh[k] = np.sin(pis2 * (zm[k] - pbot) / delp) ** 2
    else:
        pbot = float(np.exp(zm[nk_s]))
        delp = pbot - float(np.exp(zm[0]))
        for k in range(nk_s):
            weigh[k] = np.sin(pis2 * (pbot - np.exp(zm[k])) / delp) ** 2

    c = min(float(dx_rad), float(dy_rad))
    nutop = float(vspng_coeftop) * float(dt) / (float(radius) * c) ** 2
    niter = int(8.0 * nutop + 0.9999999)
    nutop = float(vspng_coeftop) / max(1.0, float(niter))
    coef = weigh * nutop * float(dt) / (float(radius) ** 2)
    return np.ascontiguousarray(coef, dtype=np.float64), int(niter)


def riley_sponge_weights(vspng_nk: int) -> np.ndarray:
    """Riley cos^2 damping weights for w / zd (hzd_main.F90, Vspng_riley_L)."""
    nk_s = int(vspng_nk)
    if nk_s <= 0:
        return np.zeros(0, dtype=np.float64)
    depth = nk_s + 1
    weight = np.zeros(nk_s, dtype=np.float64)
    pis2 = 0.5 * np.pi
    for k in range(2, depth):
        fract = (float(k) - float(depth)) / float(depth - 1)
        weight[k - 1] = np.cos(pis2 * fract) ** 2
    return weight


def _try_kernel(name: str):
    try:
        from ._mojo import get_kernels

        kernels = get_kernels()
    except Exception:
        return None
    return getattr(kernels, name, None)


def _lap5_numpy(field: np.ndarray, geom: np.ndarray) -> np.ndarray:
    west = np.roll(field, 1, axis=-1)
    east = np.roll(field, -1, axis=-1)
    south = np.roll(field, 1, axis=-2)
    north = np.roll(field, -1, axis=-2)
    g0 = geom[None, :, 0][..., None]
    g1 = geom[None, :, 1][..., None]
    g2 = geom[None, :, 2][..., None]
    g3 = geom[None, :, 3][..., None]
    g4 = geom[None, :, 4][..., None]
    return g0 * field + g1 * west + g2 * east + g3 * south + g4 * north


def apply_del2_laplacian(
    field: np.ndarray,
    dx: float = 1.0,
    dy: float = 1.0,
    geom: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Apply the periodic 5-point Laplacian. Returns L(field) in float64."""
    src, squeeze = _as_3d(field)
    nk, nj, ni = src.shape
    g = cartesian_geom(nj, dx, dy) if geom is None else np.ascontiguousarray(geom, dtype=np.float64)
    if g.shape != (nj, 5):
        raise ValueError(f"geom must have shape ({nj}, 5), got {g.shape}")

    out = np.empty_like(src)
    kern = _try_kernel("hzd_del2_periodic")
    if kern is not None:
        kern(out, src, g, (nk, nj, ni))
    else:
        out[...] = _lap5_numpy(src, g)
    return out[0] if squeeze else out


def _del2n_numpy(
    field: np.ndarray,
    geom: np.ndarray,
    coef: np.ndarray,
    dpwr: int,
    niter: int,
) -> np.ndarray:
    champ = field.copy()
    temp = field.copy()
    ck = coef[:, None, None]
    for _ in range(niter):
        for mm in range(1, dpwr + 1):
            if mm == 1:
                champ[...] = temp
            else:
                temp[...] = champ - temp
            lap = _lap5_numpy(temp, geom)
            if mm == dpwr:
                champ[...] = champ + ck * lap
                temp[...] = champ
            else:
                temp[...] = champ + ck * lap
    return champ


def apply_horizontal_diffusion(
    field: np.ndarray,
    pwr: int = 4,
    lnr: Optional[float] = None,
    coef: Optional[ArrayLike] = None,
    niter: Optional[int] = None,
    dx: float = 1.0,
    dy: float = 1.0,
    geom: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Apply explicit periodic nabla^(2n) background diffusion.

    `pwr` is Hzd_pwr in {2, 4, 6, 8}. Supply either `lnr` (Hzd_lnr; coef and
    niter follow hzd_exp5p_set) or an explicit `coef` (scalar or per-level).
    """
    src, squeeze = _as_3d(field)
    nk, nj, ni = src.shape
    pwr_c = int(pwr)
    pwr_c = pwr_c // 2
    pwr_c = min(max(2, pwr_c * 2), 8)
    dpwr = pwr_c // 2

    if lnr is not None:
        coef_s, niter_s = diffusion_params_from_lnr(float(lnr), pwr_c, dx, dy)
        coef_v = np.full(nk, coef_s, dtype=np.float64)
        niter_v = int(niter_s if niter is None else niter)
    else:
        if coef is None:
            raise ValueError("apply_horizontal_diffusion requires lnr or coef.")
        coef_v = _coef_1d(coef, nk)
        niter_v = 1 if niter is None else int(niter)

    g = cartesian_geom(nj, dx, dy) if geom is None else np.ascontiguousarray(geom, dtype=np.float64)
    if g.shape != (nj, 5):
        raise ValueError(f"geom must have shape ({nj}, 5), got {g.shape}")

    if niter_v <= 0 or dpwr <= 0 or float(np.max(np.abs(coef_v))) == 0.0:
        out = src.copy()
        return out[0] if squeeze else out

    work = np.ascontiguousarray(src.copy())
    temp = np.ascontiguousarray(src.copy())
    lap = np.empty_like(work)
    kern = _try_kernel("hzd_del2n_periodic")
    if kern is not None:
        kern(work, temp, lap, g, coef_v, (nk, nj, ni, dpwr, niter_v))
        out = work
    else:
        out = _del2n_numpy(src, g, coef_v, dpwr, niter_v)
    return out[0] if squeeze else out


def apply_vertical_sponge(
    field: np.ndarray,
    vspng_nk: int,
    coef: Optional[ArrayLike] = None,
    niter: int = 1,
    dx: float = 1.0,
    dy: float = 1.0,
    geom: Optional[np.ndarray] = None,
    riley: bool = False,
) -> np.ndarray:
    """Apply the top-of-model vertical sponge on the first `vspng_nk` levels.

    Levels k >= vspng_nk are copied unchanged. Riley mode multiplies the top
    levels by `riley_sponge_weights` (w / zd path in hzd_main).
    """
    src, squeeze = _as_3d(field)
    nk, nj, ni = src.shape
    nk_s = min(max(int(vspng_nk), 0), nk)
    out = src.copy()
    if nk_s <= 0:
        return out[0] if squeeze else out

    if riley:
        weights = riley_sponge_weights(nk_s)
        kern = _try_kernel("vspng_apply")
        if kern is not None:
            dummy_g = cartesian_geom(nj, dx, dy)
            dummy_c = np.zeros(nk, dtype=np.float64)
            dummy_lap = np.empty_like(out)
            wpad = np.zeros(nk, dtype=np.float64)
            wpad[:nk_s] = weights
            kern(out, dummy_lap, dummy_g, dummy_c, wpad, (nk, nj, ni, nk_s, 1, 1))
        else:
            out[:nk_s] *= weights[:, None, None]
        return out[0] if squeeze else out

    if coef is None:
        raise ValueError("apply_vertical_sponge requires coef unless riley=True.")
    coef_in = np.asarray(coef, dtype=np.float64).reshape(-1)
    coef_v = np.zeros(nk, dtype=np.float64)
    ncopy = min(coef_in.size, nk_s)
    coef_v[:ncopy] = coef_in[:ncopy]

    g = cartesian_geom(nj, dx, dy) if geom is None else np.ascontiguousarray(geom, dtype=np.float64)
    if g.shape != (nj, 5):
        raise ValueError(f"geom must have shape ({nj}, 5), got {g.shape}")

    niter_v = int(niter)
    if niter_v <= 0:
        return out[0] if squeeze else out

    lap = np.empty_like(out)
    kern = _try_kernel("vspng_apply")
    if kern is not None:
        wpad = np.zeros(nk, dtype=np.float64)
        kern(out, lap, g, coef_v, wpad, (nk, nj, ni, nk_s, niter_v, 0))
    else:
        ck = coef_v[:, None, None]
        for _ in range(niter_v):
            lap_full = _lap5_numpy(out, g)
            out[:nk_s] = out[:nk_s] + ck[:nk_s] * lap_full[:nk_s]
    return out[0] if squeeze else out
