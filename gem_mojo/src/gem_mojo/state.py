"""Explicit, zero-singleton state and grid containers for gem_mojo.

All 3D arrays use canonical C-order (row-major) layout:
  - 3D LAM:      (nk, nj, ni)
  - 3D Yin-Yang: (2, nk, nj, ni)
  - 2D LAM:      (nj, ni)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional

import numpy as np


@dataclass(frozen=True)
class GridConfig:
    ni: int
    nj: int
    nk: int
    dx_deg: float
    dy_deg: float
    x0_deg: float
    y0_deg: float
    halox: int = 2
    haloy: int = 2
    is_yinyang: bool = False
    spherical_metric: bool = True


@dataclass(frozen=True)
class HorizontalMetrics:
    """Arakawa C-grid horizontal metrics (float64), matching set_geomh.F90."""

    x: np.ndarray        # (ni,)
    xu: np.ndarray       # (ni,)
    y: np.ndarray        # (nj,)
    yv: np.ndarray       # (nj,)
    hx: float
    hy: float
    cy: np.ndarray       # (nj,)
    cyv: np.ndarray      # (nj,)
    inv_dx_m: np.ndarray # (nj,)
    inv_dy_m: np.ndarray # (nj,)
    inv_dy_v: float
    tyoa: np.ndarray     # (nj,)
    tyoav: np.ndarray    # (nj,)
    fcor_u: np.ndarray   # (nj, ni)
    fcor_v: np.ndarray   # (nj, ni)
    area: np.ndarray     # (nj, ni)


@dataclass(frozen=True)
class VerticalGrid:
    """Charney-Phillips FISL-P vertical coordinate arrays (float64), matching set_zeta.F90."""

    nk: int
    ztop: float
    zsrf: float
    a_m: np.ndarray
    b_m: np.ndarray
    c_m: np.ndarray
    a_t: np.ndarray
    b_t: np.ndarray
    c_t: np.ndarray
    z_m: np.ndarray
    z_t: np.ndarray
    z_x: np.ndarray
    dz_m: np.ndarray
    dz_t: np.ndarray
    idz_m: np.ndarray
    idz_t: np.ndarray
    dbdz_m: np.ndarray
    dbdz_t: np.ndarray
    dcdz_m: np.ndarray
    dcdz_t: np.ndarray
    wp_m: np.ndarray
    wm_m: np.ndarray
    wp_t: np.ndarray
    wm_t: np.ndarray
    wp_M: np.ndarray
    wm_M: np.ndarray
    wp_A: np.ndarray
    wm_A: np.ndarray
    wp_C: np.ndarray
    wm_C: np.ndarray
    wpstar: np.ndarray
    wmstar: np.ndarray
    bzz: np.ndarray
    onezero: np.ndarray


@dataclass(frozen=True)
class VerticalOperators:
    """Tridiagonal vertical Helmholtz operators, BC coeffs, and eigenmodes (float64)."""

    opszp2: np.ndarray
    opszpl: np.ndarray
    opszpm: np.ndarray
    lz_matrix: np.ndarray
    eigenvalues: np.ndarray
    right_evec: np.ndarray
    left_evec: np.ndarray
    tau: float
    inv_t: float
    beta: float
    igt: float
    igt2: float
    epsi: float
    gama: float
    alfas: float
    betas: float
    css: float
    cssp: float
    bar0: float
    bar1: float


@dataclass(frozen=True)
class TimeStepParams:
    dt: float
    b_a: float = 0.6
    b_a_m: float = 0.6
    b_a_nh: float = 0.6
    tstr: float = 240.0
    hydrostatic: bool = False
    autobar: bool = False
    schm_itcn: int = 2
    schm_itnlh: int = 2


@dataclass
class DynState:
    """Prognostic dynamical state in C-order (nk, nj, ni) / (nj, ni)."""

    u: np.ndarray
    v: np.ndarray
    w: np.ndarray
    t: np.ndarray
    zd: np.ndarray
    s: np.ndarray
    sl: np.ndarray
    q: np.ndarray
    fis0: np.ndarray
    tracers: dict[str, np.ndarray] = field(default_factory=dict)

    @classmethod
    def zeros(
        cls,
        nk: int,
        nj: int,
        ni: int,
        dtype: np.dtype = np.dtype(np.float64),
        tstr: float = 240.0,
    ) -> "DynState":
        return cls(
            u=np.zeros((nk, nj, ni), dtype=dtype),
            v=np.zeros((nk, nj, ni), dtype=dtype),
            w=np.zeros((nk, nj, ni), dtype=dtype),
            t=np.full((nk, nj, ni), tstr, dtype=dtype),
            zd=np.zeros((nk, nj, ni), dtype=dtype),
            s=np.zeros((nj, ni), dtype=dtype),
            sl=np.zeros((nj, ni), dtype=dtype),
            q=np.zeros((nk + 1, nj, ni), dtype=dtype),
            fis0=np.zeros((nj, ni), dtype=dtype),
        )

    @classmethod
    def from_xarray(cls, ds: Any, dtype: np.dtype = np.dtype(np.float64)) -> "DynState":
        """Zero-copy-friendly ingest from boreal-io / genphysx xarray.Dataset."""
        def _get(keys: tuple[str, ...], fallback: np.ndarray) -> np.ndarray:
            for k in keys:
                if k in ds:
                    return np.ascontiguousarray(ds[k].values, dtype=dtype)
            return fallback

        t_arr = np.ascontiguousarray(ds["TT"].values if "TT" in ds else ds["t"].values, dtype=dtype)
        nk, nj, ni = t_arr.shape
        z3 = np.zeros((nk, nj, ni), dtype=dtype)
        z2 = np.zeros((nj, ni), dtype=dtype)
        return cls(
            u=_get(("UU", "u"), z3.copy()),
            v=_get(("VV", "v"), z3.copy()),
            w=_get(("WW", "w"), z3.copy()),
            t=t_arr,
            zd=_get(("ZD", "zd"), z3.copy()),
            s=_get(("S", "s"), z2.copy()),
            sl=_get(("SLS", "sl"), z2.copy()),
            q=_get(("Q", "q"), np.zeros((nk + 1, nj, ni), dtype=dtype)),
            fis0=_get(("FIS0", "fis0"), _get(("ME",), z2.copy()) * 9.80616),
        )


@dataclass
class Workspace:
    """Preallocated scratch buffers so zero allocations occur inside the timestep loop."""

    fip: np.ndarray      # (nk+1, nj, ni) float64
    mu: np.ndarray       # (nk, nj, ni) float64
    rhs_sol: np.ndarray  # (nk, nj, ni) float64
    lhs_sol: np.ndarray  # (nk, nj, ni) float64

    @classmethod
    def allocate(cls, nk: int, nj: int, ni: int) -> "Workspace":
        return cls(
            fip=np.empty((nk + 1, nj, ni), dtype=np.float64),
            mu=np.empty((nk, nj, ni), dtype=np.float64),
            rhs_sol=np.empty((nk, nj, ni), dtype=np.float64),
            lhs_sol=np.empty((nk, nj, ni), dtype=np.float64),
        )
