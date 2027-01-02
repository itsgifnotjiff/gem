"""Phase 5.1 Yin-Yang pilot cubic exchange, 2x2 wind rotation, and overlap blend.

Reuses aether rotated-sphere transforms and MaskYY window constants for CMC
Yin-Yang panel geometry. GEM ``smat`` supplies the Yin↔Yang local mapping and
the orthogonal 2x2 tangent-frame rotation. Runtime gather-scatter uses the
Mojo kernels in ``gem_mojo_kernels.yinyang`` when they are registered; a
float64 NumPy path implements the same stencils on hosts without Mojo.
"""

from __future__ import annotations

import importlib.util
import sys
import types
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import numpy as np

from ._mojo import get_kernels

# CMC / GEM Yin-Yang panel poles matching aether identity Yin and GEM smat Yang.
YIN_POLE: tuple[float, float, float, float] = (0.0, 180.0, 0.0, 270.0)
YANG_POLE: tuple[float, float, float, float] = (180.0, 180.0, 90.0, 0.0)

_AETHER_MODS: Optional[dict[str, Any]] = None


def _aether_src_root() -> Path:
    return Path(__file__).resolve().parents[3] / "external" / "aether" / "src" / "aether"


def _load_module(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load aether module {name} from {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _fallback_egrid_rot_matrix(
    xlat1: float, xlon1: float, xlat2: float, xlon2: float
) -> np.ndarray:
    """Pure-NumPy RPN E-grid rotation matrix fallback when aether is not installed."""
    lat1, lon1 = np.deg2rad(float(xlat1)), np.deg2rad(float(xlon1))
    lat2, lon2 = np.deg2rad(float(xlat2)), np.deg2rad(float(xlon2))
    p1 = np.array([np.cos(lat1) * np.cos(lon1), np.cos(lat1) * np.sin(lon1), np.sin(lat1)], dtype=np.float64)
    p2 = np.array([np.cos(lat2) * np.cos(lon2), np.cos(lat2) * np.sin(lon2), np.sin(lat2)], dtype=np.float64)
    e1 = -p1
    e3 = np.cross(p1, p2)
    n3 = float(np.linalg.norm(e3))
    if n3 <= 0.0:
        raise ValueError("Degenerate rotated-grid pole definition")
    e3 = e3 / n3
    e2 = np.cross(e3, e1)
    return np.vstack((e1, e2, e3))


def _fallback_wrap_longitude(lon_deg: np.ndarray) -> np.ndarray:
    return np.asarray(lon_deg, dtype=np.float64) % 360.0


def _aether() -> dict[str, Any]:
    """Load aether rotation helpers without requiring the full xarray stack."""
    global _AETHER_MODS
    if _AETHER_MODS is not None:
        return _AETHER_MODS

    try:
        from aether.rpn_grids import (  # type: ignore[import-not-found]
            egrid_rot_matrix,
            geographic_to_rotated_egrid,
            rotated_egrid_to_lonlat,
            wrap_longitude,
        )

        yymask_window = None
        try:
            from aether.grids.yymask import (  # type: ignore[import-not-found]
                maskyy_define_window,
            )

            yymask_window = maskyy_define_window
        except Exception:
            yymask_window = None
        _AETHER_MODS = {
            "egrid_rot_matrix": egrid_rot_matrix,
            "geographic_to_rotated_egrid": geographic_to_rotated_egrid,
            "rotated_egrid_to_lonlat": rotated_egrid_to_lonlat,
            "wrap_longitude": wrap_longitude,
            "maskyy_define_window": yymask_window,
        }
        return _AETHER_MODS
    except Exception:
        for key in list(sys.modules):
            if key == "aether" or key.startswith("aether."):
                del sys.modules[key]

    root = _aether_src_root()
    if (root / "rpn_grids.py").is_file():
        pkg = types.ModuleType("aether")
        pkg.__path__ = []
        sys.modules["aether"] = pkg
        _load_module("aether.constants", root / "constants.py")
        rg = _load_module("aether.rpn_grids", root / "rpn_grids.py")
        _AETHER_MODS = {
            "egrid_rot_matrix": rg.egrid_rot_matrix,
            "geographic_to_rotated_egrid": rg.geographic_to_rotated_egrid,
            "rotated_egrid_to_lonlat": rg.rotated_egrid_to_lonlat,
            "wrap_longitude": rg.wrap_longitude,
            "maskyy_define_window": None,
        }
        return _AETHER_MODS

    _AETHER_MODS = {
        "egrid_rot_matrix": _fallback_egrid_rot_matrix,
        "geographic_to_rotated_egrid": None,
        "rotated_egrid_to_lonlat": None,
        "wrap_longitude": _fallback_wrap_longitude,
        "maskyy_define_window": None,
    }
    return _AETHER_MODS


def _apply_rot(xyz: np.ndarray, rot: np.ndarray) -> np.ndarray:
    """Apply a 3x3 rotation with einsum (Windows NumPy BLAS matmul is unsafe)."""
    return np.einsum("...j,ij->...i", np.asarray(xyz, dtype=np.float64), rot)


def local_to_geographic(
    lon_deg: np.ndarray,
    lat_deg: np.ndarray,
    pole: tuple[float, float, float, float],
) -> tuple[np.ndarray, np.ndarray]:
    """Panel local (lon, lat) degrees → geographic (lon, lat) via aether poles."""
    ae = _aether()
    pole_t = tuple(float(v) for v in pole)
    rlat = np.asarray(lat_deg, dtype=np.float64)
    rlon = np.asarray(lon_deg, dtype=np.float64)
    invrot = np.asarray(ae["egrid_rot_matrix"](*pole_t), dtype=np.float64).T
    rlat_r = np.deg2rad(rlat)
    rlon_r = np.deg2rad(rlon)
    clat = np.cos(rlat_r)
    xyz = np.stack(
        (clat * np.cos(rlon_r), clat * np.sin(rlon_r), np.sin(rlat_r)),
        axis=-1,
    )
    xyz3 = _apply_rot(xyz, invrot)
    glat = np.rad2deg(np.arcsin(np.clip(xyz3[..., 2], -1.0, 1.0)))
    glon = np.rad2deg(np.arctan2(xyz3[..., 1], xyz3[..., 0]))
    return glon, glat


def geographic_to_local(
    lon_deg: np.ndarray,
    lat_deg: np.ndarray,
    pole: tuple[float, float, float, float],
) -> tuple[np.ndarray, np.ndarray]:
    """Geographic (lon, lat) degrees → panel local (lon, lat) via aether poles."""
    ae = _aether()
    pole_t = tuple(float(v) for v in pole)
    glat = np.asarray(lat_deg, dtype=np.float64)
    glon = np.asarray(lon_deg, dtype=np.float64)
    rot = np.asarray(ae["egrid_rot_matrix"](*pole_t), dtype=np.float64)
    glat_r = np.deg2rad(glat)
    glon_r = np.deg2rad(glon)
    clat = np.cos(glat_r)
    xyz = np.stack(
        (clat * np.cos(glon_r), clat * np.sin(glon_r), np.sin(glat_r)),
        axis=-1,
    )
    xyz3 = _apply_rot(xyz, rot)
    rlat = np.rad2deg(np.arcsin(np.clip(xyz3[..., 2], -1.0, 1.0)))
    rlon = np.rad2deg(np.arctan2(xyz3[..., 1], xyz3[..., 0]))
    return rlon, rlat


def yy_smat(lon_deg: float, lat_deg: float) -> tuple[float, float, np.ndarray]:
    """GEM ``smat``: other-panel local coords (deg) and 2x2 wind matrix.

    Input longitude is the panel-local value in degrees on the GEM branch
    where the panel centre is 180°. Returns ``(lon_other, lat_other, S)``.
    """
    x = np.deg2rad(lon_deg) - np.pi
    y = np.deg2rad(lat_deg)
    t = float(np.arctan2(np.sin(y), -np.cos(y) * np.cos(x)))
    p = float(np.arcsin(np.clip(np.cos(y) * np.sin(x), -1.0, 1.0)))
    cosp = float(np.cos(p))
    if abs(cosp) < 1.0e-14:
        cosp = 1.0e-14 if cosp >= 0.0 else -1.0e-14
    s = np.array(
        [
            [-np.sin(x) * np.sin(t), np.cos(x) / cosp],
            [-np.cos(x) / cosp, -np.sin(x) * np.sin(t)],
        ],
        dtype=np.float64,
    )
    lon_other = float(np.rad2deg(t) + 180.0)
    lat_other = float(np.rad2deg(p))
    return lon_other, lat_other, s


def _lagrange4_uniform(t: float) -> np.ndarray:
    """4-point cubic Lagrange weights on nodes {-1, 0, 1, 2} at t in [0, 1]."""
    tm1 = t - 1.0
    tm2 = t - 2.0
    tp1 = t + 1.0
    w = np.empty(4, dtype=np.float64)
    w[0] = -t * tm1 * tm2 / 6.0
    w[1] = tp1 * tm1 * tm2 / 2.0
    w[2] = -tp1 * t * tm2 / 2.0
    w[3] = tp1 * t * tm1 / 6.0
    return w


def _axis_frac(val: float, axis0: float, delta: float) -> float:
    return (val - axis0) / delta


def _panel_lon_branch(lon_deg: float, axis: np.ndarray) -> float:
    """Shift a longitude onto the panel axis branch (handles 0/360 wrap)."""
    mid = 0.5 * (float(axis[0]) + float(axis[-1]))
    return float(lon_deg) - 360.0 * np.round((float(lon_deg) - mid) / 360.0)


def _locate_cubic(
    lon_deg: float,
    lat_deg: float,
    x_axis: np.ndarray,
    y_axis: np.ndarray,
    i_min: int,
    i_max: int,
    j_min: int,
    j_max: int,
) -> tuple[int, int, np.ndarray, np.ndarray]:
    lon_b = _panel_lon_branch(lon_deg, x_axis)
    dx = float(x_axis[1] - x_axis[0])
    dy = float(y_axis[1] - y_axis[0])
    fx = _axis_frac(lon_b, float(x_axis[0]), dx)
    fy = _axis_frac(float(lat_deg), float(y_axis[0]), dy)
    ix = int(np.floor(fx))
    iy = int(np.floor(fy))
    i0 = int(np.clip(ix - 1, i_min, i_max))
    j0 = int(np.clip(iy - 1, j_min, j_max))
    tx = fx - float(i0 + 1)
    ty = fy - float(j0 + 1)
    return i0, j0, _lagrange4_uniform(tx), _lagrange4_uniform(ty)


def _pilot_mask(nj: int, ni: int, pil_w: int, pil_e: int, pil_s: int, pil_n: int) -> np.ndarray:
    mask = np.zeros((nj, ni), dtype=bool)
    mask[:, :pil_w] = True
    mask[:, ni - pil_e :] = True
    mask[:pil_s, :] = True
    mask[nj - pil_n :, :] = True
    return mask


@dataclass(frozen=True)
class YinYangStencils:
    """Static Yin↔Yang pilot/blend stencils and panel geometry."""

    ni: int
    nj: int
    pil_w: int
    pil_e: int
    pil_s: int
    pil_n: int
    x_axis: np.ndarray
    y_axis: np.ndarray
    yin_lon: np.ndarray
    yin_lat: np.ndarray
    yang_lon: np.ndarray
    yang_lat: np.ndarray
    yin_pole: tuple[float, float, float, float]
    yang_pole: tuple[float, float, float, float]
    pilt_dst_panel: np.ndarray
    pilt_dst_j: np.ndarray
    pilt_dst_i: np.ndarray
    pilt_src_panel: np.ndarray
    pilt_src_i0: np.ndarray
    pilt_src_j0: np.ndarray
    pilt_wx: np.ndarray
    pilt_wy: np.ndarray
    pilt_s11: np.ndarray
    pilt_s12: np.ndarray
    pilt_s21: np.ndarray
    pilt_s22: np.ndarray
    blen_dst_panel: np.ndarray
    blen_dst_j: np.ndarray
    blen_dst_i: np.ndarray
    blen_src_panel: np.ndarray
    blen_src_i0: np.ndarray
    blen_src_j0: np.ndarray
    blen_wx: np.ndarray
    blen_wy: np.ndarray
    blen_s11: np.ndarray
    blen_s12: np.ndarray
    blen_s21: np.ndarray
    blen_s22: np.ndarray
    pilot_mask: np.ndarray

    @property
    def n_pilt(self) -> int:
        return int(self.pilt_dst_i.size)

    @property
    def n_blen(self) -> int:
        return int(self.blen_dst_i.size)


def _collect_targets(
    dst_panel: int,
    src_panel: int,
    js: np.ndarray,
    is_: np.ndarray,
    x_axis: np.ndarray,
    y_axis: np.ndarray,
    i_min: int,
    i_max: int,
    j_min: int,
    j_max: int,
) -> dict[str, list]:
    out: dict[str, list] = {
        "dst_panel": [],
        "dst_j": [],
        "dst_i": [],
        "src_panel": [],
        "src_i0": [],
        "src_j0": [],
        "wx": [],
        "wy": [],
        "s11": [],
        "s12": [],
        "s21": [],
        "s22": [],
    }
    for j, i in zip(js.tolist(), is_.tolist()):
        lon_t = float(x_axis[i])
        lat_t = float(y_axis[j])
        lon_s, lat_s, smat = yy_smat(lon_t, lat_t)
        i0, j0, wx, wy = _locate_cubic(
            lon_s, lat_s, x_axis, y_axis, i_min, i_max, j_min, j_max
        )
        out["dst_panel"].append(dst_panel)
        out["dst_j"].append(j)
        out["dst_i"].append(i)
        out["src_panel"].append(src_panel)
        out["src_i0"].append(i0)
        out["src_j0"].append(j0)
        out["wx"].append(wx)
        out["wy"].append(wy)
        out["s11"].append(smat[0, 0])
        out["s12"].append(smat[0, 1])
        out["s21"].append(smat[1, 0])
        out["s22"].append(smat[1, 1])
    return out


def _stack_targets(chunks: list[dict[str, list]]) -> dict[str, np.ndarray]:
    keys_i32 = ("dst_panel", "dst_j", "dst_i", "src_panel", "src_i0", "src_j0")
    keys_f64 = ("s11", "s12", "s21", "s22")
    merged: dict[str, list] = {k: [] for k in list(keys_i32) + list(keys_f64) + ["wx", "wy"]}
    for ch in chunks:
        for k in merged:
            merged[k].extend(ch[k])
    out: dict[str, np.ndarray] = {}
    for k in keys_i32:
        out[k] = np.ascontiguousarray(merged[k], dtype=np.int32)
    for k in keys_f64:
        out[k] = np.ascontiguousarray(merged[k], dtype=np.float64)
    if merged["wx"]:
        out["wx"] = np.ascontiguousarray(np.stack(merged["wx"], axis=0), dtype=np.float64)
        out["wy"] = np.ascontiguousarray(np.stack(merged["wy"], axis=0), dtype=np.float64)
    else:
        out["wx"] = np.zeros((0, 4), dtype=np.float64)
        out["wy"] = np.zeros((0, 4), dtype=np.float64)
    return out


def build_yinyang_stencils(
    ni: int,
    nj: int,
    pil_w: int = 3,
    pil_e: int = 3,
    pil_s: int = 3,
    pil_n: int = 3,
    x0_deg: float = 45.0,
    x1_deg: float = 315.0,
    y0_deg: float = -45.0,
    y1_deg: float = 45.0,
    yin_pole: tuple[float, float, float, float] = YIN_POLE,
    yang_pole: tuple[float, float, float, float] = YANG_POLE,
) -> YinYangStencils:
    """Precompute Yin-Yang pilot and blend cubic stencils.

    ``ni`` and ``nj`` are the full panel sizes including pilots. The core
    interval ``[x0_deg, x1_deg] × [y0_deg, y1_deg]`` is the GEM Yin-Yang
    computational window; pilots extend the axes by ``pil_*`` cells.
    """
    if ni < 2 * max(pil_w, pil_e) + 4 or nj < 2 * max(pil_s, pil_n) + 4:
        raise ValueError("Yin-Yang panel is too small for pilots plus a 4-point cubic stencil.")
    if min(pil_w, pil_e, pil_s, pil_n) < 1:
        raise ValueError("Each Yin-Yang pilot width must be at least 1.")

    ni_core = ni - pil_w - pil_e
    nj_core = nj - pil_s - pil_n
    dx = (x1_deg - x0_deg) / float(ni_core - 1)
    dy = (y1_deg - y0_deg) / float(nj_core - 1)
    x_axis = (x0_deg - pil_w * dx) + np.arange(ni, dtype=np.float64) * dx
    y_axis = (y0_deg - pil_s * dy) + np.arange(nj, dtype=np.float64) * dy

    xx, yy = np.meshgrid(x_axis, y_axis, indexing="xy")
    yin_lon, yin_lat = local_to_geographic(xx, yy, yin_pole)
    yang_lon, yang_lat = local_to_geographic(xx, yy, yang_pole)

    i_min = pil_w
    i_max = ni - pil_e - 4
    j_min = pil_s
    j_max = nj - pil_n - 4
    pmask = _pilot_mask(nj, ni, pil_w, pil_e, pil_s, pil_n)

    pilt_chunks = []
    for panel, other in ((0, 1), (1, 0)):
        jj, ii = np.nonzero(pmask)
        pilt_chunks.append(
            _collect_targets(panel, other, jj, ii, x_axis, y_axis, i_min, i_max, j_min, j_max)
        )
    pilt = _stack_targets(pilt_chunks)

    blen_chunks = []
    interior = ~pmask
    jj_int, ii_int = np.nonzero(interior)
    for panel, other in ((0, 1), (1, 0)):
        keep_j = []
        keep_i = []
        for j, i in zip(jj_int.tolist(), ii_int.tolist()):
            lon_s, lat_s, _ = yy_smat(float(x_axis[i]), float(y_axis[j]))
            lon_b = _panel_lon_branch(lon_s, x_axis)
            dx_ax = float(x_axis[1] - x_axis[0])
            dy_ax = float(y_axis[1] - y_axis[0])
            fx = (lon_b - float(x_axis[0])) / dx_ax
            fy = (lat_s - float(y_axis[0])) / dy_ax
            if (pil_w + 1) < fx < (ni - pil_e - 2) and (pil_s + 1) < fy < (nj - pil_n - 2):
                keep_j.append(j)
                keep_i.append(i)
        if keep_j:
            blen_chunks.append(
                _collect_targets(
                    panel,
                    other,
                    np.asarray(keep_j, dtype=np.int32),
                    np.asarray(keep_i, dtype=np.int32),
                    x_axis,
                    y_axis,
                    i_min,
                    i_max,
                    j_min,
                    j_max,
                )
            )
    blen = _stack_targets(blen_chunks) if blen_chunks else _stack_targets(
        [{k: [] for k in (
            "dst_panel", "dst_j", "dst_i", "src_panel", "src_i0", "src_j0",
            "wx", "wy", "s11", "s12", "s21", "s22",
        )}]
    )

    return YinYangStencils(
        ni=int(ni),
        nj=int(nj),
        pil_w=int(pil_w),
        pil_e=int(pil_e),
        pil_s=int(pil_s),
        pil_n=int(pil_n),
        x_axis=np.ascontiguousarray(x_axis),
        y_axis=np.ascontiguousarray(y_axis),
        yin_lon=np.ascontiguousarray(yin_lon, dtype=np.float64),
        yin_lat=np.ascontiguousarray(yin_lat, dtype=np.float64),
        yang_lon=np.ascontiguousarray(yang_lon, dtype=np.float64),
        yang_lat=np.ascontiguousarray(yang_lat, dtype=np.float64),
        yin_pole=tuple(float(v) for v in yin_pole),
        yang_pole=tuple(float(v) for v in yang_pole),
        pilt_dst_panel=pilt["dst_panel"],
        pilt_dst_j=pilt["dst_j"],
        pilt_dst_i=pilt["dst_i"],
        pilt_src_panel=pilt["src_panel"],
        pilt_src_i0=pilt["src_i0"],
        pilt_src_j0=pilt["src_j0"],
        pilt_wx=pilt["wx"],
        pilt_wy=pilt["wy"],
        pilt_s11=pilt["s11"],
        pilt_s12=pilt["s12"],
        pilt_s21=pilt["s21"],
        pilt_s22=pilt["s22"],
        blen_dst_panel=blen["dst_panel"],
        blen_dst_j=blen["dst_j"],
        blen_dst_i=blen["dst_i"],
        blen_src_panel=blen["src_panel"],
        blen_src_i0=blen["src_i0"],
        blen_src_j0=blen["src_j0"],
        blen_wx=blen["wx"],
        blen_wy=blen["wy"],
        blen_s11=blen["s11"],
        blen_s12=blen["s12"],
        blen_s21=blen["s21"],
        blen_s22=blen["s22"],
        pilot_mask=np.ascontiguousarray(pmask),
    )


def _as_yy4(arr: np.ndarray, name: str) -> np.ndarray:
    a = np.ascontiguousarray(arr, dtype=np.float64)
    if a.ndim != 4 or a.shape[0] != 2:
        raise ValueError(f"{name} must have shape (2, nk, nj, ni), got {a.shape}")
    return a


def _kernel(*names: str) -> Any:
    try:
        mod = get_kernels()
    except ImportError:
        return None
    for name in names:
        fn = getattr(mod, name, None)
        if fn is not None:
            return fn
    return None


def _bicubic_numpy(
    field: np.ndarray,
    panel: int,
    k: int,
    j0: int,
    i0: int,
    wx: np.ndarray,
    wy: np.ndarray,
) -> float:
    acc = 0.0
    for jj in range(4):
        row = 0.0
        for ii in range(4):
            row += float(wx[ii]) * float(field[panel, k, j0 + jj, i0 + ii])
        acc += float(wy[jj]) * row
    return acc


def _exchange_scalar_numpy(field: np.ndarray, st: YinYangStencils) -> None:
    _, nk, _, _ = field.shape
    for p in range(st.n_pilt):
        dp = int(st.pilt_dst_panel[p])
        dj = int(st.pilt_dst_j[p])
        di = int(st.pilt_dst_i[p])
        sp = int(st.pilt_src_panel[p])
        i0 = int(st.pilt_src_i0[p])
        j0 = int(st.pilt_src_j0[p])
        wx = st.pilt_wx[p]
        wy = st.pilt_wy[p]
        for k in range(nk):
            field[dp, k, dj, di] = _bicubic_numpy(field, sp, k, j0, i0, wx, wy)


def _exchange_vector_numpy(u: np.ndarray, v: np.ndarray, st: YinYangStencils) -> None:
    _, nk, _, _ = u.shape
    for p in range(st.n_pilt):
        dp = int(st.pilt_dst_panel[p])
        dj = int(st.pilt_dst_j[p])
        di = int(st.pilt_dst_i[p])
        sp = int(st.pilt_src_panel[p])
        i0 = int(st.pilt_src_i0[p])
        j0 = int(st.pilt_src_j0[p])
        wx = st.pilt_wx[p]
        wy = st.pilt_wy[p]
        s11 = float(st.pilt_s11[p])
        s12 = float(st.pilt_s12[p])
        s21 = float(st.pilt_s21[p])
        s22 = float(st.pilt_s22[p])
        for k in range(nk):
            uu = _bicubic_numpy(u, sp, k, j0, i0, wx, wy)
            vv = _bicubic_numpy(v, sp, k, j0, i0, wx, wy)
            u[dp, k, dj, di] = s11 * uu + s12 * vv
            v[dp, k, dj, di] = s21 * uu + s22 * vv


def _blend_scalar_numpy(dst: np.ndarray, src: np.ndarray, st: YinYangStencils) -> None:
    _, nk, _, _ = dst.shape
    for p in range(st.n_blen):
        dp = int(st.blen_dst_panel[p])
        dj = int(st.blen_dst_j[p])
        di = int(st.blen_dst_i[p])
        sp = int(st.blen_src_panel[p])
        i0 = int(st.blen_src_i0[p])
        j0 = int(st.blen_src_j0[p])
        wx = st.blen_wx[p]
        wy = st.blen_wy[p]
        for k in range(nk):
            other = _bicubic_numpy(src, sp, k, j0, i0, wx, wy)
            dst[dp, k, dj, di] = 0.5 * src[dp, k, dj, di] + 0.5 * other


def yyg_exchange_scalar(
    field: np.ndarray,
    stencils: YinYangStencils,
    inplace: bool = False,
) -> np.ndarray:
    """Fill Yin-Yang pilot strips by bicubic interpolation from the other panel."""
    out = _as_yy4(field, "field")
    if not inplace:
        out = np.array(out, copy=True, dtype=np.float64)
    nk, nj, ni = out.shape[1], out.shape[2], out.shape[3]
    if (nj, ni) != (stencils.nj, stencils.ni):
        raise ValueError(f"field spatial shape {(nj, ni)} != stencil {(stencils.nj, stencils.ni)}")
    kern = _kernel("yyg_exchange_scalar", "py_yyg_exchange_scalar")
    if kern is not None:
        kern(
            out,
            stencils.pilt_dst_panel,
            stencils.pilt_dst_j,
            stencils.pilt_dst_i,
            stencils.pilt_src_panel,
            stencils.pilt_src_i0,
            stencils.pilt_src_j0,
            stencils.pilt_wx,
            stencils.pilt_wy,
            (nk, nj, ni, stencils.n_pilt),
        )
    else:
        _exchange_scalar_numpy(out, stencils)
    return out


def yyg_exchange_vector_uv(
    u: np.ndarray,
    v: np.ndarray,
    stencils: YinYangStencils,
    inplace: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Fill Yin-Yang pilot (u, v) by bicubic exchange and 2x2 wind rotation."""
    uu = _as_yy4(u, "u")
    vv = _as_yy4(v, "v")
    if uu.shape != vv.shape:
        raise ValueError(f"u/v shape mismatch: {uu.shape} vs {vv.shape}")
    if not inplace:
        uu = np.array(uu, copy=True, dtype=np.float64)
        vv = np.array(vv, copy=True, dtype=np.float64)
    nk, nj, ni = uu.shape[1], uu.shape[2], uu.shape[3]
    if (nj, ni) != (stencils.nj, stencils.ni):
        raise ValueError(f"wind spatial shape {(nj, ni)} != stencil {(stencils.nj, stencils.ni)}")
    kern = _kernel("yyg_exchange_vector_uv", "py_yyg_exchange_vector_uv")
    if kern is not None:
        kern(
            uu,
            vv,
            stencils.pilt_dst_panel,
            stencils.pilt_dst_j,
            stencils.pilt_dst_i,
            stencils.pilt_src_panel,
            stencils.pilt_src_i0,
            stencils.pilt_src_j0,
            stencils.pilt_wx,
            stencils.pilt_wy,
            stencils.pilt_s11,
            stencils.pilt_s12,
            stencils.pilt_s21,
            stencils.pilt_s22,
            (nk, nj, ni, stencils.n_pilt),
        )
    else:
        _exchange_vector_numpy(uu, vv, stencils)
    return uu, vv


def yyg_blend(
    field: np.ndarray,
    stencils: YinYangStencils,
    inplace: bool = False,
) -> np.ndarray:
    """Blend a scalar Yin-Yang field over the overlap (GEM ``yyg_blend_sca``)."""
    out = _as_yy4(field, "field")
    src = np.array(out, copy=True, dtype=np.float64)
    if not inplace:
        out = np.array(out, copy=True, dtype=np.float64)
    nk, nj, ni = out.shape[1], out.shape[2], out.shape[3]
    kern = _kernel("yyg_blend_scalar", "py_yyg_blend_scalar")
    if kern is not None:
        kern(
            out,
            src,
            stencils.blen_dst_panel,
            stencils.blen_dst_j,
            stencils.blen_dst_i,
            stencils.blen_src_panel,
            stencils.blen_src_i0,
            stencils.blen_src_j0,
            stencils.blen_wx,
            stencils.blen_wy,
            (nk, nj, ni, stencils.n_blen),
        )
    else:
        _blend_scalar_numpy(out, src, stencils)
    return out


def yyg_blend_uv(
    u: np.ndarray,
    v: np.ndarray,
    stencils: YinYangStencils,
    inplace: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Blend (u, v) over the overlap after interpolating and rotating from the other panel."""
    uu = _as_yy4(u, "u")
    vv = _as_yy4(v, "v")
    if not inplace:
        uu = np.array(uu, copy=True, dtype=np.float64)
        vv = np.array(vv, copy=True, dtype=np.float64)
    _, nk, _, _ = uu.shape
    src_u = np.array(uu, copy=True)
    src_v = np.array(vv, copy=True)
    for p in range(stencils.n_blen):
        dp = int(stencils.blen_dst_panel[p])
        dj = int(stencils.blen_dst_j[p])
        di = int(stencils.blen_dst_i[p])
        sp = int(stencils.blen_src_panel[p])
        i0 = int(stencils.blen_src_i0[p])
        j0 = int(stencils.blen_src_j0[p])
        wx = stencils.blen_wx[p]
        wy = stencils.blen_wy[p]
        s11 = float(stencils.blen_s11[p])
        s12 = float(stencils.blen_s12[p])
        s21 = float(stencils.blen_s21[p])
        s22 = float(stencils.blen_s22[p])
        for k in range(nk):
            ui = _bicubic_numpy(src_u, sp, k, j0, i0, wx, wy)
            vi = _bicubic_numpy(src_v, sp, k, j0, i0, wx, wy)
            ur = s11 * ui + s12 * vi
            vr = s21 * ui + s22 * vi
            uu[dp, k, dj, di] = 0.5 * uu[dp, k, dj, di] + 0.5 * ur
            vv[dp, k, dj, di] = 0.5 * vv[dp, k, dj, di] + 0.5 * vr
    return uu, vv


def rotate_winds(
    u: np.ndarray,
    v: np.ndarray,
    s11: np.ndarray,
    s12: np.ndarray,
    s21: np.ndarray,
    s22: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Apply a packed 2x2 rotation: u' = s11 u + s12 v, v' = s21 u + s22 v."""
    uu = np.asarray(u, dtype=np.float64)
    vv = np.asarray(v, dtype=np.float64)
    return s11 * uu + s12 * vv, s21 * uu + s22 * vv
