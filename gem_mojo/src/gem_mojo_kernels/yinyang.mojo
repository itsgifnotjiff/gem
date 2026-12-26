# Mojo 1.2 Yin-Yang pilot cubic exchange and 2x2 wind rotation (YYG)
# Mirrors:
#   - src/gemdyn/src/base/yyg_int_xch_scal.F90
#   - src/gemdyn/src/base/yyg_interp.F90          (bicubic Lagrange)
#   - src/gemdyn/src/base/yyg_xchng_vec_uv2uv.F90
#   - src/gemdyn/src/base/intrp_bicub_yx.c        (vec interp + rotation)
#   - src/modelutils/src/base/smat.F90            (2x2 tangent-frame matrix)
#
# Canonical row-major layout: (2, nk, nj, ni) with 0=Yin, 1=Yang.
# Stencils are precomputed once: compact 1D lists of pilot/blend targets,
# 4x4 source origins, cubic Lagrange weights, and optional 2x2 rotation.
# Accumulation is float64. Parallelized over target points.

from std.collections import Array, Span
from std.math import max, min
from max.algorithm import parallelize
from std.python import PythonObject
from std.python.numpy import from_numpy_array
from gem_mojo_kernels.common import _effective_workers, _flat_numpy


@always_inline
def _idx4(p: Int, k: Int, j: Int, i: Int, nk: Int, nj: Int, ni: Int) -> Int:
    return (((p * nk + k) * nj + j) * ni + i)


@always_inline
def _bicubic_sample[
    ofield: Origin, //
](
    field: Span[Float64, ofield],
    panel: Int,
    k: Int,
    j0: Int,
    i0: Int,
    wx0: Float64,
    wx1: Float64,
    wx2: Float64,
    wx3: Float64,
    wy0: Float64,
    wy1: Float64,
    wy2: Float64,
    wy3: Float64,
    nk: Int,
    nj: Int,
    ni: Int,
) -> Float64:
    var acc = Float64(0.0)
    var wy = Array[Float64, 4](uninitialized=True)
    wy[0] = wy0
    wy[1] = wy1
    wy[2] = wy2
    wy[3] = wy3
    var wx = Array[Float64, 4](uninitialized=True)
    wx[0] = wx0
    wx[1] = wx1
    wx[2] = wx2
    wx[3] = wx3
    for jj in range(4):
        var row = Float64(0.0)
        var base = _idx4(panel, k, j0 + jj, i0, nk, nj, ni)
        for ii in range(4):
            row += wx[ii] * field[base + ii]
        acc += wy[jj] * row
    return acc


def py_yyg_exchange_scalar(
    field_arr: PythonObject,
    dst_panel_arr: PythonObject,
    dst_j_arr: PythonObject,
    dst_i_arr: PythonObject,
    src_panel_arr: PythonObject,
    src_i0_arr: PythonObject,
    src_j0_arr: PythonObject,
    wx_arr: PythonObject,
    wy_arr: PythonObject,
    meta: PythonObject,
) raises -> PythonObject:
    """Single-launch bicubic gather-scatter fill of Yin-Yang pilot scalars.

    field: (2, nk, nj, ni) float64, updated in place at destination points.
    wx, wy: (n_pts, 4) float64 Lagrange weights.
    meta = (nk, nj, ni, n_pts)
    """
    var nk = Int(py=meta[0])
    var nj = Int(py=meta[1])
    var ni = Int(py=meta[2])
    var n_pts = Int(py=meta[3])

    var field_o = _flat_numpy(field_arr)
    var dp_o = _flat_numpy(dst_panel_arr)
    var dj_o = _flat_numpy(dst_j_arr)
    var di_o = _flat_numpy(dst_i_arr)
    var sp_o = _flat_numpy(src_panel_arr)
    var si_o = _flat_numpy(src_i0_arr)
    var sj_o = _flat_numpy(src_j0_arr)
    var wx_o = _flat_numpy(wx_arr)
    var wy_o = _flat_numpy(wy_arr)

    var field = from_numpy_array[DType.float64](field_o)
    var dst_panel = from_numpy_array[DType.int32](dp_o)
    var dst_j = from_numpy_array[DType.int32](dj_o)
    var dst_i = from_numpy_array[DType.int32](di_o)
    var src_panel = from_numpy_array[DType.int32](sp_o)
    var src_i0 = from_numpy_array[DType.int32](si_o)
    var src_j0 = from_numpy_array[DType.int32](sj_o)
    var wx = from_numpy_array[DType.float64](wx_o)
    var wy = from_numpy_array[DType.float64](wy_o)

    var nworkers = min(_effective_workers(), max(1, n_pts))

    def work(wid: Int) {
        imm field, imm dst_panel, imm dst_j, imm dst_i,
        imm src_panel, imm src_i0, imm src_j0, imm wx, imm wy,
        imm nk, imm nj, imm ni, imm n_pts, imm nworkers
    }:
        var chunk = (n_pts + nworkers - 1) // nworkers
        var start = wid * chunk
        var end = min(start + chunk, n_pts)
        for p in range(start, end):
            var dp = Int(dst_panel[p])
            var dj = Int(dst_j[p])
            var di = Int(dst_i[p])
            var sp = Int(src_panel[p])
            var i0 = Int(src_i0[p])
            var j0 = Int(src_j0[p])
            var wbase = p * 4
            var wx0 = wx[wbase]
            var wx1 = wx[wbase + 1]
            var wx2 = wx[wbase + 2]
            var wx3 = wx[wbase + 3]
            var wy0 = wy[wbase]
            var wy1 = wy[wbase + 1]
            var wy2 = wy[wbase + 2]
            var wy3 = wy[wbase + 3]
            for k in range(nk):
                var val = _bicubic_sample(
                    field, sp, k, j0, i0,
                    wx0, wx1, wx2, wx3, wy0, wy1, wy2, wy3,
                    nk, nj, ni,
                )
                field[_idx4(dp, k, dj, di, nk, nj, ni)] = val

    parallelize(work, nworkers)
    return PythonObject(None)


def py_yyg_exchange_vector_uv(
    u_arr: PythonObject,
    v_arr: PythonObject,
    dst_panel_arr: PythonObject,
    dst_j_arr: PythonObject,
    dst_i_arr: PythonObject,
    src_panel_arr: PythonObject,
    src_i0_arr: PythonObject,
    src_j0_arr: PythonObject,
    wx_arr: PythonObject,
    wy_arr: PythonObject,
    s11_arr: PythonObject,
    s12_arr: PythonObject,
    s21_arr: PythonObject,
    s22_arr: PythonObject,
    meta: PythonObject,
) raises -> PythonObject:
    """Bicubic pilot exchange of (u, v) plus 2x2 local tangent-frame rotation.

    u, v: (2, nk, nj, ni) float64, updated in place at destination points.
    s11..s22: (n_pts,) float64 GEM smat coefficients
        u' = s11 * u_src + s12 * v_src
        v' = s21 * u_src + s22 * v_src
    meta = (nk, nj, ni, n_pts)
    """
    var nk = Int(py=meta[0])
    var nj = Int(py=meta[1])
    var ni = Int(py=meta[2])
    var n_pts = Int(py=meta[3])

    var u_o = _flat_numpy(u_arr)
    var v_o = _flat_numpy(v_arr)
    var dp_o = _flat_numpy(dst_panel_arr)
    var dj_o = _flat_numpy(dst_j_arr)
    var di_o = _flat_numpy(dst_i_arr)
    var sp_o = _flat_numpy(src_panel_arr)
    var si_o = _flat_numpy(src_i0_arr)
    var sj_o = _flat_numpy(src_j0_arr)
    var wx_o = _flat_numpy(wx_arr)
    var wy_o = _flat_numpy(wy_arr)
    var s11_o = _flat_numpy(s11_arr)
    var s12_o = _flat_numpy(s12_arr)
    var s21_o = _flat_numpy(s21_arr)
    var s22_o = _flat_numpy(s22_arr)

    var u = from_numpy_array[DType.float64](u_o)
    var v = from_numpy_array[DType.float64](v_o)
    var dst_panel = from_numpy_array[DType.int32](dp_o)
    var dst_j = from_numpy_array[DType.int32](dj_o)
    var dst_i = from_numpy_array[DType.int32](di_o)
    var src_panel = from_numpy_array[DType.int32](sp_o)
    var src_i0 = from_numpy_array[DType.int32](si_o)
    var src_j0 = from_numpy_array[DType.int32](sj_o)
    var wx = from_numpy_array[DType.float64](wx_o)
    var wy = from_numpy_array[DType.float64](wy_o)
    var s11 = from_numpy_array[DType.float64](s11_o)
    var s12 = from_numpy_array[DType.float64](s12_o)
    var s21 = from_numpy_array[DType.float64](s21_o)
    var s22 = from_numpy_array[DType.float64](s22_o)

    var nworkers = min(_effective_workers(), max(1, n_pts))

    def work(wid: Int) {
        imm u, imm v, imm dst_panel, imm dst_j, imm dst_i,
        imm src_panel, imm src_i0, imm src_j0, imm wx, imm wy,
        imm s11, imm s12, imm s21, imm s22,
        imm nk, imm nj, imm ni, imm n_pts, imm nworkers
    }:
        var chunk = (n_pts + nworkers - 1) // nworkers
        var start = wid * chunk
        var end = min(start + chunk, n_pts)
        for p in range(start, end):
            var dp = Int(dst_panel[p])
            var dj = Int(dst_j[p])
            var di = Int(dst_i[p])
            var sp = Int(src_panel[p])
            var i0 = Int(src_i0[p])
            var j0 = Int(src_j0[p])
            var wbase = p * 4
            var wx0 = wx[wbase]
            var wx1 = wx[wbase + 1]
            var wx2 = wx[wbase + 2]
            var wx3 = wx[wbase + 3]
            var wy0 = wy[wbase]
            var wy1 = wy[wbase + 1]
            var wy2 = wy[wbase + 2]
            var wy3 = wy[wbase + 3]
            var a11 = s11[p]
            var a12 = s12[p]
            var a21 = s21[p]
            var a22 = s22[p]
            for k in range(nk):
                var uu = _bicubic_sample(
                    u, sp, k, j0, i0,
                    wx0, wx1, wx2, wx3, wy0, wy1, wy2, wy3,
                    nk, nj, ni,
                )
                var vv = _bicubic_sample(
                    v, sp, k, j0, i0,
                    wx0, wx1, wx2, wx3, wy0, wy1, wy2, wy3,
                    nk, nj, ni,
                )
                var dst = _idx4(dp, k, dj, di, nk, nj, ni)
                u[dst] = a11 * uu + a12 * vv
                v[dst] = a21 * uu + a22 * vv

    parallelize(work, nworkers)
    return PythonObject(None)


def py_yyg_blend_scalar(
    dst_arr: PythonObject,
    src_arr: PythonObject,
    dst_panel_arr: PythonObject,
    dst_j_arr: PythonObject,
    dst_i_arr: PythonObject,
    src_panel_arr: PythonObject,
    src_i0_arr: PythonObject,
    src_j0_arr: PythonObject,
    wx_arr: PythonObject,
    wy_arr: PythonObject,
    meta: PythonObject,
) raises -> PythonObject:
    """Overlap blend: dst = 0.5 * src_local + 0.5 * bicubic(src other panel)."""
    var nk = Int(py=meta[0])
    var nj = Int(py=meta[1])
    var ni = Int(py=meta[2])
    var n_pts = Int(py=meta[3])

    var dst_o = _flat_numpy(dst_arr)
    var src_o = _flat_numpy(src_arr)
    var dp_o = _flat_numpy(dst_panel_arr)
    var dj_o = _flat_numpy(dst_j_arr)
    var di_o = _flat_numpy(dst_i_arr)
    var sp_o = _flat_numpy(src_panel_arr)
    var si_o = _flat_numpy(src_i0_arr)
    var sj_o = _flat_numpy(src_j0_arr)
    var wx_o = _flat_numpy(wx_arr)
    var wy_o = _flat_numpy(wy_arr)

    var dst = from_numpy_array[DType.float64](dst_o)
    var src = from_numpy_array[DType.float64](src_o)
    var dst_panel = from_numpy_array[DType.int32](dp_o)
    var dst_j = from_numpy_array[DType.int32](dj_o)
    var dst_i = from_numpy_array[DType.int32](di_o)
    var src_panel = from_numpy_array[DType.int32](sp_o)
    var src_i0 = from_numpy_array[DType.int32](si_o)
    var src_j0 = from_numpy_array[DType.int32](sj_o)
    var wx = from_numpy_array[DType.float64](wx_o)
    var wy = from_numpy_array[DType.float64](wy_o)

    var nworkers = min(_effective_workers(), max(1, n_pts))

    def work(wid: Int) {
        imm dst, imm src, imm dst_panel, imm dst_j, imm dst_i,
        imm src_panel, imm src_i0, imm src_j0, imm wx, imm wy,
        imm nk, imm nj, imm ni, imm n_pts, imm nworkers
    }:
        var chunk = (n_pts + nworkers - 1) // nworkers
        var start = wid * chunk
        var end = min(start + chunk, n_pts)
        var half = Float64(0.5)
        for p in range(start, end):
            var dp = Int(dst_panel[p])
            var dj = Int(dst_j[p])
            var di = Int(dst_i[p])
            var sp = Int(src_panel[p])
            var i0 = Int(src_i0[p])
            var j0 = Int(src_j0[p])
            var wbase = p * 4
            var wx0 = wx[wbase]
            var wx1 = wx[wbase + 1]
            var wx2 = wx[wbase + 2]
            var wx3 = wx[wbase + 3]
            var wy0 = wy[wbase]
            var wy1 = wy[wbase + 1]
            var wy2 = wy[wbase + 2]
            var wy3 = wy[wbase + 3]
            for k in range(nk):
                var other = _bicubic_sample(
                    src, sp, k, j0, i0,
                    wx0, wx1, wx2, wx3, wy0, wy1, wy2, wy3,
                    nk, nj, ni,
                )
                var loc = _idx4(dp, k, dj, di, nk, nj, ni)
                dst[loc] = half * src[loc] + half * other

    parallelize(work, nworkers)
    return PythonObject(None)
