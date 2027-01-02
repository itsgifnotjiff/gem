# Mojo 1.2 Horizontal Diffusion (HZD) and Vertical Sponge kernels.
# Mirrors:
#   - src/gemdyn/src/base/hzd_exp5p.F90     (5-point explicit del^n)
#   - src/gemdyn/src/base/hzd_exp.F90       (hzd_exp_deln iteration)
#   - src/gemdyn/src/base/hzd_flt5pt.F90    (sponge del-2 filter)
#   - src/gemdyn/src/base/hzd_exp_geom.F90  (Hzd_geom_* 5-point weights)
#   - src/gemdyn/src/base/vspng_set.F90     (top-of-model sponge profile)
#
# Canonical row-major layout: (nk, nj, ni), k=0 at model top.
# 5-point geom weights per row: (nj, 5) = [center, west, east, south, north].
# Periodic wrap in i and j. All accumulation in float64.

from std.algorithm import vectorize
from std.math import max, min
from std.memory import Pointer
from max.algorithm import parallelize
from std.python import PythonObject
from std.python.numpy import from_numpy_array
from gem_mojo_kernels.common import (
    SIMD_F64,
    _effective_workers,
    _idx3,
    _flat_numpy,
)


@always_inline
def _wrap(i: Int, n: Int) -> Int:
    if i < 0:
        return i + n
    if i >= n:
        return i - n
    return i


@always_inline
def _del2_row_5pt[
    o_d: MutOrigin, o_s: MutOrigin, o_g: MutOrigin
](
    dst_p: Pointer[Float64, o_d],
    src_p: Pointer[Float64, o_s],
    geom_p: Pointer[Float64, o_g],
    k_base: Int,
    j: Int,
    nj: Int,
    ni: Int,
):
    """Apply 5-point periodic Laplacian on a single (k, j) row with SIMD."""
    var jm1 = nj - 1 if j == 0 else j - 1
    var jp1 = 0 if j == nj - 1 else j + 1
    var g0 = j * 5
    var gc = geom_p[unsafe_offset=g0]
    var gw = geom_p[unsafe_offset=g0 + 1]
    var ge = geom_p[unsafe_offset=g0 + 2]
    var gs = geom_p[unsafe_offset=g0 + 3]
    var gn = geom_p[unsafe_offset=g0 + 4]

    var r_c = k_base + j * ni
    var r_s = k_base + jm1 * ni
    var r_n = k_base + jp1 * ni

    if ni == 1:
        dst_p[unsafe_offset=r_c] = (
            (gc + gw + ge) * src_p[unsafe_offset=r_c]
            + gs * src_p[unsafe_offset=r_s]
            + gn * src_p[unsafe_offset=r_n]
        )
        return

    # Peel i = 0 (periodic im1 = ni - 1)
    dst_p[unsafe_offset=r_c] = (
        gc * src_p[unsafe_offset=r_c]
        + gw * src_p[unsafe_offset=r_c + ni - 1]
        + ge * src_p[unsafe_offset=r_c + 1]
        + gs * src_p[unsafe_offset=r_s]
        + gn * src_p[unsafe_offset=r_n]
    )

    if ni > 2:
        var dst_w = dst_p

        def vec_row[w: Int](ii: Int) {
            mut dst_w, imm src_p, imm r_c, imm r_s, imm r_n,
            imm gc, imm gw, imm ge, imm gs, imm gn
        }:
            var i = 1 + ii
            var v = (
                SIMD[DType.float64, w](gc) * src_p.unsafe_load[width=w](r_c + i)
                + SIMD[DType.float64, w](gw) * src_p.unsafe_load[width=w](r_c + i - 1)
                + SIMD[DType.float64, w](ge) * src_p.unsafe_load[width=w](r_c + i + 1)
                + SIMD[DType.float64, w](gs) * src_p.unsafe_load[width=w](r_s + i)
                + SIMD[DType.float64, w](gn) * src_p.unsafe_load[width=w](r_n + i)
            )
            dst_w.unsafe_store(r_c + i, v)

        vectorize[SIMD_F64](ni - 2, vec_row)

    # Peel i = ni - 1 (periodic ip1 = 0)
    var il = ni - 1
    dst_p[unsafe_offset=r_c + il] = (
        gc * src_p[unsafe_offset=r_c + il]
        + gw * src_p[unsafe_offset=r_c + il - 1]
        + ge * src_p[unsafe_offset=r_c]
        + gs * src_p[unsafe_offset=r_s + il]
        + gn * src_p[unsafe_offset=r_n + il]
    )


def py_hzd_del2_periodic(
    out_arr: PythonObject,
    in_arr: PythonObject,
    geom_arr: PythonObject,
    meta: PythonObject,
) raises -> PythonObject:
    """Explicit 5-point periodic Laplacian (Cartesian or spherical geom).

    out = L(in) with Hzd_geom 5-point weights.
    meta = (nk, nj, ni)
    """
    var nk = Int(py=meta[0])
    var nj = Int(py=meta[1])
    var ni = Int(py=meta[2])

    var out_o = _flat_numpy(out_arr)
    var in_o = _flat_numpy(in_arr)
    var geom_o = _flat_numpy(geom_arr)

    var out = from_numpy_array[DType.float64](out_o)
    var src = from_numpy_array[DType.float64](in_o)
    var geom = from_numpy_array[DType.float64](geom_o)

    var out_p = out.unsafe_ptr()
    var src_p = src.unsafe_ptr()
    var geom_p = geom.unsafe_ptr()

    var total = nk * nj
    var nworkers = min(_effective_workers(), max(1, total))
    var plane = nj * ni

    def slice_work(wid: Int) {
        imm out_p, imm src_p, imm geom_p,
        imm nk, imm nj, imm ni, imm plane, imm total, imm nworkers
    }:
        var chunk = (total + nworkers - 1) // nworkers
        var start = wid * chunk
        var end = min(start + chunk, total)
        for idx in range(start, end):
            var k = idx // nj
            var j = idx - k * nj
            _del2_row_5pt(out_p, src_p, geom_p, k * plane, j, nj, ni)

    parallelize(slice_work, nworkers)
    var _keep = len(out) + len(src) + len(geom)
    if _keep < 0:
        raise Error("py_hzd_del2_periodic: impossible span length")
    return PythonObject(None)


def py_hzd_del2n_periodic(
    field_arr: PythonObject,
    temp_arr: PythonObject,
    lap_arr: PythonObject,
    geom_arr: PythonObject,
    coef_arr: PythonObject,
    meta: PythonObject,
) raises -> PythonObject:
    """Iterated nabla^(2n) background diffusion (del^2 / del^4 / del^6).

    In-place on `field`. `temp` must enter as a copy of `field` (Fortran c1).
    Matches hzd_exp_deln + hzd_exp5p: niter applications of dpwr = pwr/2
    successive 5-point steps with damping coefficient Hzd_coef (from Hzd_lnr).
    Parallelizes once across independent vertical levels k so each (nj, ni)
    plane stays cache-resident across all niter * dpwr sub-steps.
    meta = (nk, nj, ni, dpwr, niter)
    """
    var nk = Int(py=meta[0])
    var nj = Int(py=meta[1])
    var ni = Int(py=meta[2])
    var dpwr = Int(py=meta[3])
    var niter = Int(py=meta[4])

    var fld_o = _flat_numpy(field_arr)
    var tmp_o = _flat_numpy(temp_arr)
    var lap_o = _flat_numpy(lap_arr)
    var geom_o = _flat_numpy(geom_arr)
    var coef_o = _flat_numpy(coef_arr)

    var field = from_numpy_array[DType.float64](fld_o)
    var temp = from_numpy_array[DType.float64](tmp_o)
    var lap = from_numpy_array[DType.float64](lap_o)
    var geom = from_numpy_array[DType.float64](geom_o)
    var coef = from_numpy_array[DType.float64](coef_o)

    if niter <= 0 or dpwr <= 0:
        return PythonObject(None)

    var fld_p = field.unsafe_ptr()
    var tmp_p = temp.unsafe_ptr()
    var lap_p = lap.unsafe_ptr()
    var geom_p = geom.unsafe_ptr()
    var coef_p = coef.unsafe_ptr()

    var plane = nj * ni
    var nworkers = min(_effective_workers(), max(1, nk))

    def level_work(wid: Int) {
        imm fld_p, imm tmp_p, imm lap_p, imm geom_p, imm coef_p,
        imm nk, imm nj, imm ni, imm plane, imm dpwr, imm niter, imm nworkers
    }:
        var chunk = (nk + nworkers - 1) // nworkers
        var k0 = wid * chunk
        var k1 = min(k0 + chunk, nk)
        var fld_w = fld_p
        var tmp_w = tmp_p
        for k in range(k0, k1):
            var k_base = k * plane
            var ck = coef_p[unsafe_offset=k]
            for _iter in range(niter):
                for mm in range(1, dpwr + 1):
                    if mm == 1:
                        def copy_vec[w: Int](p: Int) {mut fld_w, imm tmp_p, imm k_base}:
                            fld_w.unsafe_store(k_base + p, tmp_p.unsafe_load[width=w](k_base + p))
                        vectorize[SIMD_F64](plane, copy_vec)
                    else:
                        def diff_vec[w: Int](p: Int) {imm fld_p, mut tmp_w, imm k_base}:
                            tmp_w.unsafe_store(
                                k_base + p,
                                fld_p.unsafe_load[width=w](k_base + p) - tmp_w.unsafe_load[width=w](k_base + p),
                            )
                        vectorize[SIMD_F64](plane, diff_vec)

                    for j in range(nj):
                        _del2_row_5pt(lap_p, tmp_p, geom_p, k_base, j, nj, ni)

                    if mm == dpwr:
                        def last_vec[w: Int](p: Int) {mut fld_w, mut tmp_w, imm lap_p, imm k_base, imm ck}:
                            var v = (
                                fld_w.unsafe_load[width=w](k_base + p)
                                + SIMD[DType.float64, w](ck) * lap_p.unsafe_load[width=w](k_base + p)
                            )
                            fld_w.unsafe_store(k_base + p, v)
                            tmp_w.unsafe_store(k_base + p, v)
                        vectorize[SIMD_F64](plane, last_vec)
                    else:
                        def mid_vec[w: Int](p: Int) {imm fld_p, mut tmp_w, imm lap_p, imm k_base, imm ck}:
                            var v = (
                                fld_p.unsafe_load[width=w](k_base + p)
                                + SIMD[DType.float64, w](ck) * lap_p.unsafe_load[width=w](k_base + p)
                            )
                            tmp_w.unsafe_store(k_base + p, v)
                        vectorize[SIMD_F64](plane, mid_vec)

    parallelize(level_work, nworkers)
    var _keep = len(field) + len(temp) + len(lap) + len(geom) + len(coef)
    if _keep < 0:
        raise Error("py_hzd_del2n_periodic: impossible span length")
    return PythonObject(None)


def py_vspng_apply(
    field_arr: PythonObject,
    lap_arr: PythonObject,
    geom_arr: PythonObject,
    coef_arr: PythonObject,
    weight_arr: PythonObject,
    meta: PythonObject,
) raises -> PythonObject:
    """Top-of-model vertical sponge over the first Vspng_nk levels (k=0 top).

    Default path: niter applications of 5-point del-2 with Vspng_coef (hzd_flt5pt).
    Riley path (riley != 0): multiply top levels by precomputed cos^2 weights
    (hzd_main Vspng_riley_L on w / zd). Levels k >= vspng_nk are untouched.
    meta = (nk, nj, ni, vspng_nk, niter, riley)
    """
    var nk = Int(py=meta[0])
    var nj = Int(py=meta[1])
    var ni = Int(py=meta[2])
    var vspng_nk = Int(py=meta[3])
    var niter = Int(py=meta[4])
    var riley = Int(py=meta[5]) != 0

    var fld_o = _flat_numpy(field_arr)
    var lap_o = _flat_numpy(lap_arr)
    var geom_o = _flat_numpy(geom_arr)
    var coef_o = _flat_numpy(coef_arr)
    var w_o = _flat_numpy(weight_arr)

    var field = from_numpy_array[DType.float64](fld_o)
    var lap = from_numpy_array[DType.float64](lap_o)
    var geom = from_numpy_array[DType.float64](geom_o)
    var coef = from_numpy_array[DType.float64](coef_o)
    var weight = from_numpy_array[DType.float64](w_o)

    var nk_s = min(max(vspng_nk, 0), nk)
    if nk_s <= 0:
        return PythonObject(None)

    var fld_p = field.unsafe_ptr()
    var lap_p = lap.unsafe_ptr()
    var geom_p = geom.unsafe_ptr()
    var coef_p = coef.unsafe_ptr()
    var w_p = weight.unsafe_ptr()

    var plane = nj * ni
    var nworkers = min(_effective_workers(), max(1, nk_s))

    if riley:
        def riley_work(wid: Int) {
            imm fld_p, imm w_p, imm nk_s, imm plane, imm nworkers
        }:
            var chunk = (nk_s + nworkers - 1) // nworkers
            var k0 = wid * chunk
            var k1 = min(k0 + chunk, nk_s)
            var fld_w = fld_p
            for k in range(k0, k1):
                var k_base = k * plane
                var wk = w_p[unsafe_offset=k]
                def scale_vec[w: Int](p: Int) {mut fld_w, imm k_base, imm wk}:
                    fld_w.unsafe_store(
                        k_base + p,
                        fld_w.unsafe_load[width=w](k_base + p) * SIMD[DType.float64, w](wk),
                    )
                vectorize[SIMD_F64](plane, scale_vec)

        parallelize(riley_work, nworkers)
        var _keep_r = len(field) + len(weight)
        if _keep_r < 0:
            raise Error("py_vspng_apply: impossible span length")
        return PythonObject(None)

    if niter <= 0:
        return PythonObject(None)

    def sponge_level_work(wid: Int) {
        imm fld_p, imm lap_p, imm geom_p, imm coef_p,
        imm nk_s, imm nj, imm ni, imm plane, imm niter, imm nworkers
    }:
        var chunk = (nk_s + nworkers - 1) // nworkers
        var k0 = wid * chunk
        var k1 = min(k0 + chunk, nk_s)
        var fld_w = fld_p
        for k in range(k0, k1):
            var k_base = k * plane
            var ck = coef_p[unsafe_offset=k]
            for _iter in range(niter):
                for j in range(nj):
                    _del2_row_5pt(lap_p, fld_p, geom_p, k_base, j, nj, ni)
                def add_vec[w: Int](p: Int) {mut fld_w, imm lap_p, imm k_base, imm ck}:
                    fld_w.unsafe_store(
                        k_base + p,
                        fld_w.unsafe_load[width=w](k_base + p)
                        + SIMD[DType.float64, w](ck) * lap_p.unsafe_load[width=w](k_base + p),
                    )
                vectorize[SIMD_F64](plane, add_vec)

    parallelize(sponge_level_work, nworkers)
    var _keep = len(field) + len(lap) + len(geom) + len(coef)
    if _keep < 0:
        raise Error("py_vspng_apply: impossible span length")
    return PythonObject(None)
