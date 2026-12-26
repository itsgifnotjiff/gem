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

from std.math import max, min
from max.algorithm import parallelize
from std.python import PythonObject
from std.python.numpy import from_numpy_array
from gem_mojo_kernels.common import _effective_workers, _idx3, _flat_numpy


@always_inline
def _wrap(i: Int, n: Int) -> Int:
    if i < 0:
        return i + n
    if i >= n:
        return i - n
    return i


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

    var total = nk * nj
    var nworkers = min(_effective_workers(), max(1, total))

    def slice_work(wid: Int) {
        imm out, imm src, imm geom, imm nk, imm nj, imm ni, imm total, imm nworkers
    }:
        var chunk = (total + nworkers - 1) // nworkers
        var start = wid * chunk
        var end = min(start + chunk, total)
        for idx in range(start, end):
            var k = idx // nj
            var j = idx - k * nj
            var jm1 = _wrap(j - 1, nj)
            var jp1 = _wrap(j + 1, nj)
            var g0 = j * 5
            var gc = geom[g0]
            var gw = geom[g0 + 1]
            var ge = geom[g0 + 2]
            var gs = geom[g0 + 3]
            var gn = geom[g0 + 4]
            for i in range(ni):
                var im1 = _wrap(i - 1, ni)
                var ip1 = _wrap(i + 1, ni)
                out[_idx3(k, j, i, nj, ni)] = (
                    gc * src[_idx3(k, j, i, nj, ni)]
                    + gw * src[_idx3(k, j, im1, nj, ni)]
                    + ge * src[_idx3(k, j, ip1, nj, ni)]
                    + gs * src[_idx3(k, jm1, i, nj, ni)]
                    + gn * src[_idx3(k, jp1, i, nj, ni)]
                )

    parallelize(slice_work, nworkers)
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

    var total = nk * nj
    var nworkers = min(_effective_workers(), max(1, total))
    var npts = nk * nj * ni

    def copy_ft(wid: Int) {imm field, imm temp, imm npts, imm nworkers}:
        var chunk = (npts + nworkers - 1) // nworkers
        var start = wid * chunk
        var end = min(start + chunk, npts)
        for p in range(start, end):
            field[p] = temp[p]

    def diff_tf(wid: Int) {imm field, imm temp, imm npts, imm nworkers}:
        var chunk = (npts + nworkers - 1) // nworkers
        var start = wid * chunk
        var end = min(start + chunk, npts)
        for p in range(start, end):
            temp[p] = field[p] - temp[p]

    def lap_from_temp(wid: Int) {
        imm lap, imm temp, imm geom,
        imm nk, imm nj, imm ni, imm total, imm nworkers
    }:
        var chunk = (total + nworkers - 1) // nworkers
        var start = wid * chunk
        var end = min(start + chunk, total)
        for idx in range(start, end):
            var k = idx // nj
            var j = idx - k * nj
            var jm1 = _wrap(j - 1, nj)
            var jp1 = _wrap(j + 1, nj)
            var g0 = j * 5
            var gc = geom[g0]
            var gw = geom[g0 + 1]
            var ge = geom[g0 + 2]
            var gs = geom[g0 + 3]
            var gn = geom[g0 + 4]
            for i in range(ni):
                var im1 = _wrap(i - 1, ni)
                var ip1 = _wrap(i + 1, ni)
                lap[_idx3(k, j, i, nj, ni)] = (
                    gc * temp[_idx3(k, j, i, nj, ni)]
                    + gw * temp[_idx3(k, j, im1, nj, ni)]
                    + ge * temp[_idx3(k, j, ip1, nj, ni)]
                    + gs * temp[_idx3(k, jm1, i, nj, ni)]
                    + gn * temp[_idx3(k, jp1, i, nj, ni)]
                )

    def apply_last(wid: Int) {
        imm field, imm temp, imm lap, imm coef,
        imm nk, imm nj, imm ni, imm total, imm nworkers
    }:
        var chunk = (total + nworkers - 1) // nworkers
        var start = wid * chunk
        var end = min(start + chunk, total)
        for idx in range(start, end):
            var k = idx // nj
            var j = idx - k * nj
            var ck = coef[k]
            for i in range(ni):
                var p = _idx3(k, j, i, nj, ni)
                field[p] = field[p] + ck * lap[p]
                temp[p] = field[p]

    def apply_mid(wid: Int) {
        imm field, imm temp, imm lap, imm coef,
        imm nk, imm nj, imm ni, imm total, imm nworkers
    }:
        var chunk = (total + nworkers - 1) // nworkers
        var start = wid * chunk
        var end = min(start + chunk, total)
        for idx in range(start, end):
            var k = idx // nj
            var j = idx - k * nj
            var ck = coef[k]
            for i in range(ni):
                var p = _idx3(k, j, i, nj, ni)
                temp[p] = field[p] + ck * lap[p]

    for _iter in range(niter):
        for mm in range(1, dpwr + 1):
            if mm == 1:
                parallelize(copy_ft, nworkers)
            else:
                parallelize(diff_tf, nworkers)
            parallelize(lap_from_temp, nworkers)
            if mm == dpwr:
                parallelize(apply_last, nworkers)
            else:
                parallelize(apply_mid, nworkers)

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

    var total = nk_s * nj
    var nworkers = min(_effective_workers(), max(1, total))

    if riley:
        def riley_work(wid: Int) {
            imm field, imm weight, imm nj, imm ni, imm total, imm nworkers
        }:
            var chunk = (total + nworkers - 1) // nworkers
            var start = wid * chunk
            var end = min(start + chunk, total)
            for idx in range(start, end):
                var k = idx // nj
                var j = idx - k * nj
                var wk = weight[k]
                for i in range(ni):
                    var p = _idx3(k, j, i, nj, ni)
                    field[p] = field[p] * wk
        parallelize(riley_work, nworkers)
        return PythonObject(None)

    if niter <= 0:
        return PythonObject(None)

    def lap_from_field(wid: Int) {
        imm lap, imm field, imm geom,
        imm nj, imm ni, imm total, imm nworkers
    }:
        var chunk = (total + nworkers - 1) // nworkers
        var start = wid * chunk
        var end = min(start + chunk, total)
        for idx in range(start, end):
            var k = idx // nj
            var j = idx - k * nj
            var jm1 = _wrap(j - 1, nj)
            var jp1 = _wrap(j + 1, nj)
            var g0 = j * 5
            var gc = geom[g0]
            var gw = geom[g0 + 1]
            var ge = geom[g0 + 2]
            var gs = geom[g0 + 3]
            var gn = geom[g0 + 4]
            for i in range(ni):
                var im1 = _wrap(i - 1, ni)
                var ip1 = _wrap(i + 1, ni)
                lap[_idx3(k, j, i, nj, ni)] = (
                    gc * field[_idx3(k, j, i, nj, ni)]
                    + gw * field[_idx3(k, j, im1, nj, ni)]
                    + ge * field[_idx3(k, j, ip1, nj, ni)]
                    + gs * field[_idx3(k, jm1, i, nj, ni)]
                    + gn * field[_idx3(k, jp1, i, nj, ni)]
                )

    def apply_sponge(wid: Int) {
        imm field, imm lap, imm coef,
        imm nj, imm ni, imm total, imm nworkers
    }:
        var chunk = (total + nworkers - 1) // nworkers
        var start = wid * chunk
        var end = min(start + chunk, total)
        for idx in range(start, end):
            var k = idx // nj
            var j = idx - k * nj
            var ck = coef[k]
            for i in range(ni):
                var p = _idx3(k, j, i, nj, ni)
                field[p] = field[p] + ck * lap[p]

    for _iter in range(niter):
        parallelize(lap_from_field, nworkers)
        parallelize(apply_sponge, nworkers)

    return PythonObject(None)
