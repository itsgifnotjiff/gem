# Parallel + SIMD Mojo 1.2 kernels for FISL-P diagnostics:
#   - diag_fip_fislp (src/gemdyn/src/base/diag_fip.F90)
#   - diag_mu_fislp  (src/gemdyn/src/base/diag_mu.F90)
#
# Memory layout: row-major (nk, nj, ni) / (nk+1, nj, ni) / (nj, ni).
# Parallelization: across j rows via max.algorithm.parallelize, marching
# sequentially in k while vectorizing across contiguous i (100% coalesced).

from std.algorithm import vectorize
from max.algorithm import parallelize
from std.math import exp, max, min
from std.python import PythonObject
from std.python.numpy import from_numpy_array
from gem_mojo_kernels.common import (
    RGASD,
    SIMD_F64,
    _effective_workers,
    _idx2,
    _idx3,
    _flat_numpy,
)


def py_diag_fip_fislp(
    fip_arr: PythonObject,
    s_arr: PythonObject,
    sl_arr: PythonObject,
    t_arr: PythonObject,
    q_arr: PythonObject,
    fis0_arr: PythonObject,
    dz_t_arr: PythonObject,
    dbdz_t_arr: PythonObject,
    dcdz_t_arr: PythonObject,
    wpstar_arr: PythonObject,
    wmstar_arr: PythonObject,
    wp_t_arr: PythonObject,
    wm_t_arr: PythonObject,
    onezero_arr: PythonObject,
    meta: PythonObject,
) raises -> PythonObject:
    """Upward vertical integration for geopotential perturbation phi' (float64).

    meta = (nk, nj, ni, tstr, hydrostatic_int)
    """
    var nk = Int(py=meta[0])
    var nj = Int(py=meta[1])
    var ni = Int(py=meta[2])
    var tstr = Float64(py=meta[3])
    var hydrostatic = Int(py=meta[4]) != 0

    var fip_o = _flat_numpy(fip_arr)
    var s_o = _flat_numpy(s_arr)
    var sl_o = _flat_numpy(sl_arr)
    var t_o = _flat_numpy(t_arr)
    var q_o = _flat_numpy(q_arr)
    var fis0_o = _flat_numpy(fis0_arr)
    var dzt_o = _flat_numpy(dz_t_arr)
    var dbt_o = _flat_numpy(dbdz_t_arr)
    var dct_o = _flat_numpy(dcdz_t_arr)
    var wps_o = _flat_numpy(wpstar_arr)
    var wms_o = _flat_numpy(wmstar_arr)
    var wpt_o = _flat_numpy(wp_t_arr)
    var wmt_o = _flat_numpy(wm_t_arr)
    var oz_o = _flat_numpy(onezero_arr)

    var fip = from_numpy_array[DType.float64](fip_o)
    var s = from_numpy_array[DType.float64](s_o)
    var sl = from_numpy_array[DType.float64](sl_o)
    var t = from_numpy_array[DType.float64](t_o)
    var q = from_numpy_array[DType.float64](q_o)
    var fis0 = from_numpy_array[DType.float64](fis0_o)
    var dz_t = from_numpy_array[DType.float64](dzt_o)
    var dbdz_t = from_numpy_array[DType.float64](dbt_o)
    var dcdz_t = from_numpy_array[DType.float64](dct_o)
    var wpstar = from_numpy_array[DType.float64](wps_o)
    var wmstar = from_numpy_array[DType.float64](wms_o)
    var wp_t = from_numpy_array[DType.float64](wpt_o)
    var wm_t = from_numpy_array[DType.float64](wmt_o)
    var onezero = from_numpy_array[DType.float64](oz_o)

    var fip_p = fip.unsafe_ptr()
    var s_p = s.unsafe_ptr()
    var sl_p = sl.unsafe_ptr()
    var t_p = t.unsafe_ptr()
    var q_p = q.unsafe_ptr()
    var fis0_p = fis0.unsafe_ptr()
    var dzt_p = dz_t.unsafe_ptr()
    var db_p = dbdz_t.unsafe_ptr()
    var dc_p = dcdz_t.unsafe_ptr()
    var wps_p = wpstar.unsafe_ptr()
    var wms_p = wmstar.unsafe_ptr()
    var wpt_p = wp_t.unsafe_ptr()
    var wmt_p = wm_t.unsafe_ptr()
    var oz_p = onezero.unsafe_ptr()

    var nworkers = min(_effective_workers(), max(1, nj))

    def row_work(jid: Int) {
        imm fip_p, imm s_p, imm sl_p, imm t_p, imm q_p, imm fis0_p,
        imm dzt_p, imm db_p, imm dc_p, imm wps_p, imm wms_p,
        imm wpt_p, imm wmt_p, imm oz_p,
        imm nk, imm nj, imm ni, imm nworkers, imm tstr, imm hydrostatic
    }:
        var chunk = (nj + nworkers - 1) // nworkers
        var j0 = jid * chunk
        var j1 = min(j0 + chunk, nj)
        var plane = nj * ni
        var fip_w = fip_p
        for j in range(j0, j1):
            var row_off = j * ni
            var srf_base = nk * plane + row_off

            def init_srf[w: Int](i: Int) {mut fip_w, imm fis0_p, imm srf_base, imm row_off}:
                fip_w.unsafe_store(srf_base + i, fis0_p.unsafe_load[width=w](row_off + i))

            vectorize[SIMD_F64](ni, init_srf)

            for k_rev in range(nk):
                var k = nk - 1 - k_rev
                var km = k - 1 if k > 0 else 0
                var w1 = RGASD * dzt_p[unsafe_offset=k]
                var db = db_p[unsafe_offset=k]
                var dc = dc_p[unsafe_offset=k]
                var k_base = k * plane + row_off
                var kp1_base = (k + 1) * plane + row_off
                if hydrostatic:
                    def hydro_vec[w: Int](i: Int) {
                        mut fip_w, imm s_p, imm sl_p, imm t_p,
                        imm k_base, imm kp1_base, imm row_off,
                        imm w1, imm db, imm dc, imm tstr
                    }:
                        var metric = (
                            SIMD[DType.float64, w](1.0)
                            + SIMD[DType.float64, w](db) * s_p.unsafe_load[width=w](row_off + i)
                            + SIMD[DType.float64, w](dc) * sl_p.unsafe_load[width=w](row_off + i)
                        )
                        var val = (
                            fip_w.unsafe_load[width=w](kp1_base + i)
                            + SIMD[DType.float64, w](w1)
                            * (t_p.unsafe_load[width=w](k_base + i) * metric - SIMD[DType.float64, w](tstr))
                        )
                        fip_w.unsafe_store(k_base + i, val)

                    vectorize[SIMD_F64](ni, hydro_vec)
                else:
                    var km_base = km * plane + row_off
                    var wps = wps_p[unsafe_offset=k]
                    var wms = wms_p[unsafe_offset=k]
                    var wpt = wpt_p[unsafe_offset=k]
                    var wmt = wmt_p[unsafe_offset=k] * oz_p[unsafe_offset=k]

                    def nh_vec[w: Int](i: Int) {
                        mut fip_w, imm s_p, imm sl_p, imm t_p, imm q_p,
                        imm k_base, imm kp1_base, imm km_base, imm row_off,
                        imm w1, imm db, imm dc, imm tstr,
                        imm wps, imm wms, imm wpt, imm wmt
                    }:
                        var qk = q_p.unsafe_load[width=w](k_base + i)
                        var qkp1 = q_p.unsafe_load[width=w](kp1_base + i)
                        var qkm = q_p.unsafe_load[width=w](km_base + i)
                        var qbar = (
                            SIMD[DType.float64, w](wps) * qkp1
                            + SIMD[DType.float64, w](wms * 0.5) * (qk + qkm)
                        )
                        qbar = SIMD[DType.float64, w](wpt) * qbar + SIMD[DType.float64, w](wmt) * qk
                        var metric = (
                            SIMD[DType.float64, w](1.0)
                            + SIMD[DType.float64, w](db) * s_p.unsafe_load[width=w](row_off + i)
                            + SIMD[DType.float64, w](dc) * sl_p.unsafe_load[width=w](row_off + i)
                        )
                        var val = (
                            fip_w.unsafe_load[width=w](kp1_base + i)
                            + SIMD[DType.float64, w](w1)
                            * (t_p.unsafe_load[width=w](k_base + i) * exp(-qbar) * metric - SIMD[DType.float64, w](tstr))
                        )
                        fip_w.unsafe_store(k_base + i, val)

                    vectorize[SIMD_F64](ni, nh_vec)

    parallelize(row_work, nworkers)
    var _keep = (
        len(fip) + len(s) + len(sl) + len(t) + len(q) + len(fis0)
        + len(dz_t) + len(dbdz_t) + len(dcdz_t) + len(wpstar) + len(wmstar)
        + len(wp_t) + len(wm_t) + len(onezero)
    )
    if _keep < 0:
        raise Error("py_diag_fip_fislp: impossible span length")
    return PythonObject(None)


def py_diag_mu_fislp(
    mu_arr: PythonObject,
    q_arr: PythonObject,
    s_arr: PythonObject,
    sl_arr: PythonObject,
    idz_t_arr: PythonObject,
    dbdz_t_arr: PythonObject,
    dcdz_t_arr: PythonObject,
    wpstar_arr: PythonObject,
    wmstar_arr: PythonObject,
    wp_t_arr: PythonObject,
    wm_t_arr: PythonObject,
    meta: PythonObject,
) raises -> PythonObject:
    """Compute non-hydrostatic ratio mu = dp/dpi - 1 (float64).

    meta = (nk, nj, ni)
    """
    var nk = Int(py=meta[0])
    var nj = Int(py=meta[1])
    var ni = Int(py=meta[2])

    var mu_o = _flat_numpy(mu_arr)
    var q_o = _flat_numpy(q_arr)
    var s_o = _flat_numpy(s_arr)
    var sl_o = _flat_numpy(sl_arr)
    var idzt_o = _flat_numpy(idz_t_arr)
    var dbt_o = _flat_numpy(dbdz_t_arr)
    var dct_o = _flat_numpy(dcdz_t_arr)
    var wps_o = _flat_numpy(wpstar_arr)
    var wms_o = _flat_numpy(wmstar_arr)
    var wpt_o = _flat_numpy(wp_t_arr)
    var wmt_o = _flat_numpy(wm_t_arr)

    var mu = from_numpy_array[DType.float64](mu_o)
    var q = from_numpy_array[DType.float64](q_o)
    var s = from_numpy_array[DType.float64](s_o)
    var sl = from_numpy_array[DType.float64](sl_o)
    var idz_t = from_numpy_array[DType.float64](idzt_o)
    var dbdz_t = from_numpy_array[DType.float64](dbt_o)
    var dcdz_t = from_numpy_array[DType.float64](dct_o)
    var wpstar = from_numpy_array[DType.float64](wps_o)
    var wmstar = from_numpy_array[DType.float64](wms_o)
    var wp_t = from_numpy_array[DType.float64](wpt_o)
    var wm_t = from_numpy_array[DType.float64](wmt_o)

    var mu_p = mu.unsafe_ptr()
    var q_p = q.unsafe_ptr()
    var s_p = s.unsafe_ptr()
    var sl_p = sl.unsafe_ptr()
    var idz_p = idz_t.unsafe_ptr()
    var db_p = dbdz_t.unsafe_ptr()
    var dc_p = dcdz_t.unsafe_ptr()
    var wps_p = wpstar.unsafe_ptr()
    var wms_p = wmstar.unsafe_ptr()
    var wpt_p = wp_t.unsafe_ptr()
    var wmt_p = wm_t.unsafe_ptr()

    var nworkers = min(_effective_workers(), max(1, nk * nj))

    def slice_work(wid: Int) {
        imm mu_p, imm q_p, imm s_p, imm sl_p, imm idz_p, imm db_p, imm dc_p,
        imm wps_p, imm wms_p, imm wpt_p, imm wmt_p,
        imm nk, imm nj, imm ni, imm nworkers
    }:
        var total = nk * nj
        var chunk = (total + nworkers - 1) // nworkers
        var start = wid * chunk
        var end = min(start + chunk, total)
        var plane = nj * ni
        for idx in range(start, end):
            var k = idx // nj
            var j = idx - k * nj
            var km = k - 1 if k > 0 else 0
            var row_off = j * ni
            var k_base = k * plane + row_off
            var kp1_base = (k + 1) * plane + row_off
            var km_base = km * plane + row_off
            var idz = idz_p[unsafe_offset=k]
            var db = db_p[unsafe_offset=k]
            var dc = dc_p[unsafe_offset=k]
            var wps = wps_p[unsafe_offset=k]
            var wms = wms_p[unsafe_offset=k]
            var wpt = wpt_p[unsafe_offset=k]
            var wmt = wmt_p[unsafe_offset=k]

            var mu_w = mu_p

            def mu_vec[w: Int](i: Int) {
                mut mu_w, imm q_p, imm s_p, imm sl_p,
                imm k_base, imm kp1_base, imm km_base, imm row_off,
                imm idz, imm db, imm dc, imm wps, imm wms, imm wpt, imm wmt
            }:
                var one = SIMD[DType.float64, w](1.0)
                var w1 = (
                    one
                    + SIMD[DType.float64, w](db) * s_p.unsafe_load[width=w](row_off + i)
                    + SIMD[DType.float64, w](dc) * sl_p.unsafe_load[width=w](row_off + i)
                )
                var qk = q_p.unsafe_load[width=w](k_base + i)
                var qkp1 = q_p.unsafe_load[width=w](kp1_base + i)
                var qkm = q_p.unsafe_load[width=w](km_base + i)
                var dqdz = SIMD[DType.float64, w](idz) * (qkp1 - qk) / w1
                var qbar = (
                    SIMD[DType.float64, w](wps) * qkp1
                    + SIMD[DType.float64, w](wms * 0.5) * (qk + qkm)
                )
                qbar = SIMD[DType.float64, w](wpt) * qbar + SIMD[DType.float64, w](wmt) * qk
                mu_w.unsafe_store(k_base + i, exp(qbar) * (dqdz + one) - one)

            vectorize[SIMD_F64](ni, mu_vec)

    parallelize(slice_work, nworkers)
    var _keep = (
        len(mu) + len(q) + len(s) + len(sl) + len(idz_t) + len(dbdz_t)
        + len(dcdz_t) + len(wpstar) + len(wmstar) + len(wp_t) + len(wm_t)
    )
    if _keep < 0:
        raise Error("py_diag_mu_fislp: impossible span length")
    return PythonObject(None)
