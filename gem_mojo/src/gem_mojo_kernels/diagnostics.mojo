# Parallel + SIMD Mojo 1.2 kernels for FISL-P diagnostics:
#   - diag_fip_fislp (src/gemdyn/src/base/diag_fip.F90)
#   - diag_mu_fislp  (src/gemdyn/src/base/diag_mu.F90)
#
# Memory layout: row-major (nk, nj, ni) / (nk+1, nj, ni) / (nj, ni).
# Parallelization: across j rows via max.algorithm.parallelize, marching
# sequentially in k while vectorizing across contiguous i (100% coalesced).

from max.algorithm import parallelize
from std.math import exp, max, min
from std.python import PythonObject
from std.python.numpy import from_numpy_array
from gem_mojo_kernels.common import (
    RGASD,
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

    var nworkers = min(_effective_workers(), max(1, nj))

    def row_work(jid: Int) {
        imm fip, imm s, imm sl, imm t, imm q, imm fis0,
        imm dz_t, imm dbdz_t, imm dcdz_t, imm wpstar, imm wmstar,
        imm wp_t, imm wm_t, imm onezero,
        imm nk, imm nj, imm ni, imm nworkers, imm tstr, imm hydrostatic
    }:
        var chunk = (nj + nworkers - 1) // nworkers
        var j0 = jid * chunk
        var j1 = min(j0 + chunk, nj)
        var plane = nj * ni
        for j in range(j0, j1):
            var row_off = j * ni
            var srf_base = nk * plane + row_off
            for i in range(ni):
                fip[srf_base + i] = fis0[row_off + i]

            for k_rev in range(nk):
                var k = nk - 1 - k_rev
                var km = k - 1 if k > 0 else 0
                var w1 = RGASD * dz_t[k]
                var db = dbdz_t[k]
                var dc = dcdz_t[k]
                var k_base = k * plane + row_off
                var kp1_base = (k + 1) * plane + row_off
                if hydrostatic:
                    for i in range(ni):
                        var metric = Float64(1.0) + db * s[row_off + i] + dc * sl[row_off + i]
                        fip[k_base + i] = fip[kp1_base + i] + w1 * (t[k_base + i] * metric - tstr)
                else:
                    var km_base = km * plane + row_off
                    var wps = wpstar[k]
                    var wms = wmstar[k]
                    var wpt = wp_t[k]
                    var wmt = wm_t[k] * onezero[k]
                    for i in range(ni):
                        var qk = q[k_base + i]
                        var qkp1 = q[kp1_base + i]
                        var qkm = q[km_base + i]
                        var qbar = wps * qkp1 + wms * Float64(0.5) * (qk + qkm)
                        qbar = wpt * qbar + wmt * qk
                        var metric = Float64(1.0) + db * s[row_off + i] + dc * sl[row_off + i]
                        fip[k_base + i] = fip[kp1_base + i] + w1 * (
                            t[k_base + i] * exp(-qbar) * metric - tstr
                        )

    parallelize(row_work, nworkers)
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

    var nworkers = min(_effective_workers(), max(1, nk * nj))

    def slice_work(wid: Int) {
        imm mu, imm q, imm s, imm sl, imm idz_t, imm dbdz_t, imm dcdz_t,
        imm wpstar, imm wmstar, imm wp_t, imm wm_t,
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
            var idz = idz_t[k]
            var db = dbdz_t[k]
            var dc = dcdz_t[k]
            var wps = wpstar[k]
            var wms = wmstar[k]
            var wpt = wp_t[k]
            var wmt = wm_t[k]
            for i in range(ni):
                var w1 = Float64(1.0) + db * s[row_off + i] + dc * sl[row_off + i]
                var qk = q[k_base + i]
                var qkp1 = q[kp1_base + i]
                var qkm = q[km_base + i]
                var dqdz = idz * (qkp1 - qk) / w1
                var qbar = wps * qkp1 + wms * Float64(0.5) * (qk + qkm)
                qbar = wpt * qbar + wmt * qk
                mu[k_base + i] = exp(qbar) * (dqdz + Float64(1.0)) - Float64(1.0)

    parallelize(slice_work, nworkers)
    return PythonObject(None)
