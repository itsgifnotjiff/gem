# Mojo 1.2 kernels for Arakawa C-grid horizontal metrics (set_geomh.F90)
# and FISL-P Charney-Phillips vertical coordinate arrays (set_zeta.F90).

from max.algorithm import parallelize
from std.ffi import external_call
from std.math import acos, cos, log, sin, tan, max, min
from std.python import PythonObject
from std.python.numpy import from_numpy_array
from gem_mojo_kernels.common import _effective_workers, _idx2, _flat_numpy


def py_build_horizontal_metrics(
    x_arr: PythonObject,
    xu_arr: PythonObject,
    y_arr: PythonObject,
    yv_arr: PythonObject,
    cy_arr: PythonObject,
    cyv_arr: PythonObject,
    inv_dx_m_arr: PythonObject,
    inv_dy_m_arr: PythonObject,
    tyoa_arr: PythonObject,
    tyoav_arr: PythonObject,
    fcor_u_arr: PythonObject,
    fcor_v_arr: PythonObject,
    area_arr: PythonObject,
    meta: PythonObject,
) raises -> PythonObject:
    """Fill Arakawa C-grid float64 metrics in-place (Chunk 1.1).

    meta = (ni, nj, dx_deg, dy_deg, x0_deg, y0_deg, radius, omega, spherical_int)
    """
    var ni = Int(py=meta[0])
    var nj = Int(py=meta[1])
    var d2r = acos(Float64(-1.0)) / Float64(180.0)
    var hx = Float64(py=meta[2]) * d2r
    var hy = Float64(py=meta[3]) * d2r
    var x0 = Float64(py=meta[4]) * d2r
    var y0 = Float64(py=meta[5]) * d2r
    var radius = Float64(py=meta[6])
    var omega = Float64(py=meta[7])
    var spherical = Int(py=meta[8]) != 0

    var x_o = _flat_numpy(x_arr)
    var xu_o = _flat_numpy(xu_arr)
    var y_o = _flat_numpy(y_arr)
    var yv_o = _flat_numpy(yv_arr)
    var cy_o = _flat_numpy(cy_arr)
    var cyv_o = _flat_numpy(cyv_arr)
    var idxm_o = _flat_numpy(inv_dx_m_arr)
    var idym_o = _flat_numpy(inv_dy_m_arr)
    var tyoa_o = _flat_numpy(tyoa_arr)
    var tyoav_o = _flat_numpy(tyoav_arr)
    var fu_o = _flat_numpy(fcor_u_arr)
    var fv_o = _flat_numpy(fcor_v_arr)
    var area_o = _flat_numpy(area_arr)

    var x = from_numpy_array[DType.float64](x_o)
    var xu = from_numpy_array[DType.float64](xu_o)
    var y = from_numpy_array[DType.float64](y_o)
    var yv = from_numpy_array[DType.float64](yv_o)
    var cy = from_numpy_array[DType.float64](cy_o)
    var cyv = from_numpy_array[DType.float64](cyv_o)
    var inv_dx_m = from_numpy_array[DType.float64](idxm_o)
    var inv_dy_m = from_numpy_array[DType.float64](idym_o)
    var tyoa = from_numpy_array[DType.float64](tyoa_o)
    var tyoav = from_numpy_array[DType.float64](tyoav_o)
    var fcor_u = from_numpy_array[DType.float64](fu_o)
    var fcor_v = from_numpy_array[DType.float64](fv_o)
    var area = from_numpy_array[DType.float64](area_o)

    for i in range(ni):
        var xi = x0 + Float64(i) * hx
        x[i] = xi
        xu[i] = xi + Float64(0.5) * hx

    var inv_dy_v = Float64(1.0) / (radius * hy)
    var r2_hx_hy = radius * radius * hx * hy
    var two_omega = Float64(2.0) * omega

    for j in range(nj):
        var yj = y0 + Float64(j) * hy
        var yvj = yj + Float64(0.5) * hy
        var cyj = cos(yj)
        var cyvj = cos(yvj)
        y[j] = yj
        yv[j] = yvj
        cy[j] = cyj
        cyv[j] = cyvj
        inv_dx_m[j] = Float64(1.0) / (radius * cyj * hx)
        inv_dy_m[j] = inv_dy_v / cyj
        if spherical:
            tyoa[j] = tan(yj) / radius
            tyoav[j] = tan(yvj) / radius
        else:
            tyoa[j] = Float64(0.0)
            tyoav[j] = Float64(0.0)

    var nworkers = min(_effective_workers(), max(1, nj))

    def fill_rows(jid: Int) {
        imm y, imm yv, imm cy, imm fcor_u, imm fcor_v, imm area,
        imm nj, imm ni, imm nworkers, imm two_omega, imm r2_hx_hy
    }:
        var chunk = (nj + nworkers - 1) // nworkers
        var j0 = jid * chunk
        var j1 = min(j0 + chunk, nj)
        for j in range(j0, j1):
            var fu_val = two_omega * sin(y[j])
            var fv_val = two_omega * sin(yv[j])
            var ar_val = r2_hx_hy * cy[j]
            var row_off = j * ni
            for i in range(ni):
                fcor_u[row_off + i] = fu_val
                fcor_v[row_off + i] = fv_val
                area[row_off + i] = ar_val

    parallelize(fill_rows, nworkers)
    return PythonObject(None)


def py_build_vertical_grid_fislp(
    hyb_arr: PythonObject,
    a_m_arr: PythonObject,
    b_m_arr: PythonObject,
    a_t_arr: PythonObject,
    b_t_arr: PythonObject,
    z_m_arr: PythonObject,
    z_t_arr: PythonObject,
    z_x_arr: PythonObject,
    dz_m_arr: PythonObject,
    dz_t_arr: PythonObject,
    idz_m_arr: PythonObject,
    idz_t_arr: PythonObject,
    dbdz_m_arr: PythonObject,
    dbdz_t_arr: PythonObject,
    wp_m_arr: PythonObject,
    wm_m_arr: PythonObject,
    wp_t_arr: PythonObject,
    wm_t_arr: PythonObject,
    wp_M_arr: PythonObject,
    wm_M_arr: PythonObject,
    wp_A_arr: PythonObject,
    wm_A_arr: PythonObject,
    wp_C_arr: PythonObject,
    wm_C_arr: PythonObject,
    wpstar_arr: PythonObject,
    wmstar_arr: PythonObject,
    bzz_arr: PythonObject,
    onezero_arr: PythonObject,
    meta: PythonObject,
) raises -> PythonObject:
    """Fill FISL-P Charney-Phillips vertical coordinate arrays in-place (Chunk 1.2).

    meta = (nk, rcoef1, rcoef2, pref, autobar_int)
    """
    var nk = Int(py=meta[0])
    var rcoef1 = Float64(py=meta[1])
    var rcoef2 = Float64(py=meta[2])
    var pref = Float64(py=meta[3])
    var autobar = Int(py=meta[4]) != 0

    var hyb_o = _flat_numpy(hyb_arr)
    var am_o = _flat_numpy(a_m_arr)
    var bm_o = _flat_numpy(b_m_arr)
    var at_o = _flat_numpy(a_t_arr)
    var bt_o = _flat_numpy(b_t_arr)
    var zm_o = _flat_numpy(z_m_arr)
    var zt_o = _flat_numpy(z_t_arr)
    var zx_o = _flat_numpy(z_x_arr)
    var dzm_o = _flat_numpy(dz_m_arr)
    var dzt_o = _flat_numpy(dz_t_arr)
    var idzm_o = _flat_numpy(idz_m_arr)
    var idzt_o = _flat_numpy(idz_t_arr)
    var dbm_o = _flat_numpy(dbdz_m_arr)
    var dbt_o = _flat_numpy(dbdz_t_arr)
    var wpm_o = _flat_numpy(wp_m_arr)
    var wmm_o = _flat_numpy(wm_m_arr)
    var wpt_o = _flat_numpy(wp_t_arr)
    var wmt_o = _flat_numpy(wm_t_arr)
    var wpM_o = _flat_numpy(wp_M_arr)
    var wmM_o = _flat_numpy(wm_M_arr)
    var wpA_o = _flat_numpy(wp_A_arr)
    var wmA_o = _flat_numpy(wm_A_arr)
    var wpC_o = _flat_numpy(wp_C_arr)
    var wmC_o = _flat_numpy(wm_C_arr)
    var wps_o = _flat_numpy(wpstar_arr)
    var wms_o = _flat_numpy(wmstar_arr)
    var bzz_o = _flat_numpy(bzz_arr)
    var oz_o = _flat_numpy(onezero_arr)

    var hyb = from_numpy_array[DType.float64](hyb_o)
    var a_m = from_numpy_array[DType.float64](am_o)
    var b_m = from_numpy_array[DType.float64](bm_o)
    var a_t = from_numpy_array[DType.float64](at_o)
    var b_t = from_numpy_array[DType.float64](bt_o)
    var z_m = from_numpy_array[DType.float64](zm_o)
    var z_t = from_numpy_array[DType.float64](zt_o)
    var z_x = from_numpy_array[DType.float64](zx_o)
    var dz_m = from_numpy_array[DType.float64](dzm_o)
    var dz_t = from_numpy_array[DType.float64](dzt_o)
    var idz_m = from_numpy_array[DType.float64](idzm_o)
    var idz_t = from_numpy_array[DType.float64](idzt_o)
    var dbdz_m = from_numpy_array[DType.float64](dbm_o)
    var dbdz_t = from_numpy_array[DType.float64](dbt_o)
    var wp_m = from_numpy_array[DType.float64](wpm_o)
    var wm_m = from_numpy_array[DType.float64](wmm_o)
    var wp_t = from_numpy_array[DType.float64](wpt_o)
    var wm_t = from_numpy_array[DType.float64](wmt_o)
    var wp_M = from_numpy_array[DType.float64](wpM_o)
    var wm_M = from_numpy_array[DType.float64](wmM_o)
    var wp_A = from_numpy_array[DType.float64](wpA_o)
    var wm_A = from_numpy_array[DType.float64](wmA_o)
    var wp_C = from_numpy_array[DType.float64](wpC_o)
    var wm_C = from_numpy_array[DType.float64](wmC_o)
    var wpstar = from_numpy_array[DType.float64](wps_o)
    var wmstar = from_numpy_array[DType.float64](wms_o)
    var bzz = from_numpy_array[DType.float64](bzz_o)
    var onezero = from_numpy_array[DType.float64](oz_o)

    var zsrf = log(pref)
    for k in range(nk):
        a_m[k] = log(hyb[k] * pref)
    a_m[nk] = zsrf
    var ztop = Float64(0.5) * (Float64(3.0) * a_m[0] - a_m[1])

    for k in range(nk - 1):
        a_t[k] = Float64(0.5) * (a_m[k] + a_m[k + 1])
    a_t[nk - 1] = zsrf if autobar else Float64(0.5) * (a_m[nk - 1] + zsrf)
    a_t[nk] = zsrf

    var span = zsrf - ztop
    for k in range(nk + 1):
        var eta_m = min(max((a_m[k] - ztop) / span, Float64(0.0)), Float64(1.0))
        var exp_m = rcoef2 - (rcoef2 - rcoef1) * eta_m
        if k == nk:
            b_m[k] = Float64(1.0)
        elif eta_m <= Float64(0.0):
            b_m[k] = Float64(0.0)
        else:
            b_m[k] = external_call["pow", Float64](eta_m, exp_m)

        var eta_t = min(max((a_t[k] - ztop) / span, Float64(0.0)), Float64(1.0))
        var exp_t = rcoef2 - (rcoef2 - rcoef1) * eta_t
        if k == nk:
            b_t[k] = Float64(1.0)
        elif eta_t <= Float64(0.0):
            b_t[k] = Float64(0.0)
        else:
            b_t[k] = external_call["pow", Float64](eta_t, exp_t)

    z_m[0] = ztop
    z_t[0] = ztop
    z_x[0] = ztop
    for k in range(nk + 1):
        z_m[k + 1] = a_m[k]
        z_t[k + 1] = a_t[k]
    for k in range(nk - 1):
        z_x[k + 1] = a_t[k]
    z_x[nk] = zsrf

    for k in range(nk):
        dz_m[k] = z_x[k + 1] - z_x[k]
        idz_m[k] = Float64(1.0) / dz_m[k]
        dz_t[k] = z_m[k + 2] - z_m[k + 1]
        idz_t[k] = Float64(1.0) / dz_t[k]
        dbdz_t[k] = (b_m[k + 1] - b_m[k]) * idz_t[k]
        if autobar:
            dbdz_m[k] = Float64(1.0) / (zsrf - z_m[1])
        elif k == 0:
            dbdz_m[k] = b_t[0] * idz_m[0]
        elif k == nk - 1:
            dbdz_m[k] = (Float64(1.0) - b_t[nk - 2]) * idz_m[nk - 1]
        else:
            dbdz_m[k] = (b_t[k] - b_t[k - 1]) * idz_m[k]

        wm_M[k] = (z_t[k + 1] - z_m[k + 1]) / (z_t[k + 1] - z_t[k])
        wp_M[k] = Float64(1.0) - wm_M[k]
        wm_C[k] = (z_x[k + 1] - z_m[k + 1]) / (z_x[k + 1] - z_x[k])
        wp_C[k] = Float64(1.0) - wm_C[k]
        wm_A[k] = (z_m[k + 1] - z_x[k]) / (z_x[k + 1] - z_x[k])
        wp_A[k] = Float64(1.0) - wm_A[k]
        wm_m[k] = wm_A[k]
        wp_m[k] = wp_A[k]
        wp_t[k] = Float64(1.0) if k == nk - 1 else Float64(0.5)
        wm_t[k] = Float64(0.0) if k == nk - 1 else Float64(0.5)
        wmstar[k] = Float64(0.0)
        wpstar[k] = Float64(1.0)

    if not autobar:
        wmstar[nk - 1] = Float64(0.5) * dz_t[nk - 1] / dz_m[nk - 1]
        wpstar[nk - 1] = Float64(1.0) - wmstar[nk - 1]
        wp_m[nk - 1] = wpstar[nk - 1] * wp_A[nk - 1]
        wm_m[nk - 1] = Float64(1.0) - wp_m[nk - 1]

    for k in range(nk):
        if k == 0:
            bzz[k] = wp_m[0] * b_t[0]
        elif k == nk - 1:
            bzz[k] = wp_m[k] + wm_m[k] * b_t[k - 1]
        else:
            bzz[k] = wp_m[k] * b_t[k] + wm_m[k] * b_t[k - 1]

    onezero[0] = Float64(0.0)
    for k in range(1, nk + 1):
        onezero[k] = Float64(1.0)

    return PythonObject(None)
