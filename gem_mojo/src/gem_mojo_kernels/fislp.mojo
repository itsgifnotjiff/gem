# Parallel + SIMD Mojo 1.2 kernels for FISL-P core stages:
#   - fislp_rhs  (src/gemdyn/src/base/fislp_rhs.F90)
#   - fislp_pre  (src/gemdyn/src/base/pre.F90)
#   - fislp_nli  (src/gemdyn/src/base/nli.F90)
#   - fislp_bac  (src/gemdyn/src/base/bac.F90)
#
# Discrete algebra matches validation/gem_val/canonical/fislp_step.py on a
# doubly-periodic Cartesian C-grid (constant inv_dx / inv_dy, no Coriolis).
# Memory layout: row-major (nk, nj, ni) / (nk+1, nj, ni) / (nj, ni).
# All accumulation is DType.float64. Parallelization is over (k, j) or j.

from std.algorithm import vectorize
from max.algorithm import parallelize
from std.math import exp, log, max, min
from std.python import PythonObject
from std.python.numpy import from_numpy_array
from gem_mojo_kernels.common import (
    CAPPA,
    GRAV,
    RGASD,
    SIMD_F64,
    _effective_workers,
    _flat_numpy,
)


@always_inline
def _ip1(i: Int, ni: Int) -> Int:
    return i + 1 if i + 1 < ni else 0


@always_inline
def _im1(i: Int, ni: Int) -> Int:
    return i - 1 if i > 0 else ni - 1


@always_inline
def _jp1(j: Int, nj: Int) -> Int:
    return j + 1 if j + 1 < nj else 0


@always_inline
def _jm1(j: Int, nj: Int) -> Int:
    return j - 1 if j > 0 else nj - 1


def py_fislp_rhs(
    ru_arr: PythonObject,
    rv_arr: PythonObject,
    rc_arr: PythonObject,
    rt_arr: PythonObject,
    rw_arr: PythonObject,
    rf_arr: PythonObject,
    u_arr: PythonObject,
    v_arr: PythonObject,
    w_arr: PythonObject,
    t_arr: PythonObject,
    zd_arr: PythonObject,
    s_arr: PythonObject,
    sl_arr: PythonObject,
    q_arr: PythonObject,
    fip_arr: PythonObject,
    mu_arr: PythonObject,
    bm_arr: PythonObject,
    cm_arr: PythonObject,
    idzm_arr: PythonObject,
    dbm_arr: PythonObject,
    dcm_arr: PythonObject,
    wpM_arr: PythonObject,
    wmM_arr: PythonObject,
    wpC_arr: PythonObject,
    wmC_arr: PythonObject,
    wps_arr: PythonObject,
    wms_arr: PythonObject,
    wpt_arr: PythonObject,
    wmt_arr: PythonObject,
    oz_arr: PythonObject,
    meta: PythonObject,
) raises -> PythonObject:
    """Explicit FISL-P RHS (Ru, Rv, Rc, Rt, Rw, Rf) in float64.

    meta = (nk, nj, ni, inv_dx, inv_dy, tstr, inv_t, beta, bar1, hydrostatic_int)
    """
    var nk = Int(py=meta[0])
    var nj = Int(py=meta[1])
    var ni = Int(py=meta[2])
    var inv_dx = Float64(py=meta[3])
    var inv_dy = Float64(py=meta[4])
    var tstr = Float64(py=meta[5])
    var inv_t = Float64(py=meta[6])
    var beta = Float64(py=meta[7])
    var bar1 = Float64(py=meta[8])
    var hydrostatic = Int(py=meta[9]) != 0

    var ru_o = _flat_numpy(ru_arr)
    var rv_o = _flat_numpy(rv_arr)
    var rc_o = _flat_numpy(rc_arr)
    var rt_o = _flat_numpy(rt_arr)
    var rw_o = _flat_numpy(rw_arr)
    var rf_o = _flat_numpy(rf_arr)
    var u_o = _flat_numpy(u_arr)
    var v_o = _flat_numpy(v_arr)
    var w_o = _flat_numpy(w_arr)
    var t_o = _flat_numpy(t_arr)
    var zd_o = _flat_numpy(zd_arr)
    var s_o = _flat_numpy(s_arr)
    var sl_o = _flat_numpy(sl_arr)
    var q_o = _flat_numpy(q_arr)
    var fip_o = _flat_numpy(fip_arr)
    var mu_o = _flat_numpy(mu_arr)
    var bm_o = _flat_numpy(bm_arr)
    var cm_o = _flat_numpy(cm_arr)
    var idzm_o = _flat_numpy(idzm_arr)
    var dbm_o = _flat_numpy(dbm_arr)
    var dcm_o = _flat_numpy(dcm_arr)
    var wpM_o = _flat_numpy(wpM_arr)
    var wmM_o = _flat_numpy(wmM_arr)
    var wpC_o = _flat_numpy(wpC_arr)
    var wmC_o = _flat_numpy(wmC_arr)
    var wps_o = _flat_numpy(wps_arr)
    var wms_o = _flat_numpy(wms_arr)
    var wpt_o = _flat_numpy(wpt_arr)
    var wmt_o = _flat_numpy(wmt_arr)
    var oz_o = _flat_numpy(oz_arr)

    var ru = from_numpy_array[DType.float64](ru_o)
    var rv = from_numpy_array[DType.float64](rv_o)
    var rc = from_numpy_array[DType.float64](rc_o)
    var rt = from_numpy_array[DType.float64](rt_o)
    var rw = from_numpy_array[DType.float64](rw_o)
    var rf = from_numpy_array[DType.float64](rf_o)
    var u = from_numpy_array[DType.float64](u_o)
    var v = from_numpy_array[DType.float64](v_o)
    var w = from_numpy_array[DType.float64](w_o)
    var t = from_numpy_array[DType.float64](t_o)
    var zd = from_numpy_array[DType.float64](zd_o)
    var s = from_numpy_array[DType.float64](s_o)
    var sl = from_numpy_array[DType.float64](sl_o)
    var q = from_numpy_array[DType.float64](q_o)
    var fip = from_numpy_array[DType.float64](fip_o)
    var mu = from_numpy_array[DType.float64](mu_o)
    var b_m = from_numpy_array[DType.float64](bm_o)
    var c_m = from_numpy_array[DType.float64](cm_o)
    var idz_m = from_numpy_array[DType.float64](idzm_o)
    var dbdz_m = from_numpy_array[DType.float64](dbm_o)
    var dcdz_m = from_numpy_array[DType.float64](dcm_o)
    var wp_M = from_numpy_array[DType.float64](wpM_o)
    var wm_M = from_numpy_array[DType.float64](wmM_o)
    var wp_C = from_numpy_array[DType.float64](wpC_o)
    var wm_C = from_numpy_array[DType.float64](wmC_o)
    var wpstar = from_numpy_array[DType.float64](wps_o)
    var wmstar = from_numpy_array[DType.float64](wms_o)
    var wp_t = from_numpy_array[DType.float64](wpt_o)
    var wm_t = from_numpy_array[DType.float64](wmt_o)
    var onezero = from_numpy_array[DType.float64](oz_o)

    var ru_p = ru.unsafe_ptr()
    var rv_p = rv.unsafe_ptr()
    var rc_p = rc.unsafe_ptr()
    var rt_p = rt.unsafe_ptr()
    var rw_p = rw.unsafe_ptr()
    var rf_p = rf.unsafe_ptr()
    var u_p = u.unsafe_ptr()
    var v_p = v.unsafe_ptr()
    var w_p = w.unsafe_ptr()
    var t_p = t.unsafe_ptr()
    var zd_p = zd.unsafe_ptr()
    var s_p = s.unsafe_ptr()
    var sl_p = sl.unsafe_ptr()
    var q_p = q.unsafe_ptr()
    var fip_p = fip.unsafe_ptr()
    var mu_p = mu.unsafe_ptr()
    var bm_p = b_m.unsafe_ptr()
    var cm_p = c_m.unsafe_ptr()
    var idzm_p = idz_m.unsafe_ptr()
    var dbm_p = dbdz_m.unsafe_ptr()
    var dcm_p = dcdz_m.unsafe_ptr()
    var wpM_p = wp_M.unsafe_ptr()
    var wmM_p = wm_M.unsafe_ptr()
    var wpC_p = wp_C.unsafe_ptr()
    var wmC_p = wm_C.unsafe_ptr()
    var wps_p = wpstar.unsafe_ptr()
    var wms_p = wmstar.unsafe_ptr()
    var wpt_p = wp_t.unsafe_ptr()
    var wmt_p = wm_t.unsafe_ptr()
    var oz_p = onezero.unsafe_ptr()

    var nworkers = min(_effective_workers(), max(1, nk * nj))

    def slice_work(wid: Int) {
        imm ru_p, imm rv_p, imm rc_p, imm rt_p, imm rw_p, imm rf_p,
        imm u_p, imm v_p, imm w_p, imm t_p, imm zd_p, imm s_p, imm sl_p, imm q_p,
        imm fip_p, imm mu_p, imm bm_p, imm cm_p, imm idzm_p, imm dbm_p, imm dcm_p,
        imm wpM_p, imm wmM_p, imm wpC_p, imm wmC_p, imm wps_p, imm wms_p,
        imm wpt_p, imm wmt_p, imm oz_p,
        imm nk, imm nj, imm ni, imm nworkers,
        imm inv_dx, imm inv_dy, imm tstr, imm inv_t, imm beta, imm bar1,
        imm hydrostatic
    }:
        var total = nk * nj
        var chunk = (total + nworkers - 1) // nworkers
        var start = wid * chunk
        var end = min(start + chunk, total)
        var plane = nj * ni
        var inv_tstr = Float64(1.0) / tstr
        for idx in range(start, end):
            var k = idx // nj
            var j = idx - k * nj
            var km = k - 1 if k > 0 else 0
            var jp = _jp1(j, nj)
            var jm = _jm1(j, nj)
            var row = j * ni
            var row_p = jp * ni
            var row_m = jm * ni
            var k_base = k * plane + row
            var km_base = km * plane + row
            var kp1_base = (k + 1) * plane + row
            var k_base_p = k * plane + row_p
            var km_base_p = km * plane + row_p
            var k_base_m = k * plane + row_m
            var wpM = wpM_p[unsafe_offset=k]
            var wmM = wmM_p[unsafe_offset=k]
            var wpC = wpC_p[unsafe_offset=k]
            var wmC = wmC_p[unsafe_offset=k]
            var wps = wps_p[unsafe_offset=k]
            var wms = wms_p[unsafe_offset=k]
            var wpt = wpt_p[unsafe_offset=k]
            var wmt = wmt_p[unsafe_offset=k]
            var oz = oz_p[unsafe_offset=k]
            var idzm = idzm_p[unsafe_offset=k]
            var dbm = dbm_p[unsafe_offset=k]
            var dcm = dcm_p[unsafe_offset=k]
            var bm = bm_p[unsafe_offset=k]
            var cm = cm_p[unsafe_offset=k]
            var bm1 = bm_p[unsafe_offset=k + 1]
            var cm1 = cm_p[unsafe_offset=k + 1]
            var bmk = bm_p[unsafe_offset=km]
            var cmk = cm_p[unsafe_offset=km]

            def scalar_pt(i: Int, im: Int, ip: Int) {
                imm ru_p, imm rv_p, imm rc_p, imm rt_p, imm rw_p, imm rf_p,
                imm u_p, imm v_p, imm w_p, imm t_p, imm zd_p, imm s_p, imm sl_p, imm q_p,
                imm fip_p, imm mu_p,
                imm row, imm row_p, imm k_base, imm km_base, imm kp1_base,
                imm k_base_p, imm km_base_p, imm k_base_m,
                imm wpM, imm wmM, imm wpC, imm wmC, imm wps, imm wms,
                imm wpt, imm wmt, imm oz, imm idzm, imm dbm, imm dcm,
                imm bm, imm cm, imm bm1, imm cm1, imm bmk, imm cmk,
                imm inv_dx, imm inv_dy, imm tstr, imm inv_tstr, imm inv_t,
                imm beta, imm bar1, imm hydrostatic
            }:
                var ti = t_p[unsafe_offset=k_base + i]
                var tkm = t_p[unsafe_offset=km_base + i]
                var mui = mu_p[unsafe_offset=k_base + i]
                var mukm = mu_p[unsafe_offset=km_base + i]
                var tz_ij = wpM * ti + wmM * tkm
                var tz_ip = wpM * t_p[unsafe_offset=k_base + ip] + wmM * t_p[unsafe_offset=km_base + ip]
                var muz_ij = wpM * mui + wmM * mukm
                var muz_ip = wpM * mu_p[unsafe_offset=k_base + ip] + wmM * mu_p[unsafe_offset=km_base + ip]
                var t_u = Float64(0.5) * (tz_ij + tz_ip)
                var mu_u = Float64(0.5) * (muz_ij + muz_ip)
                var si = s_p[unsafe_offset=row + i]
                var sli = sl_p[unsafe_offset=row + i]
                var bspq_i = bm * si + cm * sli + q_p[unsafe_offset=k_base + i]
                var bspq_ip = bm * s_p[unsafe_offset=row + ip] + cm * sl_p[unsafe_offset=row + ip] + q_p[unsafe_offset=k_base + ip]
                var fi_k = fip_p[unsafe_offset=k_base + i]
                ru_p[unsafe_offset=k_base + i] = inv_t * u_p[unsafe_offset=k_base + i] - beta * (
                    RGASD * t_u * (bspq_ip - bspq_i) * inv_dx
                    + (Float64(1.0) + mu_u) * (fip_p[unsafe_offset=k_base + ip] - fi_k) * inv_dx
                )

                var tz_jp = wpM * t_p[unsafe_offset=k_base_p + i] + wmM * t_p[unsafe_offset=km_base_p + i]
                var muz_jp = wpM * mu_p[unsafe_offset=k_base_p + i] + wmM * mu_p[unsafe_offset=km_base_p + i]
                var t_v = Float64(0.5) * (tz_ij + tz_jp)
                var mu_v = Float64(0.5) * (muz_ij + muz_jp)
                var bspq_jp = bm * s_p[unsafe_offset=row_p + i] + cm * sl_p[unsafe_offset=row_p + i] + q_p[unsafe_offset=k_base_p + i]
                rv_p[unsafe_offset=k_base + i] = inv_t * v_p[unsafe_offset=k_base + i] - beta * (
                    RGASD * t_v * (bspq_jp - bspq_i) * inv_dy
                    + (Float64(1.0) + mu_v) * (fip_p[unsafe_offset=k_base_p + i] - fi_k) * inv_dy
                )

                var bspq_kp1 = bm1 * si + cm1 * sli + q_p[unsafe_offset=kp1_base + i]
                var bspq_km = bmk * si + cmk * sli + q_p[unsafe_offset=km_base + i]
                var w1b = wps * bspq_kp1 + wms * Float64(0.5) * (bspq_i + bspq_km)
                var bspq_barz = wpt * w1b + wmt * bspq_i
                var zdi = zd_p[unsafe_offset=k_base + i]
                var zdkm = zd_p[unsafe_offset=km_base + i]
                var zd_star = wps * zdi + wms * zdkm
                rt_p[unsafe_offset=k_base + i] = (
                    inv_t * (log(ti * inv_tstr) - bar1 * CAPPA * bspq_barz)
                    + beta * CAPPA * zd_star
                )

                var hdiv = (u_p[unsafe_offset=k_base + i] - u_p[unsafe_offset=k_base + im]) * inv_dx + (
                    v_p[unsafe_offset=k_base + i] - v_p[unsafe_offset=k_base_m + i]
                ) * inv_dy
                var tdiv = (
                    hdiv
                    + (zdi - oz * zdkm) * idzm
                    + wpC * zdi
                    + wmC * oz * zdkm
                )
                var log_m = log(Float64(1.0) + dbm * si + dcm * sli)
                rc_p[unsafe_offset=k_base + i] = (
                    inv_t * (bar1 * (bm * si + cm * sli) + log_m)
                    - beta * tdiv
                )

                var wi = w_p[unsafe_offset=k_base + i]
                if hydrostatic:
                    rw_p[unsafe_offset=k_base + i] = Float64(0.0)
                else:
                    rw_p[unsafe_offset=k_base + i] = inv_t * wi + beta * GRAV * mui

                var fi_kp1 = fip_p[unsafe_offset=kp1_base + i]
                var fi_km = fip_p[unsafe_offset=km_base + i]
                var w1f = wps * fi_kp1 + wms * Float64(0.5) * (fi_k + fi_km)
                var fi_barz = wpt * w1f + wmt * fi_k
                rf_p[unsafe_offset=k_base + i] = (
                    inv_t * fi_barz
                    + beta * RGASD * tstr * zd_star
                    + beta * GRAV * wi
                )

            if ni == 1:
                scalar_pt(0, 0, 0)
                continue

            # Peel i = 0 (periodic im = ni - 1, ip = 1)
            scalar_pt(0, ni - 1, 1)

            # Interior i in [1, ni - 1): branch-free SIMD vectorize
            if ni > 2:
                var ru_w = ru_p
                var rv_w = rv_p
                var rc_w = rc_p
                var rt_w = rt_p
                var rw_w = rw_p
                var rf_w = rf_p

                def rhs_vec[w: Int](ii: Int) {
                    mut ru_w, mut rv_w, mut rc_w, mut rt_w, mut rw_w, mut rf_w,
                    imm u_p, imm v_p, imm w_p, imm t_p, imm zd_p, imm s_p, imm sl_p, imm q_p,
                    imm fip_p, imm mu_p,
                    imm row, imm row_p, imm k_base, imm km_base, imm kp1_base,
                    imm k_base_p, imm km_base_p, imm k_base_m,
                    imm wpM, imm wmM, imm wpC, imm wmC, imm wps, imm wms,
                    imm wpt, imm wmt, imm oz, imm idzm, imm dbm, imm dcm,
                    imm bm, imm cm, imm bm1, imm cm1, imm bmk, imm cmk,
                    imm inv_dx, imm inv_dy, imm tstr, imm inv_tstr, imm inv_t,
                    imm beta, imm bar1, imm hydrostatic
                }:
                    var i = 1 + ii
                    var half = SIMD[DType.float64, w](0.5)
                    var one = SIMD[DType.float64, w](1.0)
                    var wpM_v = SIMD[DType.float64, w](wpM)
                    var wmM_v = SIMD[DType.float64, w](wmM)
                    var bm_v = SIMD[DType.float64, w](bm)
                    var cm_v = SIMD[DType.float64, w](cm)
                    var inv_t_v = SIMD[DType.float64, w](inv_t)
                    var beta_v = SIMD[DType.float64, w](beta)
                    var idx_v = SIMD[DType.float64, w](inv_dx)
                    var idy_v = SIMD[DType.float64, w](inv_dy)

                    var ti = t_p.unsafe_load[width=w](k_base + i)
                    var tkm = t_p.unsafe_load[width=w](km_base + i)
                    var mui = mu_p.unsafe_load[width=w](k_base + i)
                    var mukm = mu_p.unsafe_load[width=w](km_base + i)
                    var tz_ij = wpM_v * ti + wmM_v * tkm
                    var tz_ip = wpM_v * t_p.unsafe_load[width=w](k_base + i + 1) + wmM_v * t_p.unsafe_load[width=w](km_base + i + 1)
                    var muz_ij = wpM_v * mui + wmM_v * mukm
                    var muz_ip = wpM_v * mu_p.unsafe_load[width=w](k_base + i + 1) + wmM_v * mu_p.unsafe_load[width=w](km_base + i + 1)
                    var t_u = half * (tz_ij + tz_ip)
                    var mu_u = half * (muz_ij + muz_ip)

                    var si = s_p.unsafe_load[width=w](row + i)
                    var sli = sl_p.unsafe_load[width=w](row + i)
                    var bspq_i = bm_v * si + cm_v * sli + q_p.unsafe_load[width=w](k_base + i)
                    var bspq_ip = bm_v * s_p.unsafe_load[width=w](row + i + 1) + cm_v * sl_p.unsafe_load[width=w](row + i + 1) + q_p.unsafe_load[width=w](k_base + i + 1)
                    var fi_k = fip_p.unsafe_load[width=w](k_base + i)
                    var ui = u_p.unsafe_load[width=w](k_base + i)
                    ru_w.unsafe_store(
                        k_base + i,
                        inv_t_v * ui - beta_v * (
                            SIMD[DType.float64, w](RGASD) * t_u * (bspq_ip - bspq_i) * idx_v
                            + (one + mu_u) * (fip_p.unsafe_load[width=w](k_base + i + 1) - fi_k) * idx_v
                        ),
                    )

                    var tz_jp = wpM_v * t_p.unsafe_load[width=w](k_base_p + i) + wmM_v * t_p.unsafe_load[width=w](km_base_p + i)
                    var muz_jp = wpM_v * mu_p.unsafe_load[width=w](k_base_p + i) + wmM_v * mu_p.unsafe_load[width=w](km_base_p + i)
                    var t_v = half * (tz_ij + tz_jp)
                    var mu_v = half * (muz_ij + muz_jp)
                    var bspq_jp = bm_v * s_p.unsafe_load[width=w](row_p + i) + cm_v * sl_p.unsafe_load[width=w](row_p + i) + q_p.unsafe_load[width=w](k_base_p + i)
                    var vi = v_p.unsafe_load[width=w](k_base + i)
                    rv_w.unsafe_store(
                        k_base + i,
                        inv_t_v * vi - beta_v * (
                            SIMD[DType.float64, w](RGASD) * t_v * (bspq_jp - bspq_i) * idy_v
                            + (one + mu_v) * (fip_p.unsafe_load[width=w](k_base_p + i) - fi_k) * idy_v
                        ),
                    )

                    var wps_v = SIMD[DType.float64, w](wps)
                    var wms_v = SIMD[DType.float64, w](wms)
                    var wpt_v = SIMD[DType.float64, w](wpt)
                    var wmt_v = SIMD[DType.float64, w](wmt)
                    var bspq_kp1 = SIMD[DType.float64, w](bm1) * si + SIMD[DType.float64, w](cm1) * sli + q_p.unsafe_load[width=w](kp1_base + i)
                    var bspq_km = SIMD[DType.float64, w](bmk) * si + SIMD[DType.float64, w](cmk) * sli + q_p.unsafe_load[width=w](km_base + i)
                    var w1b = wps_v * bspq_kp1 + wms_v * half * (bspq_i + bspq_km)
                    var bspq_barz = wpt_v * w1b + wmt_v * bspq_i
                    var zdi = zd_p.unsafe_load[width=w](k_base + i)
                    var zdkm = zd_p.unsafe_load[width=w](km_base + i)
                    var zd_star = wps_v * zdi + wms_v * zdkm
                    rt_w.unsafe_store(
                        k_base + i,
                        inv_t_v * (log(ti * SIMD[DType.float64, w](inv_tstr)) - SIMD[DType.float64, w](bar1 * CAPPA) * bspq_barz)
                        + SIMD[DType.float64, w](beta * CAPPA) * zd_star,
                    )

                    var hdiv = (ui - u_p.unsafe_load[width=w](k_base + i - 1)) * idx_v + (
                        vi - v_p.unsafe_load[width=w](k_base_m + i)
                    ) * idy_v
                    var oz_v = SIMD[DType.float64, w](oz)
                    var tdiv = (
                        hdiv
                        + (zdi - oz_v * zdkm) * SIMD[DType.float64, w](idzm)
                        + SIMD[DType.float64, w](wpC) * zdi
                        + SIMD[DType.float64, w](wmC * oz) * zdkm
                    )
                    var log_m = log(one + SIMD[DType.float64, w](dbm) * si + SIMD[DType.float64, w](dcm) * sli)
                    rc_w.unsafe_store(
                        k_base + i,
                        inv_t_v * (SIMD[DType.float64, w](bar1) * (bm_v * si + cm_v * sli) + log_m)
                        - beta_v * tdiv,
                    )

                    var wi = w_p.unsafe_load[width=w](k_base + i)
                    if hydrostatic:
                        rw_w.unsafe_store(k_base + i, SIMD[DType.float64, w](0.0))
                    else:
                        rw_w.unsafe_store(k_base + i, inv_t_v * wi + SIMD[DType.float64, w](beta * GRAV) * mui)

                    var fi_kp1 = fip_p.unsafe_load[width=w](kp1_base + i)
                    var fi_km = fip_p.unsafe_load[width=w](km_base + i)
                    var w1f = wps_v * fi_kp1 + wms_v * half * (fi_k + fi_km)
                    var fi_barz = wpt_v * w1f + wmt_v * fi_k
                    rf_w.unsafe_store(
                        k_base + i,
                        inv_t_v * fi_barz
                        + SIMD[DType.float64, w](beta * RGASD * tstr) * zd_star
                        + SIMD[DType.float64, w](beta * GRAV) * wi,
                    )

                vectorize[SIMD_F64](ni - 2, rhs_vec)

            # Peel i = ni - 1 (periodic im = ni - 2, ip = 0)
            scalar_pt(ni - 1, ni - 2, 0)

    parallelize(slice_work, nworkers)
    var _keep = (
        len(ru) + len(rv) + len(rc) + len(rt) + len(rw) + len(rf)
        + len(u) + len(v) + len(w) + len(t) + len(zd) + len(s) + len(sl)
        + len(q) + len(fip) + len(mu) + len(b_m) + len(c_m) + len(idz_m)
        + len(dbdz_m) + len(dcdz_m) + len(wp_M) + len(wm_M) + len(wp_C)
        + len(wm_C) + len(wpstar) + len(wmstar) + len(wp_t) + len(wm_t)
        + len(onezero)
    )
    if _keep < 0:
        raise Error("py_fislp_rhs: impossible span length")
    return PythonObject(None)


def py_fislp_pre(
    rp_arr: PythonObject,
    rt_out_arr: PythonObject,
    rf_out_arr: PythonObject,
    ru_arr: PythonObject,
    rv_arr: PythonObject,
    rc_arr: PythonObject,
    rt_arr: PythonObject,
    rw_arr: PythonObject,
    rf_arr: PythonObject,
    fis0_arr: PythonObject,
    wpA_arr: PythonObject,
    wmA_arr: PythonObject,
    oz_arr: PythonObject,
    idzm_arr: PythonObject,
    wpm_arr: PythonObject,
    wmm_arr: PythonObject,
    wps_arr: PythonObject,
    wms_arr: PythonObject,
    meta: PythonObject,
) raises -> PythonObject:
    """Linear elimination into Helmholtz RHS RP (pre.F90), float64.

    meta = (nk, nj, ni, inv_dx, inv_dy, tstr, tau, inv_t, igt, igt2, epsi, bar0, bar1, cssp)
    """
    var nk = Int(py=meta[0])
    var nj = Int(py=meta[1])
    var ni = Int(py=meta[2])
    var inv_dx = Float64(py=meta[3])
    var inv_dy = Float64(py=meta[4])
    var tstr = Float64(py=meta[5])
    var tau = Float64(py=meta[6])
    var inv_t = Float64(py=meta[7])
    var igt = Float64(py=meta[8])
    var igt2 = Float64(py=meta[9])
    var epsi = Float64(py=meta[10])
    var bar0 = Float64(py=meta[11])
    var bar1 = Float64(py=meta[12])
    var cssp = Float64(py=meta[13])

    var rp_o = _flat_numpy(rp_arr)
    var rto_o = _flat_numpy(rt_out_arr)
    var rfo_o = _flat_numpy(rf_out_arr)
    var ru_o = _flat_numpy(ru_arr)
    var rv_o = _flat_numpy(rv_arr)
    var rc_o = _flat_numpy(rc_arr)
    var rt_o = _flat_numpy(rt_arr)
    var rw_o = _flat_numpy(rw_arr)
    var rf_o = _flat_numpy(rf_arr)
    var fis0_o = _flat_numpy(fis0_arr)
    var wpA_o = _flat_numpy(wpA_arr)
    var wmA_o = _flat_numpy(wmA_arr)
    var oz_o = _flat_numpy(oz_arr)
    var idzm_o = _flat_numpy(idzm_arr)
    var wpm_o = _flat_numpy(wpm_arr)
    var wmm_o = _flat_numpy(wmm_arr)
    var wps_o = _flat_numpy(wps_arr)
    var wms_o = _flat_numpy(wms_arr)

    var rp = from_numpy_array[DType.float64](rp_o)
    var rt_out = from_numpy_array[DType.float64](rto_o)
    var rf_out = from_numpy_array[DType.float64](rfo_o)
    var ru = from_numpy_array[DType.float64](ru_o)
    var rv = from_numpy_array[DType.float64](rv_o)
    var rc = from_numpy_array[DType.float64](rc_o)
    var rt = from_numpy_array[DType.float64](rt_o)
    var rw = from_numpy_array[DType.float64](rw_o)
    var rf = from_numpy_array[DType.float64](rf_o)
    var fis0 = from_numpy_array[DType.float64](fis0_o)
    var wp_A = from_numpy_array[DType.float64](wpA_o)
    var wm_A = from_numpy_array[DType.float64](wmA_o)
    var onezero = from_numpy_array[DType.float64](oz_o)
    var idz_m = from_numpy_array[DType.float64](idzm_o)
    var wp_m = from_numpy_array[DType.float64](wpm_o)
    var wm_m = from_numpy_array[DType.float64](wmm_o)
    var wpstar = from_numpy_array[DType.float64](wps_o)
    var wmstar = from_numpy_array[DType.float64](wms_o)

    var w1 = CAPPA / (RGASD * tstr)
    var w2 = inv_t / (CAPPA + epsi)
    var nworkers = min(_effective_workers(), max(1, nk * nj))

    def elim_work(wid: Int) {
        imm rp, imm rt_out, imm rf_out, imm ru, imm rv, imm rc, imm rt, imm rw, imm rf,
        imm wp_A, imm wm_A, imm onezero,
        imm nk, imm nj, imm ni, imm nworkers,
        imm inv_dx, imm inv_dy, imm tau, imm igt, imm igt2, imm w1, imm w2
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
            var jm = _jm1(j, nj)
            var row = j * ni
            var row_m = jm * ni
            var k_base = k * plane + row
            var km_base = km * plane + row
            var k_base_m = k * plane + row_m
            var wpA = wp_A[k]
            var wmA = wm_A[k]
            var oz = onezero[k]
            for i in range(ni):
                var im = _im1(i, ni)
                var rc_p = rc[k_base + i] - igt * (
                    wpA * rw[k_base + i] + wmA * oz * rw[km_base + i]
                )
                var rdiv = (ru[k_base + i] - ru[k_base + im]) * inv_dx + (
                    rv[k_base + i] - rv[k_base_m + i]
                ) * inv_dy
                rp[k_base + i] = rdiv - rc_p / tau
                var w_rt = rt[k_base + i] + igt * rw[k_base + i]
                rt_out[k_base + i] = w2 * (w_rt + igt2 * rf[k_base + i])
                rf_out[k_base + i] = w2 * (w_rt - w1 * rf[k_base + i])

    parallelize(elim_work, nworkers)

    var nworkers_j = min(_effective_workers(), max(1, nj))

    def bottom_rt(jid: Int) {
        imm rt_out, imm wpstar, imm wmstar, imm nk, imm nj, imm ni, imm nworkers_j
    }:
        var chunk = (nj + nworkers_j - 1) // nworkers_j
        var j0 = jid * chunk
        var j1 = min(j0 + chunk, nj)
        var plane = nj * ni
        var k_bot = nk - 1
        var k_abv = nk - 2
        var wps = wpstar[k_bot]
        var wms = wmstar[k_bot]
        for j in range(j0, j1):
            var bot = k_bot * plane + j * ni
            var abv = k_abv * plane + j * ni
            for i in range(ni):
                rt_out[bot + i] = (rt_out[bot + i] - wms * rt_out[abv + i]) / wps

    parallelize(bottom_rt, nworkers_j)

    def assemble_work(wid: Int) {
        imm rp, imm rt_out, imm rf_out, imm fis0,
        imm idz_m, imm wp_m, imm wm_m, imm wp_A, imm wm_A, imm onezero,
        imm nk, imm nj, imm ni, imm nworkers, imm epsi, imm bar0, imm bar1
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
            var row = j * ni
            var k_base = k * plane + row
            var km_base = km * plane + row
            var oz = onezero[k]
            var c1 = (idz_m[k] + wp_m[k]) * bar1
            var c2 = (idz_m[k] - wm_m[k]) * oz * bar1
            var c3 = wp_A[k] * epsi * bar1
            var c4 = wm_A[k] * epsi * oz * bar1
            for i in range(ni):
                rp[k_base + i] = (
                    rp[k_base + i]
                    - bar0 * fis0[row + i]
                    - c1 * rt_out[k_base + i]
                    + c2 * rt_out[km_base + i]
                    - c3 * rf_out[k_base + i]
                    - c4 * rf_out[km_base + i]
                )

    parallelize(assemble_work, nworkers)

    def bottom_bc(jid: Int) {
        imm rp, imm rt_out, imm fis0, imm wpstar,
        imm nk, imm nj, imm ni, imm nworkers_j, imm inv_t, imm tstr, imm cssp
    }:
        var chunk = (nj + nworkers_j - 1) // nworkers_j
        var j0 = jid * chunk
        var j1 = min(j0 + chunk, nj)
        var plane = nj * ni
        var k_bot = nk - 1
        var wps = wpstar[k_bot]
        var w_bc = (inv_t * inv_t) / (RGASD * tstr)
        for j in range(j0, j1):
            var row = j * ni
            var bot = k_bot * plane + row
            for i in range(ni):
                rt_out[bot + i] = wps * (rt_out[bot + i] - w_bc * fis0[row + i])
                rp[bot + i] = rp[bot + i] + cssp * rt_out[bot + i]

    parallelize(bottom_bc, nworkers_j)
    return PythonObject(None)


def py_fislp_nli(
    nu_arr: PythonObject,
    nv_arr: PythonObject,
    nt_arr: PythonObject,
    nc_arr: PythonObject,
    nw_arr: PythonObject,
    nf_arr: PythonObject,
    rhs_arr: PythonObject,
    t_arr: PythonObject,
    zd_arr: PythonObject,
    s_arr: PythonObject,
    sl_arr: PythonObject,
    q_arr: PythonObject,
    fip_arr: PythonObject,
    mu_arr: PythonObject,
    pre_rc_arr: PythonObject,
    bm_arr: PythonObject,
    cm_arr: PythonObject,
    bzz_arr: PythonObject,
    idzm_arr: PythonObject,
    idzt_arr: PythonObject,
    dbm_arr: PythonObject,
    dcm_arr: PythonObject,
    wpM_arr: PythonObject,
    wmM_arr: PythonObject,
    wpm_arr: PythonObject,
    wmm_arr: PythonObject,
    wpC_arr: PythonObject,
    wmC_arr: PythonObject,
    wpA_arr: PythonObject,
    wmA_arr: PythonObject,
    wps_arr: PythonObject,
    wms_arr: PythonObject,
    wpt_arr: PythonObject,
    wmt_arr: PythonObject,
    oz_arr: PythonObject,
    meta: PythonObject,
) raises -> PythonObject:
    """Nonlinear deviation and Helmholtz RHS assembly (nli.F90), float64.

    meta = (nk, nj, ni, inv_dx, inv_dy, tstr, inv_t, igt, igt2, epsi, bar1, cssp, hydrostatic_int)
    """
    var nk = Int(py=meta[0])
    var nj = Int(py=meta[1])
    var ni = Int(py=meta[2])
    var inv_dx = Float64(py=meta[3])
    var inv_dy = Float64(py=meta[4])
    var tstr = Float64(py=meta[5])
    var inv_t = Float64(py=meta[6])
    var igt = Float64(py=meta[7])
    var igt2 = Float64(py=meta[8])
    var epsi = Float64(py=meta[9])
    var bar1 = Float64(py=meta[10])
    var cssp = Float64(py=meta[11])
    # Validate 13th meta entry; caller already zeroes mu / adjusts fip for hydrostatic mode.
    var _hydrostatic = Int(py=meta[12])
    _ = _hydrostatic

    var nu_o = _flat_numpy(nu_arr)
    var nv_o = _flat_numpy(nv_arr)
    var nt_o = _flat_numpy(nt_arr)
    var nc_o = _flat_numpy(nc_arr)
    var nw_o = _flat_numpy(nw_arr)
    var nf_o = _flat_numpy(nf_arr)
    var rhs_o = _flat_numpy(rhs_arr)
    var t_o = _flat_numpy(t_arr)
    var zd_o = _flat_numpy(zd_arr)
    var s_o = _flat_numpy(s_arr)
    var sl_o = _flat_numpy(sl_arr)
    var q_o = _flat_numpy(q_arr)
    var fip_o = _flat_numpy(fip_arr)
    var mu_o = _flat_numpy(mu_arr)
    var prc_o = _flat_numpy(pre_rc_arr)
    var bm_o = _flat_numpy(bm_arr)
    var cm_o = _flat_numpy(cm_arr)
    var bzz_o = _flat_numpy(bzz_arr)
    var idzm_o = _flat_numpy(idzm_arr)
    var idzt_o = _flat_numpy(idzt_arr)
    var dbm_o = _flat_numpy(dbm_arr)
    var dcm_o = _flat_numpy(dcm_arr)
    var wpM_o = _flat_numpy(wpM_arr)
    var wmM_o = _flat_numpy(wmM_arr)
    var wpm_o = _flat_numpy(wpm_arr)
    var wmm_o = _flat_numpy(wmm_arr)
    var wpC_o = _flat_numpy(wpC_arr)
    var wmC_o = _flat_numpy(wmC_arr)
    var wpA_o = _flat_numpy(wpA_arr)
    var wmA_o = _flat_numpy(wmA_arr)
    var wps_o = _flat_numpy(wps_arr)
    var wms_o = _flat_numpy(wms_arr)
    var wpt_o = _flat_numpy(wpt_arr)
    var wmt_o = _flat_numpy(wmt_arr)
    var oz_o = _flat_numpy(oz_arr)

    var nu = from_numpy_array[DType.float64](nu_o)
    var nv = from_numpy_array[DType.float64](nv_o)
    var nt = from_numpy_array[DType.float64](nt_o)
    var nc = from_numpy_array[DType.float64](nc_o)
    var nw = from_numpy_array[DType.float64](nw_o)
    var nf = from_numpy_array[DType.float64](nf_o)
    var rhs_sol = from_numpy_array[DType.float64](rhs_o)
    var t = from_numpy_array[DType.float64](t_o)
    var zd = from_numpy_array[DType.float64](zd_o)
    var s = from_numpy_array[DType.float64](s_o)
    var sl = from_numpy_array[DType.float64](sl_o)
    var q = from_numpy_array[DType.float64](q_o)
    var fip = from_numpy_array[DType.float64](fip_o)
    var mu = from_numpy_array[DType.float64](mu_o)
    var pre_rc = from_numpy_array[DType.float64](prc_o)
    var b_m = from_numpy_array[DType.float64](bm_o)
    var c_m = from_numpy_array[DType.float64](cm_o)
    var bzz = from_numpy_array[DType.float64](bzz_o)
    var idz_m = from_numpy_array[DType.float64](idzm_o)
    var idz_t = from_numpy_array[DType.float64](idzt_o)
    var dbdz_m = from_numpy_array[DType.float64](dbm_o)
    var dcdz_m = from_numpy_array[DType.float64](dcm_o)
    var wp_M = from_numpy_array[DType.float64](wpM_o)
    var wm_M = from_numpy_array[DType.float64](wmM_o)
    var wp_m = from_numpy_array[DType.float64](wpm_o)
    var wm_m = from_numpy_array[DType.float64](wmm_o)
    var wp_C = from_numpy_array[DType.float64](wpC_o)
    var wm_C = from_numpy_array[DType.float64](wmC_o)
    var wp_A = from_numpy_array[DType.float64](wpA_o)
    var wm_A = from_numpy_array[DType.float64](wmA_o)
    var wpstar = from_numpy_array[DType.float64](wps_o)
    var wmstar = from_numpy_array[DType.float64](wms_o)
    var wp_t = from_numpy_array[DType.float64](wpt_o)
    var wm_t = from_numpy_array[DType.float64](wmt_o)
    var onezero = from_numpy_array[DType.float64](oz_o)

    var w1 = CAPPA / (RGASD * tstr)
    var w2 = inv_t / (CAPPA + epsi)
    var nworkers = min(_effective_workers(), max(1, nk * nj))

    def nli_work(wid: Int) {
        imm nu, imm nv, imm nt, imm nc, imm nw, imm nf,
        imm t, imm zd, imm s, imm sl, imm q, imm fip, imm mu,
        imm b_m, imm c_m, imm bzz, imm idz_t, imm dbdz_m, imm dcdz_m,
        imm wp_M, imm wm_M, imm wp_m, imm wm_m, imm wp_C, imm wm_C,
        imm wp_A, imm wm_A, imm wpstar, imm wmstar, imm wp_t, imm wm_t, imm onezero,
        imm nk, imm nj, imm ni, imm nworkers,
        imm inv_dx, imm inv_dy, imm tstr, imm inv_t, imm igt, imm igt2,
        imm w1, imm w2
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
            var jp = _jp1(j, nj)
            var row = j * ni
            var row_p = jp * ni
            var k_base = k * plane + row
            var km_base = km * plane + row
            var kp1_base = (k + 1) * plane + row
            var k_base_p = k * plane + row_p
            var km_base_p = km * plane + row_p
            var wpM = wp_M[k]
            var wmM = wm_M[k]
            var wps = wpstar[k]
            var wms = wmstar[k]
            var wpt = wp_t[k]
            var wmt = wm_t[k]
            var idzt = idz_t[k]
            var bm = b_m[k]
            var cm = c_m[k]
            var bm1 = b_m[k + 1]
            var cm1 = c_m[k + 1]
            for i in range(ni):
                var ip = _ip1(i, ni)
                var tp_ij = wpM * (t[k_base + i] - tstr) + wmM * (t[km_base + i] - tstr)
                var tp_ip = wpM * (t[k_base + ip] - tstr) + wmM * (t[km_base + ip] - tstr)
                var muz_ij = wpM * mu[k_base + i] + wmM * mu[km_base + i]
                var muz_ip = wpM * mu[k_base + ip] + wmM * mu[km_base + ip]
                var tp_u = Float64(0.5) * (tp_ij + tp_ip)
                var mu_u = Float64(0.5) * (muz_ij + muz_ip)
                var bspq_i = bm * s[row + i] + cm * sl[row + i] + q[k_base + i]
                var bspq_ip = bm * s[row + ip] + cm * sl[row + ip] + q[k_base + ip]
                nu[k_base + i] = (
                    RGASD * tp_u * (bspq_ip - bspq_i) * inv_dx
                    + mu_u * (fip[k_base + ip] - fip[k_base + i]) * inv_dx
                )

                var tp_jp = wpM * (t[k_base_p + i] - tstr) + wmM * (t[km_base_p + i] - tstr)
                var muz_jp = wpM * mu[k_base_p + i] + wmM * mu[km_base_p + i]
                var tp_v = Float64(0.5) * (tp_ij + tp_jp)
                var mu_v = Float64(0.5) * (muz_ij + muz_jp)
                var bspq_jp = bm * s[row_p + i] + cm * sl[row_p + i] + q[k_base_p + i]
                nv[k_base + i] = (
                    RGASD * tp_v * (bspq_jp - bspq_i) * inv_dy
                    + mu_v * (fip[k_base_p + i] - fip[k_base + i]) * inv_dy
                )

                var q_k = q[k_base + i]
                var q_kp1 = q[kp1_base + i]
                var q_km = q[km_base + i]
                var qbar = wps * q_kp1 + wms * Float64(0.5) * (q_k + q_km)
                qbar = wpt * qbar + wmt * q_k
                var mulin = idzt * (q_kp1 - q_k) + qbar
                nw[k_base + i] = -GRAV * (mu[k_base + i] - mulin)

                var bspq_kp1 = bm1 * s[row + i] + cm1 * sl[row + i] + q_kp1
                var p_kp1 = fip[kp1_base + i] + RGASD * tstr * bspq_kp1
                var p_k = fip[k_base + i] + RGASD * tstr * bspq_i
                var nt_raw = inv_t * (
                    log(t[k_base + i] / tstr)
                    + (idzt / (RGASD * tstr)) * (p_kp1 - p_k)
                    - mulin
                )
                var w_nt = nt_raw + igt * nw[k_base + i]
                nt[k_base + i] = w2 * (w_nt + igt2 * Float64(0.0))
                nf[k_base + i] = w2 * (w_nt - w1 * Float64(0.0))

    parallelize(nli_work, nworkers)

    def nc_work(wid: Int) {
        imm nu, imm nv, imm nc, imm nw, imm zd, imm s, imm sl,
        imm b_m, imm c_m, imm bzz, imm dbdz_m, imm dcdz_m,
        imm wp_m, imm wm_m, imm wp_C, imm wm_C, imm wp_A, imm wm_A, imm onezero,
        imm nk, imm nj, imm ni, imm nworkers,
        imm inv_dx, imm inv_dy, imm inv_t, imm igt, imm bar1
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
            var jm = _jm1(j, nj)
            var row = j * ni
            var row_m = jm * ni
            var k_base = k * plane + row
            var km_base = km * plane + row
            var k_base_m = k * plane + row_m
            var oz = onezero[k]
            var dbm = dbdz_m[k]
            var dcm = dcdz_m[k]
            for i in range(ni):
                var im = _im1(i, ni)
                var log_m = log(Float64(1.0) + dbm * s[row + i] + dcm * sl[row + i])
                var nc_raw = (
                    inv_t
                    * (
                        log_m
                        + (bar1 * (b_m[k] - bzz[k]) - dbm) * s[row + i]
                        + (bar1 * (c_m[k] - Float64(0.0)) - dcm) * sl[row + i]
                    )
                    + (wp_C[k] - wp_m[k]) * zd[k_base + i]
                    + (wm_C[k] - wm_m[k]) * oz * zd[km_base + i]
                )
                var ndiv = (nu[k_base + i] - nu[k_base + im]) * inv_dx + (
                    nv[k_base + i] - nv[k_base_m + i]
                ) * inv_dy
                nc[k_base + i] = ndiv - inv_t * (
                    nc_raw - igt * (wp_A[k] * nw[k_base + i] + wm_A[k] * oz * nw[km_base + i])
                )

    parallelize(nc_work, nworkers)

    var nworkers_j = min(_effective_workers(), max(1, nj))

    def bottom_nt(jid: Int) {
        imm nt, imm wpstar, imm wmstar, imm nk, imm nj, imm ni, imm nworkers_j
    }:
        var chunk = (nj + nworkers_j - 1) // nworkers_j
        var j0 = jid * chunk
        var j1 = min(j0 + chunk, nj)
        var plane = nj * ni
        var k_bot = nk - 1
        var wps = wpstar[k_bot]
        var wms = wmstar[k_bot]
        for j in range(j0, j1):
            var bot = k_bot * plane + j * ni
            var abv = (nk - 2) * plane + j * ni
            for i in range(ni):
                nt[bot + i] = (nt[bot + i] - wms * nt[abv + i]) / wps

    parallelize(bottom_nt, nworkers_j)

    def rhs_work(wid: Int) {
        imm rhs_sol, imm pre_rc, imm nc, imm nt, imm nf,
        imm idz_m, imm wp_m, imm wm_m, imm wp_A, imm wm_A, imm onezero,
        imm nk, imm nj, imm ni, imm nworkers, imm epsi, imm bar1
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
            var row = j * ni
            var k_base = k * plane + row
            var km_base = km * plane + row
            var oz = onezero[k]
            var c1 = idz_m[k] + wp_m[k]
            var c2 = (idz_m[k] - wm_m[k]) * oz
            var c3 = wp_A[k] * epsi
            var c4 = wm_A[k] * epsi * oz
            for i in range(ni):
                rhs_sol[k_base + i] = pre_rc[k_base + i] - nc[k_base + i] + (
                    c1 * nt[k_base + i]
                    - c2 * nt[km_base + i]
                    + c3 * nf[k_base + i]
                    + c4 * nf[km_base + i]
                ) * bar1

    parallelize(rhs_work, nworkers)

    def bottom_rhs(jid: Int) {
        imm rhs_sol, imm nt, imm wpstar, imm nk, imm nj, imm ni, imm nworkers_j, imm cssp
    }:
        var chunk = (nj + nworkers_j - 1) // nworkers_j
        var j0 = jid * chunk
        var j1 = min(j0 + chunk, nj)
        var plane = nj * ni
        var k_bot = nk - 1
        var wps = wpstar[k_bot]
        for j in range(j0, j1):
            var bot = k_bot * plane + j * ni
            for i in range(ni):
                nt[bot + i] = wps * nt[bot + i]
                rhs_sol[bot + i] = rhs_sol[bot + i] - cssp * nt[bot + i]

    parallelize(bottom_rhs, nworkers_j)
    return PythonObject(None)


def py_fislp_bac(
    u_arr: PythonObject,
    v_arr: PythonObject,
    w_arr: PythonObject,
    t_arr: PythonObject,
    zd_arr: PythonObject,
    s_arr: PythonObject,
    q_arr: PythonObject,
    gp_arr: PythonObject,
    lhs_arr: PythonObject,
    ru_arr: PythonObject,
    rv_arr: PythonObject,
    rt_arr: PythonObject,
    rw_arr: PythonObject,
    rf_arr: PythonObject,
    nu_arr: PythonObject,
    nv_arr: PythonObject,
    nt_arr: PythonObject,
    nw_arr: PythonObject,
    nf_arr: PythonObject,
    sl_arr: PythonObject,
    fis0_arr: PythonObject,
    bm_arr: PythonObject,
    cm_arr: PythonObject,
    bt_arr: PythonObject,
    ct_arr: PythonObject,
    dzt_arr: PythonObject,
    idzt_arr: PythonObject,
    dbt_arr: PythonObject,
    dct_arr: PythonObject,
    wpt_arr: PythonObject,
    wmt_arr: PythonObject,
    wps_arr: PythonObject,
    wms_arr: PythonObject,
    meta: PythonObject,
) raises -> PythonObject:
    """Back-substitution from Helmholtz P to (u, v, w, T, s, zd, q), float64.

    meta = (nk, nj, ni, inv_dx, inv_dy, tstr, tau, inv_t, gama, epsi, bar1,
            alfas, betas, css, hydrostatic_int)
    gp is scratch of shape (nk+1, nj, ni).
    """
    var nk = Int(py=meta[0])
    var nj = Int(py=meta[1])
    var ni = Int(py=meta[2])
    var inv_dx = Float64(py=meta[3])
    var inv_dy = Float64(py=meta[4])
    var tstr = Float64(py=meta[5])
    var tau = Float64(py=meta[6])
    var inv_t = Float64(py=meta[7])
    var gama = Float64(py=meta[8])
    var epsi = Float64(py=meta[9])
    var bar1 = Float64(py=meta[10])
    var alfas = Float64(py=meta[11])
    var betas = Float64(py=meta[12])
    var css = Float64(py=meta[13])
    var hydrostatic = Int(py=meta[14]) != 0

    var u_o = _flat_numpy(u_arr)
    var v_o = _flat_numpy(v_arr)
    var w_o = _flat_numpy(w_arr)
    var t_o = _flat_numpy(t_arr)
    var zd_o = _flat_numpy(zd_arr)
    var s_o = _flat_numpy(s_arr)
    var q_o = _flat_numpy(q_arr)
    var gp_o = _flat_numpy(gp_arr)
    var lhs_o = _flat_numpy(lhs_arr)
    var ru_o = _flat_numpy(ru_arr)
    var rv_o = _flat_numpy(rv_arr)
    var rt_o = _flat_numpy(rt_arr)
    var rw_o = _flat_numpy(rw_arr)
    var rf_o = _flat_numpy(rf_arr)
    var nu_o = _flat_numpy(nu_arr)
    var nv_o = _flat_numpy(nv_arr)
    var nt_o = _flat_numpy(nt_arr)
    var nw_o = _flat_numpy(nw_arr)
    var nf_o = _flat_numpy(nf_arr)
    var sl_o = _flat_numpy(sl_arr)
    var fis0_o = _flat_numpy(fis0_arr)
    var bm_o = _flat_numpy(bm_arr)
    var cm_o = _flat_numpy(cm_arr)
    var bt_o = _flat_numpy(bt_arr)
    var ct_o = _flat_numpy(ct_arr)
    var dzt_o = _flat_numpy(dzt_arr)
    var idzt_o = _flat_numpy(idzt_arr)
    var dbt_o = _flat_numpy(dbt_arr)
    var dct_o = _flat_numpy(dct_arr)
    var wpt_o = _flat_numpy(wpt_arr)
    var wmt_o = _flat_numpy(wmt_arr)
    var wps_o = _flat_numpy(wps_arr)
    var wms_o = _flat_numpy(wms_arr)

    var u = from_numpy_array[DType.float64](u_o)
    var v = from_numpy_array[DType.float64](v_o)
    var w = from_numpy_array[DType.float64](w_o)
    var t = from_numpy_array[DType.float64](t_o)
    var zd = from_numpy_array[DType.float64](zd_o)
    var s = from_numpy_array[DType.float64](s_o)
    var q = from_numpy_array[DType.float64](q_o)
    var gp = from_numpy_array[DType.float64](gp_o)
    var lhs = from_numpy_array[DType.float64](lhs_o)
    var ru = from_numpy_array[DType.float64](ru_o)
    var rv = from_numpy_array[DType.float64](rv_o)
    var rt = from_numpy_array[DType.float64](rt_o)
    var rw = from_numpy_array[DType.float64](rw_o)
    var rf = from_numpy_array[DType.float64](rf_o)
    var nu = from_numpy_array[DType.float64](nu_o)
    var nv = from_numpy_array[DType.float64](nv_o)
    var nt = from_numpy_array[DType.float64](nt_o)
    var nw = from_numpy_array[DType.float64](nw_o)
    var nf = from_numpy_array[DType.float64](nf_o)
    var sl = from_numpy_array[DType.float64](sl_o)
    var fis0 = from_numpy_array[DType.float64](fis0_o)
    var b_m = from_numpy_array[DType.float64](bm_o)
    var c_m = from_numpy_array[DType.float64](cm_o)
    var b_t = from_numpy_array[DType.float64](bt_o)
    var c_t = from_numpy_array[DType.float64](ct_o)
    var dz_t = from_numpy_array[DType.float64](dzt_o)
    var idz_t = from_numpy_array[DType.float64](idzt_o)
    var dbdz_t = from_numpy_array[DType.float64](dbt_o)
    var dcdz_t = from_numpy_array[DType.float64](dct_o)
    var wp_t = from_numpy_array[DType.float64](wpt_o)
    var wm_t = from_numpy_array[DType.float64](wmt_o)
    var wpstar = from_numpy_array[DType.float64](wps_o)
    var wmstar = from_numpy_array[DType.float64](wms_o)

    var nworkers = min(_effective_workers(), max(1, nj))

    def col_work(jid: Int) {
        imm u, imm v, imm w, imm t, imm zd, imm s, imm q, imm gp,
        imm lhs, imm ru, imm rv, imm rt, imm rw, imm rf,
        imm nu, imm nv, imm nt, imm nw, imm nf, imm sl, imm fis0,
        imm b_m, imm c_m, imm b_t, imm c_t, imm dz_t, imm idz_t,
        imm dbdz_t, imm dcdz_t, imm wp_t, imm wm_t, imm wpstar, imm wmstar,
        imm nk, imm nj, imm ni, imm nworkers,
        imm inv_dx, imm inv_dy, imm tstr, imm tau, imm inv_t, imm gama, imm epsi,
        imm bar1, imm alfas, imm betas, imm css, imm hydrostatic
    }:
        var chunk = (nj + nworkers - 1) // nworkers
        var j0 = jid * chunk
        var j1 = min(j0 + chunk, nj)
        var plane = nj * ni
        var w_fac = tau * RGASD * tstr / GRAV
        for j in range(j0, j1):
            var jp = _jp1(j, nj)
            var row = j * ni
            var row_p = jp * ni
            for i in range(ni):
                var ip = _ip1(i, ni)
                for k in range(nk):
                    gp[k * plane + row + i] = lhs[k * plane + row + i]
                var bot = (nk - 1) * plane + row + i
                var abv = (nk - 2) * plane + row + i
                gp[nk * plane + row + i] = (
                    alfas * lhs[bot] + betas * lhs[abv] - css * (rt[bot] - nt[bot])
                )

                for k in range(nk):
                    var km = k - 1 if k > 0 else 0
                    var k_base = k * plane + row + i
                    var kp1 = (k + 1) * plane + row + i
                    var km_i = km * plane + row + i
                    var w1p = wpstar[k] * gp[kp1] + wmstar[k] * Float64(0.5) * (
                        gp[k_base] + gp[km_i]
                    )
                    var p_bar = wp_t[k] * w1p + wm_t[k] * gp[k_base]
                    w[k_base] = w_fac * (
                        rf[k_base]
                        - nf[k_base]
                        + gama * (idz_t[k] * (gp[kp1] - gp[k_base]) + CAPPA * p_bar)
                    )

                for kk in range(nk + 1):
                    q[kk * plane + row + i] = Float64(0.0)
                if not hydrostatic:
                    for k in range(nk):
                        var km = k - 1 if k > 0 else 0
                        var w4 = Float64(1.0) / (
                            Float64(1.0) + wp_t[k] * wpstar[k] * dz_t[k]
                        )
                        var w3 = Float64(0.5) * wp_t[k] * wmstar[k] * dz_t[k] * w4
                        var w2q = (
                            Float64(1.0)
                            - (wm_t[k] + Float64(0.5) * wp_t[k] * wmstar[k]) * dz_t[k]
                        ) * w4
                        var w1q = (dz_t[k] / GRAV) * w4
                        var k_base = k * plane + row + i
                        q[(k + 1) * plane + row + i] = (
                            -w3 * q[km * plane + row + i]
                            + w2q * q[k_base]
                            - w1q * (rw[k_base] - nw[k_base] - inv_t * w[k_base])
                        )

                for k in range(nk):
                    var k_base = k * plane + row + i
                    u[k_base] = tau * (
                        ru[k_base]
                        - nu[k_base]
                        - (lhs[k * plane + row + ip] - lhs[k_base]) * inv_dx
                    )
                    v[k_base] = tau * (
                        rv[k_base]
                        - nv[k_base]
                        - (lhs[k * plane + row_p + i] - lhs[k_base]) * inv_dy
                    )

                s[row + i] = (gp[nk * plane + row + i] - fis0[row + i]) / (
                    RGASD * tstr
                ) - q[nk * plane + row + i]

                for k in range(nk):
                    zd[k * plane + row + i] = Float64(0.0)
                for k in range(nk - 1):
                    var k_base = k * plane + row + i
                    var kp1 = (k + 1) * plane + row + i
                    var pbar_t = wp_t[k] * gp[kp1] + wm_t[k] * gp[k_base]
                    var qbar_t = wp_t[k] * q[kp1] + wm_t[k] * q[k_base]
                    zd[k_base] = (
                        -tau
                        * (
                            rt[k_base]
                            - nt[k_base]
                            + gama * idz_t[k] * (gp[kp1] - gp[k_base])
                            - gama * epsi * pbar_t
                        )
                        - inv_t * bar1 * (b_t[k] * s[row + i] + c_t[k] * sl[row + i] + qbar_t)
                    )

                for k in range(nk):
                    var k_base = k * plane + row + i
                    gp[k_base] = gp[k_base] - RGASD * tstr * (
                        b_m[k] * s[row + i] + c_m[k] * sl[row + i] + q[k_base]
                    )
                gp[nk * plane + row + i] = fis0[row + i]

                for k in range(nk):
                    var km = k - 1 if k > 0 else 0
                    var k_base = k * plane + row + i
                    var kp1 = (k + 1) * plane + row + i
                    var km_i = km * plane + row + i
                    var qbar = wpstar[k] * q[kp1] + wmstar[k] * Float64(0.5) * (
                        q[k_base] + q[km_i]
                    )
                    qbar = wp_t[k] * qbar + wm_t[k] * q[k_base]
                    var w2t = exp(-qbar) * (
                        Float64(1.0) + dbdz_t[k] * s[row + i] + dcdz_t[k] * sl[row + i]
                    )
                    t[k_base] = (tstr - (idz_t[k] / RGASD) * (gp[kp1] - gp[k_base])) / w2t

    parallelize(col_work, nworkers)
    return PythonObject(None)
