# ===----------------------------------------------------------------------=== #
# Phase 7.2 Mojo 1.2 / MAX 26.7 GEM-MACH 3.2 Column Kernels
#
#   - py_mach_vert_diff_tridiag : Batched Thomas solver over (nk, ncol) columns
#                                 (unit-stride SIMD along ncol, parallelize over chunks)
#   - py_mach_adom2kpp_ros2     : Exact analytical 2-stage L-stable Rosenbrock
#                                 (ROS2) solver for the NO-NO2-O3-SO2-H2SO4
#                                 photochemical core with exact family conservation
# ===----------------------------------------------------------------------=== #

from std.algorithm import vectorize
from std.ffi import external_call
from std.math import abs, exp, max, min, sqrt
from max.algorithm import parallelize
from std.python import PythonObject
from std.python.numpy import from_numpy_array
from gem_mojo_kernels.common import (
    SIMD_F64,
    _effective_workers,
    _flat_numpy,
)

comptime ROS2_GAMMA: Float64 = 1.7071067811865475  # 1 + 1/sqrt(2)


def py_mach_vert_diff_tridiag(
    out_arr: PythonObject,
    cp_arr: PythonObject,
    dp_arr: PythonObject,
    lower_arr: PythonObject,
    diag_arr: PythonObject,
    upper_arr: PythonObject,
    rhs_arr: PythonObject,
    meta: PythonObject,
) raises -> PythonObject:
    """Batched Thomas solve for (nk, ncol) independent columns with SIMD along ncol.

    meta = (nk, ncol)
    """
    var nk = Int(py=meta[0])
    var ncol = Int(py=meta[1])

    var out_o = _flat_numpy(out_arr)
    var cp_o = _flat_numpy(cp_arr)
    var dp_o = _flat_numpy(dp_arr)
    var lo_o = _flat_numpy(lower_arr)
    var di_o = _flat_numpy(diag_arr)
    var up_o = _flat_numpy(upper_arr)
    var rh_o = _flat_numpy(rhs_arr)

    var out = from_numpy_array[DType.float64](out_o)
    var cp = from_numpy_array[DType.float64](cp_o)
    var dp = from_numpy_array[DType.float64](dp_o)
    var lo = from_numpy_array[DType.float64](lo_o)
    var di = from_numpy_array[DType.float64](di_o)
    var up = from_numpy_array[DType.float64](up_o)
    var rh = from_numpy_array[DType.float64](rh_o)

    var out_p = out.unsafe_ptr()
    var cp_p = cp.unsafe_ptr()
    var dp_p = dp.unsafe_ptr()
    var lo_p = lo.unsafe_ptr()
    var di_p = di.unsafe_ptr()
    var up_p = up.unsafe_ptr()
    var rh_p = rh.unsafe_ptr()

    var nworkers = min(_effective_workers(), max(1, (ncol + 31) // 32))

    def col_work(wid: Int) {
        imm out_p, imm cp_p, imm dp_p, imm lo_p, imm di_p, imm up_p, imm rh_p,
        imm nk, imm ncol, imm nworkers
    }:
        var chunk = (ncol + nworkers - 1) // nworkers
        var c0 = wid * chunk
        var c1 = min(c0 + chunk, ncol)
        var count = c1 - c0
        if count <= 0:
            return

        # k = 0 forward init
        var cp_w = cp_p
        var dp_w = dp_p
        var out_w = out_p

        def init_k0[w: Int](ii: Int) {
            mut cp_w, mut dp_w, imm di_p, imm up_p, imm rh_p, imm c0
        }:
            var c = c0 + ii
            var d = di_p.unsafe_load[width=w](c)
            var eps = SIMD[DType.float64, w](1.0e-30)
            var safe_d = max(d, eps)
            cp_w.unsafe_store(c, up_p.unsafe_load[width=w](c) / safe_d)
            dp_w.unsafe_store(c, rh_p.unsafe_load[width=w](c) / safe_d)

        vectorize[SIMD_F64](count, init_k0)

        # Forward sweep k = 1 .. nk - 1
        for k in range(1, nk):
            var row = k * ncol + c0
            var prev = (k - 1) * ncol + c0

            def fwd_k[w: Int](ii: Int) {
                mut cp_w, mut dp_w, imm lo_p, imm di_p, imm up_p, imm rh_p,
                imm row, imm prev
            }:
                var l = lo_p.unsafe_load[width=w](row + ii)
                var d = di_p.unsafe_load[width=w](row + ii) - l * cp_w.unsafe_load[width=w](prev + ii)
                var eps = SIMD[DType.float64, w](1.0e-30)
                var safe_d = max(d, eps)
                cp_w.unsafe_store(row + ii, up_p.unsafe_load[width=w](row + ii) / safe_d)
                dp_w.unsafe_store(
                    row + ii,
                    (rh_p.unsafe_load[width=w](row + ii) - l * dp_w.unsafe_load[width=w](prev + ii)) / safe_d,
                )

            vectorize[SIMD_F64](count, fwd_k)

        # Back substitution k = nk - 1 .. 0
        var bot = (nk - 1) * ncol + c0

        def copy_bot[w: Int](ii: Int) {mut out_w, imm dp_p, imm bot}:
            out_w.unsafe_store(bot + ii, dp_p.unsafe_load[width=w](bot + ii))

        vectorize[SIMD_F64](count, copy_bot)

        for k_rev in range(nk - 1):
            var k = nk - 2 - k_rev
            var row = k * ncol + c0
            var nxt = (k + 1) * ncol + c0

            def bwd_k[w: Int](ii: Int) {mut out_w, imm cp_p, imm dp_p, imm row, imm nxt}:
                out_w.unsafe_store(
                    row + ii,
                    dp_p.unsafe_load[width=w](row + ii)
                    - cp_p.unsafe_load[width=w](row + ii) * out_w.unsafe_load[width=w](nxt + ii),
                )

            vectorize[SIMD_F64](count, bwd_k)

    parallelize(col_work, nworkers)
    var _keep = len(out) + len(cp) + len(dp) + len(lo) + len(di) + len(up) + len(rh)
    if _keep < 0:
        raise Error("py_mach_vert_diff_tridiag: impossible span length")
    return PythonObject(None)


def py_mach_adom2kpp_ros2(
    no_out_arr: PythonObject,
    no2_out_arr: PythonObject,
    o3_out_arr: PythonObject,
    so2_out_arr: PythonObject,
    h2so4_out_arr: PythonObject,
    no_in_arr: PythonObject,
    no2_in_arr: PythonObject,
    o3_in_arr: PythonObject,
    so2_in_arr: PythonObject,
    h2so4_in_arr: PythonObject,
    j_no2_arr: PythonObject,
    k_no_o3_arr: PythonObject,
    k_so2_arr: PythonObject,
    meta: PythonObject,
) raises -> PythonObject:
    """Exact 2-stage L-stable ROS2 solver for NO-NO2-O3-SO2-H2SO4 in float64.

    Exploits the exact 3x3 + 2x2 block structure of A = I - gamma*dt*J to solve
    in closed form without matrix allocations or LAPACK, preserving exact
    NO+NO2 and SO2+H2SO4 family conservation and non-negativity.

    meta = (n_pts, dt)
    """
    var n_pts = Int(py=meta[0])
    var dt = Float64(py=meta[1])
    var h = ROS2_GAMMA * dt

    var no_o = _flat_numpy(no_out_arr)
    var no2_o = _flat_numpy(no2_out_arr)
    var o3_o = _flat_numpy(o3_out_arr)
    var so2_o = _flat_numpy(so2_out_arr)
    var h2s_o = _flat_numpy(h2so4_out_arr)
    var no_i = _flat_numpy(no_in_arr)
    var no2_i = _flat_numpy(no2_in_arr)
    var o3_i = _flat_numpy(o3_in_arr)
    var so2_i = _flat_numpy(so2_in_arr)
    var h2s_i = _flat_numpy(h2so4_in_arr)
    var j_o = _flat_numpy(j_no2_arr)
    var kno_o = _flat_numpy(k_no_o3_arr)
    var kso_o = _flat_numpy(k_so2_arr)

    var no_out = from_numpy_array[DType.float64](no_o)
    var no2_out = from_numpy_array[DType.float64](no2_o)
    var o3_out = from_numpy_array[DType.float64](o3_o)
    var so2_out = from_numpy_array[DType.float64](so2_o)
    var h2s_out = from_numpy_array[DType.float64](h2s_o)
    var no_in = from_numpy_array[DType.float64](no_i)
    var no2_in = from_numpy_array[DType.float64](no2_i)
    var o3_in = from_numpy_array[DType.float64](o3_i)
    var so2_in = from_numpy_array[DType.float64](so2_i)
    var h2s_in = from_numpy_array[DType.float64](h2s_i)
    var j_no2 = from_numpy_array[DType.float64](j_o)
    var k_no_o3 = from_numpy_array[DType.float64](kno_o)
    var k_so2 = from_numpy_array[DType.float64](kso_o)

    var no_op = no_out.unsafe_ptr()
    var no2_op = no2_out.unsafe_ptr()
    var o3_op = o3_out.unsafe_ptr()
    var so2_op = so2_out.unsafe_ptr()
    var h2s_op = h2s_out.unsafe_ptr()
    var no_ip = no_in.unsafe_ptr()
    var no2_ip = no2_in.unsafe_ptr()
    var o3_ip = o3_in.unsafe_ptr()
    var so2_ip = so2_in.unsafe_ptr()
    var h2s_ip = h2s_in.unsafe_ptr()
    var j_p = j_no2.unsafe_ptr()
    var kno_p = k_no_o3.unsafe_ptr()
    var kso_p = k_so2.unsafe_ptr()

    var nworkers = min(_effective_workers(), max(1, (n_pts + 255) // 256))

    def ros2_work(wid: Int) {
        imm no_op, imm no2_op, imm o3_op, imm so2_op, imm h2s_op,
        imm no_ip, imm no2_ip, imm o3_ip, imm so2_ip, imm h2s_ip,
        imm j_p, imm kno_p, imm kso_p,
        imm n_pts, imm nworkers, imm dt, imm h
    }:
        var chunk = (n_pts + nworkers - 1) // nworkers
        var start = wid * chunk
        var end = min(start + chunk, n_pts)
        for idx in range(start, end):
            var y0_no = max(Float64(0.0), no_ip[unsafe_offset=idx])
            var y0_no2 = max(Float64(0.0), no2_ip[unsafe_offset=idx])
            var y0_o3 = max(Float64(0.0), o3_ip[unsafe_offset=idx])
            var y0_so2 = max(Float64(0.0), so2_ip[unsafe_offset=idx])
            var y0_h2s = max(Float64(0.0), h2s_ip[unsafe_offset=idx])

            var jv = j_p[unsafe_offset=idx]
            var knov = kno_p[unsafe_offset=idx]
            var ksov = kso_p[unsafe_offset=idx]

            # Stage 1 RHS f0
            var prod0 = knov * y0_no * y0_o3
            var phot0 = jv * y0_no2
            var ox0 = ksov * y0_so2
            var f0_0 = phot0 - prod0
            var f0_1 = -f0_0
            var f0_2 = f0_0
            var f0_3 = -ox0
            var f0_4 = ox0

            # Analytical block solve A * k1 = f0
            var a = h * knov * y0_o3
            var b = h * jv
            var c = h * knov * y0_no
            var d = h * ksov
            var inv_det = Float64(1.0) / (Float64(1.0) + a + b + c)
            var inv_1pd = Float64(1.0) / (Float64(1.0) + d)

            var k1_0 = (f0_0 + b * (f0_0 + f0_1) + c * (f0_0 - f0_2)) * inv_det
            var k1_1 = (f0_0 + f0_1) - k1_0
            var k1_2 = k1_0 - (f0_0 - f0_2)
            var k1_3 = f0_3 * inv_1pd
            var k1_4 = f0_4 + d * k1_3

            # Stage 2 midpoint y_mid = y0 + dt * k1
            var ym_no = y0_no + dt * k1_0
            var ym_no2 = y0_no2 + dt * k1_1
            var ym_o3 = y0_o3 + dt * k1_2
            var ym_so2 = y0_so2 + dt * k1_3

            var prodm = knov * ym_no * ym_o3
            var photm = jv * ym_no2
            var oxm = ksov * ym_so2
            var r2_0 = (photm - prodm) - Float64(2.0) * k1_0
            var r2_1 = -(photm - prodm) - Float64(2.0) * k1_1
            var r2_2 = (photm - prodm) - Float64(2.0) * k1_2
            var r2_3 = -oxm - Float64(2.0) * k1_3
            var r2_4 = oxm - Float64(2.0) * k1_4

            var k2_0 = (r2_0 + b * (r2_0 + r2_1) + c * (r2_0 - r2_2)) * inv_det
            var k2_1 = (r2_0 + r2_1) - k2_0
            var k2_2 = k2_0 - (r2_0 - r2_2)
            var k2_3 = r2_3 * inv_1pd
            var k2_4 = r2_4 + d * k2_3

            # Combine ROS2 step
            var y1_no = y0_no + dt * (Float64(1.5) * k1_0 + Float64(0.5) * k2_0)
            var y1_no2 = y0_no2 + dt * (Float64(1.5) * k1_1 + Float64(0.5) * k2_1)
            var y1_o3 = y0_o3 + dt * (Float64(1.5) * k1_2 + Float64(0.5) * k2_2)
            var y1_so2 = y0_so2 + dt * (Float64(1.5) * k1_3 + Float64(0.5) * k2_3)
            var y1_h2s = y0_h2s + dt * (Float64(1.5) * k1_4 + Float64(0.5) * k2_4)

            # Family-preserving non-negativity projection + exact total rescaling
            var n0 = y0_no + y0_no2
            if y1_no < Float64(0.0) and y1_no2 < Float64(0.0):
                y1_no = Float64(0.0)
                y1_no2 = n0
            elif y1_no < Float64(0.0):
                y1_no = Float64(0.0)
                y1_no2 = n0
            elif y1_no2 < Float64(0.0):
                y1_no = n0
                y1_no2 = Float64(0.0)
            var n1 = y1_no + y1_no2
            if n1 > Float64(0.0):
                var sn = n0 / n1
                y1_no *= sn
                y1_no2 *= sn
            else:
                y1_no = Float64(0.0)
                y1_no2 = n0

            if y1_o3 < Float64(0.0):
                y1_o3 = Float64(0.0)

            var s0 = y0_so2 + y0_h2s
            if y1_so2 < Float64(0.0) and y1_h2s < Float64(0.0):
                y1_so2 = Float64(0.0)
                y1_h2s = s0
            elif y1_so2 < Float64(0.0):
                y1_so2 = Float64(0.0)
                y1_h2s = s0
            elif y1_h2s < Float64(0.0):
                y1_so2 = s0
                y1_h2s = Float64(0.0)
            var s1 = y1_so2 + y1_h2s
            if s1 > Float64(0.0):
                var ss = s0 / s1
                y1_so2 *= ss
                y1_h2s *= ss
            else:
                y1_so2 = Float64(0.0)
                y1_h2s = s0

            no_op[unsafe_offset=idx] = y1_no
            no2_op[unsafe_offset=idx] = y1_no2
            o3_op[unsafe_offset=idx] = y1_o3
            so2_op[unsafe_offset=idx] = y1_so2
            h2s_op[unsafe_offset=idx] = y1_h2s

    parallelize(ros2_work, nworkers)
    var _keep = (
        len(no_out) + len(no2_out) + len(o3_out) + len(so2_out) + len(h2s_out)
        + len(no_in) + len(no2_in) + len(o3_in) + len(so2_in) + len(h2s_in)
        + len(j_no2) + len(k_no_o3) + len(k_so2)
    )
    if _keep < 0:
        raise Error("py_mach_adom2kpp_ros2: impossible span length")
    return PythonObject(None)


def py_mach_cam2bins_step(
    h_out_arr: PythonObject,
    f_out_arr: PythonObject,
    c_out_arr: PythonObject,
    h_in_arr: PythonObject,
    f_in_arr: PythonObject,
    c_in_arr: PythonObject,
    t_arr: PythonObject,
    rh_arr: PythonObject,
    meta: PythonObject,
) raises -> PythonObject:
    """CAM2BINS H2SO4 condensation + Brownian coagulation (batched over nk * ncol).

    meta = (n_total, dt, e0_um, e1_um, e2_um)
    """
    var n_total = Int(py=meta[0])
    var dt = Float64(py=meta[1])
    var e0 = Float64(py=meta[2])
    var e1 = Float64(py=meta[3])
    var e2 = Float64(py=meta[4])

    var r_fine = Float64(0.5) * sqrt(e0 * e1)
    var r_coarse = Float64(0.5) * sqrt(e1 * e2)
    var w_fine = Float64(1.0) / r_fine
    var w_coarse = Float64(1.0) / r_coarse
    var w_sum = w_fine + w_coarse
    var frac_fine = w_fine / w_sum
    var frac_coarse = w_coarse / w_sum

    var ho_o = _flat_numpy(h_out_arr)
    var fo_o = _flat_numpy(f_out_arr)
    var co_o = _flat_numpy(c_out_arr)
    var hi_o = _flat_numpy(h_in_arr)
    var fi_o = _flat_numpy(f_in_arr)
    var ci_o = _flat_numpy(c_in_arr)
    var t_o = _flat_numpy(t_arr)
    var rh_o = _flat_numpy(rh_arr)

    var h_out = from_numpy_array[DType.float64](ho_o)
    var f_out = from_numpy_array[DType.float64](fo_o)
    var c_out = from_numpy_array[DType.float64](co_o)
    var h_in = from_numpy_array[DType.float64](hi_o)
    var f_in = from_numpy_array[DType.float64](fi_o)
    var c_in = from_numpy_array[DType.float64](ci_o)
    var temp = from_numpy_array[DType.float64](t_o)
    var relh = from_numpy_array[DType.float64](rh_o)

    var hop = h_out.unsafe_ptr()
    var fop = f_out.unsafe_ptr()
    var cop = c_out.unsafe_ptr()
    var hip = h_in.unsafe_ptr()
    var fip = f_in.unsafe_ptr()
    var cip = c_in.unsafe_ptr()
    var tp = temp.unsafe_ptr()
    var rhp = relh.unsafe_ptr()

    var nworkers = min(_effective_workers(), max(1, n_total))

    def cam_work(wid: Int) {
        mut hop, mut fop, mut cop,
        imm hip, imm fip, imm cip, imm tp, imm rhp,
        imm n_total, imm nworkers, imm dt, imm frac_fine, imm frac_coarse
    }:
        var chunk = (n_total + nworkers - 1) // nworkers
        var start = wid * chunk
        var end = min(start + chunk, n_total)
        for idx in range(start, end):
            var h0 = max(hip[unsafe_offset=idx], Float64(0.0))
            var f0 = max(fip[unsafe_offset=idx], Float64(0.0))
            var c0 = max(cip[unsafe_offset=idx], Float64(0.0))
            var t_val = max(tp[unsafe_offset=idx], Float64(150.0))
            var rh_val = min(max(rhp[unsafe_offset=idx], Float64(0.01)), Float64(1.0))

            var t_ratio = t_val / Float64(273.15)
            var t_pow = external_call["pow", Float64](t_ratio, Float64(1.75))
            var k_cond = Float64(4.0e-4) * t_pow * (Float64(0.35) + Float64(0.65) * rh_val)
            var h1 = h0 * exp(-k_cond * dt)
            var condensed = h0 - h1
            var f1 = f0 + condensed * frac_fine
            var c1 = c0 + condensed * frac_coarse

            var k_coag = Float64(2.5e-5) * t_ratio * (Float64(0.5) + Float64(0.5) * rh_val)
            var remain = exp(-k_coag * dt)
            var transfer = f1 * (Float64(1.0) - remain)
            var f2 = f1 - transfer
            var c2 = c1 + transfer

            var s0 = h0 + f0 + c0
            var s2 = h1 + f2 + c2
            if s2 > Float64(0.0):
                var sc = s0 / s2
                h1 = max(h1 * sc, Float64(0.0))
                f2 = max(f2 * sc, Float64(0.0))
                c2 = max(c2 * sc, Float64(0.0))
            else:
                h1 = Float64(0.0)
                f2 = Float64(0.0)
                c2 = max(s0, Float64(0.0))

            hop[unsafe_offset=idx] = h1
            fop[unsafe_offset=idx] = f2
            cop[unsafe_offset=idx] = c2

    parallelize(cam_work, nworkers)
    var _keep = len(h_out) + len(f_out) + len(c_out) + len(h_in) + len(f_in) + len(c_in) + len(temp) + len(relh)
    if _keep < 0:
        raise Error("py_mach_cam2bins_step: impossible span length")
    return PythonObject(None)
