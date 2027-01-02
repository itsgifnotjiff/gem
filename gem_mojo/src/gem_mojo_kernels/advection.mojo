# Mojo 1.2 Dynamic 3D Semi-Lagrangian Advection Kernels (ADZ)
# Mirrors:
#   - src/gemdyn/src/base/turbo_tricublin.c   (non-uniform z tricubic + monotonic)
#   - src/gemdyn/src/base/adz_traject.F90     (fixed-point departure trajectories)
#   - src/gemdyn/src/base/adz_interp_traj.F90 (staggered U/V cubic trajectory interp)
#
# Canonical row-major layouts:
#   - Extended source field:  (nk, nj_ext, ni_ext) or batched (n_fields, nk, nj_ext, ni_ext)
#   - Arrival departure coords: px, py, pz each (nk, nj, ni) float64
#     px, py are 0-based fractional indices into the extended source array
#     pz is 0-based fractional vertical index in [0, nk - 1].

from max.algorithm import parallelize
from std.collections import Array
from std.math import floor, max, min
from std.python import PythonObject
from std.python.numpy import from_numpy_array
from gem_mojo_kernels.common import _effective_workers, _flat_numpy


@always_inline
def _lagrange4_uniform(t: Float64) -> Array[Float64, 4]:
    """4-point cubic Lagrange weights on uniform stencil {-1, 0, 1, 2} at t in [0, 1]."""
    var tm1 = t - Float64(1.0)
    var tm2 = t - Float64(2.0)
    var tp1 = t + Float64(1.0)
    var w = Array[Float64, 4](uninitialized=True)
    w[0] = -t * tm1 * tm2 / Float64(6.0)
    w[1] = tp1 * tm1 * tm2 / Float64(2.0)
    w[2] = -tp1 * t * tm2 / Float64(2.0)
    w[3] = tp1 * t * tm1 / Float64(6.0)
    return w^


@always_inline
def _lagrange4_nonuniform(
    z: Float64, z0: Float64, z1: Float64, z2: Float64, z3: Float64
) -> Array[Float64, 4]:
    """4-point cubic Lagrange weights on non-uniform vertical nodes (z0, z1, z2, z3)."""
    var dz0 = z - z0
    var dz1 = z - z1
    var dz2 = z - z2
    var dz3 = z - z3
    var w = Array[Float64, 4](uninitialized=True)
    w[0] = (dz1 * dz2 * dz3) / ((z0 - z1) * (z0 - z2) * (z0 - z3))
    w[1] = (dz0 * dz2 * dz3) / ((z1 - z0) * (z1 - z2) * (z1 - z3))
    w[2] = (dz0 * dz1 * dz3) / ((z2 - z0) * (z2 - z1) * (z2 - z3))
    w[3] = (dz0 * dz1 * dz2) / ((z3 - z0) * (z3 - z1) * (z3 - z2))
    return w^


def py_trilinear_vec3_3d(
    out_u_arr: PythonObject,
    out_v_arr: PythonObject,
    out_w_arr: PythonObject,
    src_u_arr: PythonObject,
    src_v_arr: PythonObject,
    src_w_arr: PythonObject,
    px_arr: PythonObject,
    py_arr: PythonObject,
    pz_arr: PythonObject,
    meta: PythonObject,
) raises -> PythonObject:
    """3-component trilinear interpolation for trajectory wind lookup (tricublin_zyx3_n).

    meta = (nk, nj, ni, nj_ext, ni_ext)
    """
    var nk = Int(py=meta[0])
    var nj = Int(py=meta[1])
    var ni = Int(py=meta[2])
    var nj_ext = Int(py=meta[3])
    var ni_ext = Int(py=meta[4])

    var ou_o = _flat_numpy(out_u_arr)
    var ov_o = _flat_numpy(out_v_arr)
    var ow_o = _flat_numpy(out_w_arr)
    var su_o = _flat_numpy(src_u_arr)
    var sv_o = _flat_numpy(src_v_arr)
    var sw_o = _flat_numpy(src_w_arr)
    var px_o = _flat_numpy(px_arr)
    var py_o = _flat_numpy(py_arr)
    var pz_o = _flat_numpy(pz_arr)

    var out_u = from_numpy_array[DType.float64](ou_o)
    var out_v = from_numpy_array[DType.float64](ov_o)
    var out_w = from_numpy_array[DType.float64](ow_o)
    var src_u = from_numpy_array[DType.float64](su_o)
    var src_v = from_numpy_array[DType.float64](sv_o)
    var src_w = from_numpy_array[DType.float64](sw_o)
    var px = from_numpy_array[DType.float64](px_o)
    var py = from_numpy_array[DType.float64](py_o)
    var pz = from_numpy_array[DType.float64](pz_o)

    var total = nk * nj
    var nworkers = min(_effective_workers(), max(1, total))

    def slice_work(wid: Int) {
        imm out_u, imm out_v, imm out_w,
        imm src_u, imm src_v, imm src_w,
        imm px, imm py, imm pz,
        imm nk, imm nj, imm ni, imm nj_ext, imm ni_ext, imm total, imm nworkers
    }:
        var chunk = (total + nworkers - 1) // nworkers
        var start = wid * chunk
        var end = min(start + chunk, total)
        var plane_ext = nj_ext * ni_ext
        var max_ix = ni_ext - 2
        var max_iy = nj_ext - 2
        var max_iz = nk - 2
        for idx in range(start, end):
            var dst_base = idx * ni
            for i in range(ni):
                var pos_idx = dst_base + i
                var fx = px[pos_idx]
                var fy = py[pos_idx]
                var fz = pz[pos_idx]

                var ix = min(max(Int(floor(fx)), 0), max_ix)
                var iy = min(max(Int(floor(fy)), 0), max_iy)
                var iz = min(max(Int(floor(fz)), 0), max_iz)

                var tx = fx - Float64(ix)
                var ty = fy - Float64(iy)
                var tz = fz - Float64(iz)
                var omx = Float64(1.0) - tx
                var omy = Float64(1.0) - ty
                var omz = Float64(1.0) - tz

                var w000 = omz * omy * omx
                var w001 = omz * omy * tx
                var w010 = omz * ty * omx
                var w011 = omz * ty * tx
                var w100 = tz * omy * omx
                var w101 = tz * omy * tx
                var w110 = tz * ty * omx
                var w111 = tz * ty * tx

                var b00 = iz * plane_ext + iy * ni_ext + ix
                var b01 = b00 + ni_ext
                var b10 = b00 + plane_ext
                var b11 = b10 + ni_ext

                out_u[pos_idx] = (
                    w000 * src_u[b00] + w001 * src_u[b00 + 1]
                    + w010 * src_u[b01] + w011 * src_u[b01 + 1]
                    + w100 * src_u[b10] + w101 * src_u[b10 + 1]
                    + w110 * src_u[b11] + w111 * src_u[b11 + 1]
                )
                out_v[pos_idx] = (
                    w000 * src_v[b00] + w001 * src_v[b00 + 1]
                    + w010 * src_v[b01] + w011 * src_v[b01 + 1]
                    + w100 * src_v[b10] + w101 * src_v[b10 + 1]
                    + w110 * src_v[b11] + w111 * src_v[b11 + 1]
                )
                out_w[pos_idx] = (
                    w000 * src_w[b00] + w001 * src_w[b00 + 1]
                    + w010 * src_w[b01] + w011 * src_w[b01 + 1]
                    + w100 * src_w[b10] + w101 * src_w[b10 + 1]
                    + w110 * src_w[b11] + w111 * src_w[b11 + 1]
                )

    parallelize(slice_work, nworkers)
    return PythonObject(None)


def py_tricubic_batched_3d(
    out_arr: PythonObject,
    src_arr: PythonObject,
    px_arr: PythonObject,
    py_arr: PythonObject,
    pz_arr: PythonObject,
    z_levels_arr: PythonObject,
    meta: PythonObject,
) raises -> PythonObject:
    """Batched M-field 3D tricubic Lagrange interpolation (turbo_tricublin.c parity).

    Computes the 4+4+4 Lagrange weights ONCE per departure point and applies them
    across all M fields (e.g. 3 RHS fields or 64+ GEM-MACH tracers).
    src: (n_fields, nk, nj_ext, ni_ext) float64
    out: (n_fields, nk, nj, ni)         float64
    meta = (n_fields, nk, nj, ni, nj_ext, ni_ext)
    """
    var n_fields = Int(py=meta[0])
    var nk = Int(py=meta[1])
    var nj = Int(py=meta[2])
    var ni = Int(py=meta[3])
    var nj_ext = Int(py=meta[4])
    var ni_ext = Int(py=meta[5])

    var out_o = _flat_numpy(out_arr)
    var src_o = _flat_numpy(src_arr)
    var px_o = _flat_numpy(px_arr)
    var py_o = _flat_numpy(py_arr)
    var pz_o = _flat_numpy(pz_arr)
    var zl_o = _flat_numpy(z_levels_arr)

    var out = from_numpy_array[DType.float64](out_o)
    var src = from_numpy_array[DType.float64](src_o)
    var px = from_numpy_array[DType.float64](px_o)
    var py = from_numpy_array[DType.float64](py_o)
    var pz = from_numpy_array[DType.float64](pz_o)
    var z_lev = from_numpy_array[DType.float64](zl_o)

    var total = nk * nj
    var nworkers = min(_effective_workers(), max(1, total))

    def slice_work(wid: Int) {
        imm out, imm src, imm px, imm py, imm pz, imm z_lev,
        imm n_fields, imm nk, imm nj, imm ni, imm nj_ext, imm ni_ext,
        imm total, imm nworkers
    }:
        var chunk = (total + nworkers - 1) // nworkers
        var start = wid * chunk
        var end = min(start + chunk, total)
        var plane_ext = nj_ext * ni_ext
        var vol_ext = nk * plane_ext
        var vol_dst = nk * nj * ni
        var max_ix = ni_ext - 3
        var max_iy = nj_ext - 3
        var max_iz = nk - 2

        for idx in range(start, end):
            var dst_base = idx * ni
            for i in range(ni):
                var pos_idx = dst_base + i
                var fx = px[pos_idx]
                var fy = py[pos_idx]
                var fz = pz[pos_idx]

                var ix = min(max(Int(floor(fx)), 1), max_ix)
                var iy = min(max(Int(floor(fy)), 1), max_iy)
                var iz = min(max(Int(floor(fz)), 0), max_iz)

                var wx = _lagrange4_uniform(fx - Float64(ix))
                var wy = _lagrange4_uniform(fy - Float64(iy))

                var z_cubic = (iz >= 1) and (iz <= nk - 3)
                var wz = Array[Float64, 4](fill=Float64(0.0))
                var tz = fz - Float64(iz)
                if z_cubic:
                    var z_phys = z_lev[iz] + tz * (z_lev[iz + 1] - z_lev[iz])
                    wz = _lagrange4_nonuniform(
                        z_phys, z_lev[iz - 1], z_lev[iz], z_lev[iz + 1], z_lev[iz + 2]
                    )
                else:
                    wz[1] = Float64(1.0) - tz
                    wz[2] = tz

                var x0 = ix - 1
                var y0 = iy - 1

                for m in range(n_fields):
                    var m_src = m * vol_ext
                    var acc = Float64(0.0)
                    if z_cubic:
                        for kz in range(4):
                            var z_off = m_src + (iz - 1 + kz) * plane_ext
                            var plane_val = Float64(0.0)
                            for ky in range(4):
                                var row_off = z_off + (y0 + ky) * ni_ext + x0
                                var row_val = (
                                    wx[0] * src[row_off]
                                    + wx[1] * src[row_off + 1]
                                    + wx[2] * src[row_off + 2]
                                    + wx[3] * src[row_off + 3]
                                )
                                plane_val += wy[ky] * row_val
                            acc += wz[kz] * plane_val
                    else:
                        for kz in range(2):
                            var z_off = m_src + (iz + kz) * plane_ext
                            var plane_val = Float64(0.0)
                            for ky in range(4):
                                var row_off = z_off + (y0 + ky) * ni_ext + x0
                                var row_val = (
                                    wx[0] * src[row_off]
                                    + wx[1] * src[row_off + 1]
                                    + wx[2] * src[row_off + 2]
                                    + wx[3] * src[row_off + 3]
                                )
                                plane_val += wy[ky] * row_val
                            acc += wz[kz + 1] * plane_val
                    out[m * vol_dst + pos_idx] = acc

    parallelize(slice_work, nworkers)
    return PythonObject(None)


def py_tricubic_mono_3d(
    out_cub_arr: PythonObject,
    out_lin_arr: PythonObject,
    out_min_arr: PythonObject,
    out_max_arr: PythonObject,
    src_arr: PythonObject,
    px_arr: PythonObject,
    py_arr: PythonObject,
    pz_arr: PythonObject,
    z_levels_arr: PythonObject,
    meta: PythonObject,
) raises -> PythonObject:
    """Single-pass monotonic tricubic (tricublin_mono_zyx_n parity).

    Returns (cubic, trilinear, min_2x2x2, max_2x2x2) for quasi-monotone clipping
    and Bermejo-Conde mass conservation.
    meta = (nk, nj, ni, nj_ext, ni_ext)
    """
    var nk = Int(py=meta[0])
    var nj = Int(py=meta[1])
    var ni = Int(py=meta[2])
    var nj_ext = Int(py=meta[3])
    var ni_ext = Int(py=meta[4])

    var oc_o = _flat_numpy(out_cub_arr)
    var ol_o = _flat_numpy(out_lin_arr)
    var omi_o = _flat_numpy(out_min_arr)
    var oma_o = _flat_numpy(out_max_arr)
    var src_o = _flat_numpy(src_arr)
    var px_o = _flat_numpy(px_arr)
    var py_o = _flat_numpy(py_arr)
    var pz_o = _flat_numpy(pz_arr)
    var zl_o = _flat_numpy(z_levels_arr)

    var out_cub = from_numpy_array[DType.float64](oc_o)
    var out_lin = from_numpy_array[DType.float64](ol_o)
    var out_min = from_numpy_array[DType.float64](omi_o)
    var out_max = from_numpy_array[DType.float64](oma_o)
    var src = from_numpy_array[DType.float64](src_o)
    var px = from_numpy_array[DType.float64](px_o)
    var py = from_numpy_array[DType.float64](py_o)
    var pz = from_numpy_array[DType.float64](pz_o)
    var z_lev = from_numpy_array[DType.float64](zl_o)

    var total = nk * nj
    var nworkers = min(_effective_workers(), max(1, total))

    def slice_work(wid: Int) {
        imm out_cub, imm out_lin, imm out_min, imm out_max,
        imm src, imm px, imm py, imm pz, imm z_lev,
        imm nk, imm nj, imm ni, imm nj_ext, imm ni_ext,
        imm total, imm nworkers
    }:
        var chunk = (total + nworkers - 1) // nworkers
        var start = wid * chunk
        var end = min(start + chunk, total)
        var plane_ext = nj_ext * ni_ext
        var max_ix = ni_ext - 3
        var max_iy = nj_ext - 3
        var max_iz = nk - 2

        for idx in range(start, end):
            var dst_base = idx * ni
            for i in range(ni):
                var pos_idx = dst_base + i
                var fx = px[pos_idx]
                var fy = py[pos_idx]
                var fz = pz[pos_idx]

                var ix = min(max(Int(floor(fx)), 1), max_ix)
                var iy = min(max(Int(floor(fy)), 1), max_iy)
                var iz = min(max(Int(floor(fz)), 0), max_iz)

                var tx = fx - Float64(ix)
                var ty = fy - Float64(iy)
                var tz = fz - Float64(iz)
                var wx = _lagrange4_uniform(tx)
                var wy = _lagrange4_uniform(ty)

                var z_cubic = (iz >= 1) and (iz <= nk - 3)
                var wz = Array[Float64, 4](fill=Float64(0.0))
                if z_cubic:
                    var z_phys = z_lev[iz] + tz * (z_lev[iz + 1] - z_lev[iz])
                    wz = _lagrange4_nonuniform(
                        z_phys, z_lev[iz - 1], z_lev[iz], z_lev[iz + 1], z_lev[iz + 2]
                    )
                else:
                    wz[1] = Float64(1.0) - tz
                    wz[2] = tz

                # 1. Cubic interpolation
                var x0 = ix - 1
                var y0 = iy - 1
                var acc = Float64(0.0)
                if z_cubic:
                    for kz in range(4):
                        var z_off = (iz - 1 + kz) * plane_ext
                        var pval = Float64(0.0)
                        for ky in range(4):
                            var r_off = z_off + (y0 + ky) * ni_ext + x0
                            pval += wy[ky] * (
                                wx[0] * src[r_off] + wx[1] * src[r_off + 1]
                                + wx[2] * src[r_off + 2] + wx[3] * src[r_off + 3]
                            )
                        acc += wz[kz] * pval
                else:
                    for kz in range(2):
                        var z_off = (iz + kz) * plane_ext
                        var pval = Float64(0.0)
                        for ky in range(4):
                            var r_off = z_off + (y0 + ky) * ni_ext + x0
                            pval += wy[ky] * (
                                wx[0] * src[r_off] + wx[1] * src[r_off + 1]
                                + wx[2] * src[r_off + 2] + wx[3] * src[r_off + 3]
                            )
                        acc += wz[kz + 1] * pval
                out_cub[pos_idx] = acc

                # 2. Inner 2x2x2 trilinear + min/max
                var b00 = iz * plane_ext + iy * ni_ext + ix
                var b01 = b00 + ni_ext
                var b10 = b00 + plane_ext
                var b11 = b10 + ni_ext

                var v000 = src[b00]
                var v001 = src[b00 + 1]
                var v010 = src[b01]
                var v011 = src[b01 + 1]
                var v100 = src[b10]
                var v101 = src[b10 + 1]
                var v110 = src[b11]
                var v111 = src[b11 + 1]

                var omx = Float64(1.0) - tx
                var omy = Float64(1.0) - ty
                var omz = Float64(1.0) - tz
                out_lin[pos_idx] = (
                    omz * (omy * (omx * v000 + tx * v001) + ty * (omx * v010 + tx * v011))
                    + tz * (omy * (omx * v100 + tx * v101) + ty * (omx * v110 + tx * v111))
                )
                out_min[pos_idx] = min(
                    min(min(v000, v001), min(v010, v011)),
                    min(min(v100, v101), min(v110, v111)),
                )
                out_max[pos_idx] = max(
                    max(max(v000, v001), max(v010, v011)),
                    max(max(v100, v101), max(v110, v111)),
                )

    parallelize(slice_work, nworkers)
    return PythonObject(None)


def py_adz_traject(
    px_arr: PythonObject,
    py_arr: PythonObject,
    pz_arr: PythonObject,
    u_arr_obj: PythonObject,
    v_arr_obj: PythonObject,
    w_arr_obj: PythonObject,
    u_dep_ext_obj: PythonObject,
    v_dep_ext_obj: PythonObject,
    w_dep_ext_obj: PythonObject,
    z_lev_obj: PythonObject,
    vsearch_obj: PythonObject,
    meta: PythonObject,
) raises -> PythonObject:
    """Fixed-point departure point solver with O(1) vsearch table (adz_traject.F90).

    meta = (nk, nj, ni, nj_ext, ni_ext, hx, hy, n_iter,
            dt_a, dt_d, dtz_a, dtz_d, inv_dx, inv_dy,
            z_min, z_max, sig, ovdz_bin, n_bins)
    """
    var nk = Int(py=meta[0])
    var nj = Int(py=meta[1])
    var ni = Int(py=meta[2])
    var nj_ext = Int(py=meta[3])
    var ni_ext = Int(py=meta[4])
    var hx = Int(py=meta[5])
    var hy = Int(py=meta[6])
    var n_iter = Int(py=meta[7])
    var dt_a = Float64(py=meta[8])
    var dt_d = Float64(py=meta[9])
    var dtz_a = Float64(py=meta[10])
    var dtz_d = Float64(py=meta[11])
    var inv_dx = Float64(py=meta[12])
    var inv_dy = Float64(py=meta[13])
    var z_min = Float64(py=meta[14])
    var z_max = Float64(py=meta[15])
    var sig = Float64(py=meta[16])
    var ovdz_bin = Float64(py=meta[17])
    var n_bins = Int(py=meta[18])

    var px_o = _flat_numpy(px_arr)
    var py_o = _flat_numpy(py_arr)
    var pz_o = _flat_numpy(pz_arr)
    var ua_o = _flat_numpy(u_arr_obj)
    var va_o = _flat_numpy(v_arr_obj)
    var wa_o = _flat_numpy(w_arr_obj)
    var ud_o = _flat_numpy(u_dep_ext_obj)
    var vd_o = _flat_numpy(v_dep_ext_obj)
    var wd_o = _flat_numpy(w_dep_ext_obj)
    var zl_o = _flat_numpy(z_lev_obj)
    var vs_o = _flat_numpy(vsearch_obj)

    var px = from_numpy_array[DType.float64](px_o)
    var py = from_numpy_array[DType.float64](py_o)
    var pz = from_numpy_array[DType.float64](pz_o)
    var u_arr = from_numpy_array[DType.float64](ua_o)
    var v_arr = from_numpy_array[DType.float64](va_o)
    var w_arr = from_numpy_array[DType.float64](wa_o)
    var u_dep = from_numpy_array[DType.float64](ud_o)
    var v_dep = from_numpy_array[DType.float64](vd_o)
    var w_dep = from_numpy_array[DType.float64](wd_o)
    var z_lev = from_numpy_array[DType.float64](zl_o)
    var vsearch = from_numpy_array[DType.int32](vs_o)

    var total = nk * nj
    var nworkers = min(_effective_workers(), max(1, total))

    def slice_work(wid: Int) {
        imm px, imm py, imm pz,
        imm u_arr, imm v_arr, imm w_arr,
        imm u_dep, imm v_dep, imm w_dep,
        imm z_lev, imm vsearch,
        imm nk, imm nj, imm ni, imm nj_ext, imm ni_ext, imm hx, imm hy,
        imm n_iter, imm dt_a, imm dt_d, imm dtz_a, imm dtz_d,
        imm inv_dx, imm inv_dy, imm z_min, imm z_max, imm sig,
        imm ovdz_bin, imm n_bins, imm total, imm nworkers
    }:
        var chunk = (total + nworkers - 1) // nworkers
        var start = wid * chunk
        var end = min(start + chunk, total)
        var plane_ext = nj_ext * ni_ext
        var max_ix = ni_ext - 2
        var max_iy = nj_ext - 2
        var max_iz = nk - 2
        var x_lo = Float64(1.0)
        var x_hi = Float64(ni_ext - 3)
        var y_lo = Float64(1.0)
        var y_hi = Float64(nj_ext - 3)
        var z0 = z_lev[0]

        for idx in range(start, end):
            var k = idx // nj
            var j = idx - k * nj
            var dst_base = idx * ni
            var zk = z_lev[k]
            for i in range(ni):
                var pos_idx = dst_base + i
                var x_arr_idx = Float64(i + hx)
                var y_arr_idx = Float64(j + hy)
                var fx = px[pos_idx]
                var fy = py[pos_idx]
                var fz = pz[pos_idx]

                var ua = u_arr[pos_idx]
                var va = v_arr[pos_idx]
                var wa = w_arr[pos_idx]

                for _ in range(n_iter):
                    var ix = min(max(Int(floor(fx)), 0), max_ix)
                    var iy = min(max(Int(floor(fy)), 0), max_iy)
                    var iz = min(max(Int(floor(fz)), 0), max_iz)
                    var tx = fx - Float64(ix)
                    var ty = fy - Float64(iy)
                    var tz = fz - Float64(iz)
                    var omx = Float64(1.0) - tx
                    var omy = Float64(1.0) - ty
                    var omz = Float64(1.0) - tz

                    var b00 = iz * plane_ext + iy * ni_ext + ix
                    var b01 = b00 + ni_ext
                    var b10 = b00 + plane_ext
                    var b11 = b10 + ni_ext

                    var w000 = omz * omy * omx
                    var w001 = omz * omy * tx
                    var w010 = omz * ty * omx
                    var w011 = omz * ty * tx
                    var w100 = tz * omy * omx
                    var w101 = tz * omy * tx
                    var w110 = tz * ty * omx
                    var w111 = tz * ty * tx

                    var ud = (
                        w000 * u_dep[b00] + w001 * u_dep[b00 + 1]
                        + w010 * u_dep[b01] + w011 * u_dep[b01 + 1]
                        + w100 * u_dep[b10] + w101 * u_dep[b10 + 1]
                        + w110 * u_dep[b11] + w111 * u_dep[b11 + 1]
                    )
                    var vd = (
                        w000 * v_dep[b00] + w001 * v_dep[b00 + 1]
                        + w010 * v_dep[b01] + w011 * v_dep[b01 + 1]
                        + w100 * v_dep[b10] + w101 * v_dep[b10 + 1]
                        + w110 * v_dep[b11] + w111 * v_dep[b11 + 1]
                    )
                    var wd = (
                        w000 * w_dep[b00] + w001 * w_dep[b00 + 1]
                        + w010 * w_dep[b01] + w011 * w_dep[b01 + 1]
                        + w100 * w_dep[b10] + w101 * w_dep[b10 + 1]
                        + w110 * w_dep[b11] + w111 * w_dep[b11 + 1]
                    )

                    fx = min(max(x_arr_idx - (dt_d * ud + dt_a * ua) * inv_dx, x_lo), x_hi)
                    fy = min(max(y_arr_idx - (dt_d * vd + dt_a * va) * inv_dy, y_lo), y_hi)

                    var z_pos = min(max(zk - dtz_d * wd - dtz_a * wa, z_min), z_max)
                    var b_idx = Int((z_pos - z0) * ovdz_bin)
                    b_idx = min(max(b_idx, 0), n_bins - 1)
                    var kk = Int(vsearch[b_idx])
                    if kk < max_iz and (sig * z_pos > sig * z_lev[kk + 1]):
                        kk += 1
                    if kk > 0 and (sig * z_pos < sig * z_lev[kk]):
                        kk -= 1
                    kk = min(max(kk, 0), max_iz)
                    fz = Float64(kk) + (z_pos - z_lev[kk]) / (z_lev[kk + 1] - z_lev[kk])

                px[pos_idx] = fx
                py[pos_idx] = fy
                pz[pos_idx] = fz

    parallelize(slice_work, nworkers)
    return PythonObject(None)


def py_adz_interp_traj_uv(
    px_u_arr: PythonObject,
    py_u_arr: PythonObject,
    pz_u_arr: PythonObject,
    px_v_arr: PythonObject,
    py_v_arr: PythonObject,
    pz_v_arr: PythonObject,
    px_m_ext_arr: PythonObject,
    py_m_ext_arr: PythonObject,
    pz_m_ext_arr: PythonObject,
    meta: PythonObject,
) raises -> PythonObject:
    """Staggered 4-point centered cubic interpolation of mass trajectories to U and V.

    Mirrors adz_interp_traj.F90 (aa = -1/16, bb = +9/16, -0.5 stagger offset).
    px_m_ext, py_m_ext, pz_m_ext have 2-cell halo in x and y: (nk, nj + 4, ni + 4).
    meta = (nk, nj, ni, x_lo, x_hi, y_lo, y_hi)
    """
    var nk = Int(py=meta[0])
    var nj = Int(py=meta[1])
    var ni = Int(py=meta[2])
    var x_lo = Float64(py=meta[3])
    var x_hi = Float64(py=meta[4])
    var y_lo = Float64(py=meta[5])
    var y_hi = Float64(py=meta[6])
    var z_hi = Float64(nk - 1)

    var pxu_o = _flat_numpy(px_u_arr)
    var pyu_o = _flat_numpy(py_u_arr)
    var pzu_o = _flat_numpy(pz_u_arr)
    var pxv_o = _flat_numpy(px_v_arr)
    var pyv_o = _flat_numpy(py_v_arr)
    var pzv_o = _flat_numpy(pz_v_arr)
    var pxm_o = _flat_numpy(px_m_ext_arr)
    var pym_o = _flat_numpy(py_m_ext_arr)
    var pzm_o = _flat_numpy(pz_m_ext_arr)

    var px_u = from_numpy_array[DType.float64](pxu_o)
    var py_u = from_numpy_array[DType.float64](pyu_o)
    var pz_u = from_numpy_array[DType.float64](pzu_o)
    var px_v = from_numpy_array[DType.float64](pxv_o)
    var py_v = from_numpy_array[DType.float64](pyv_o)
    var pz_v = from_numpy_array[DType.float64](pzv_o)
    var px_m = from_numpy_array[DType.float64](pxm_o)
    var py_m = from_numpy_array[DType.float64](pym_o)
    var pz_m = from_numpy_array[DType.float64](pzm_o)

    var aa = Float64(-0.0625)
    var bb = Float64(0.5625)
    var ni_e = ni + 4
    var nj_e = nj + 4
    var total = nk * nj
    var nworkers = min(_effective_workers(), max(1, total))

    def slice_work(wid: Int) {
        imm px_u, imm py_u, imm pz_u, imm px_v, imm py_v, imm pz_v,
        imm px_m, imm py_m, imm pz_m,
        imm nk, imm nj, imm ni, imm ni_e, imm nj_e,
        imm x_lo, imm x_hi, imm y_lo, imm y_hi, imm z_hi,
        imm aa, imm bb, imm total, imm nworkers
    }:
        var chunk = (total + nworkers - 1) // nworkers
        var start = wid * chunk
        var end = min(start + chunk, total)
        var plane_e = nj_e * ni_e
        for idx in range(start, end):
            var k = idx // nj
            var j = idx - k * nj
            var dst_base = idx * ni
            var je = j + 2
            var row_m = k * plane_e + je * ni_e
            for i in range(ni):
                var ie = i + 2
                var c = row_m + ie
                var pos = dst_base + i

                # U-grid stagger (+1/2 in x -> subtract 0.5)
                var xu = aa * (px_m[c - 1] + px_m[c + 2]) + bb * (px_m[c] + px_m[c + 1]) - Float64(0.5)
                var yu = aa * (py_m[c - 1] + py_m[c + 2]) + bb * (py_m[c] + py_m[c + 1])
                var zu = aa * (pz_m[c - 1] + pz_m[c + 2]) + bb * (pz_m[c] + pz_m[c + 1])
                px_u[pos] = min(max(xu, x_lo), x_hi)
                py_u[pos] = min(max(yu, y_lo), y_hi)
                pz_u[pos] = min(max(zu, Float64(0.0)), z_hi)

                # V-grid stagger (+1/2 in y -> subtract 0.5)
                var cm1 = c - ni_e
                var cp1 = c + ni_e
                var cp2 = c + 2 * ni_e
                var xv = aa * (px_m[cm1] + px_m[cp2]) + bb * (px_m[c] + px_m[cp1])
                var yv = aa * (py_m[cm1] + py_m[cp2]) + bb * (py_m[c] + py_m[cp1]) - Float64(0.5)
                var zv = aa * (pz_m[cm1] + pz_m[cp2]) + bb * (pz_m[c] + pz_m[cp1])
                px_v[pos] = min(max(xv, x_lo), x_hi)
                py_v[pos] = min(max(yv, y_lo), y_hi)
                pz_v[pos] = min(max(zv, Float64(0.0)), z_hi)

    parallelize(slice_work, nworkers)
    return PythonObject(None)
