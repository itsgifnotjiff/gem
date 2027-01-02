# ===----------------------------------------------------------------------=== #
# Stage 3 MAX 26.7 / Mojo 1.2 GPU Kernels
#
# First 4 high-impact GPU kernels matching the exact CPU contracts in float64:
#   1. gpu_diag_fip_fislp         (2-D (i, j) grid, register-resident k recurrence)
#   2. gpu_tricubic_batched_3d    (3-D (i, j, k) grid, batched over tracers)
#   3. gpu_matvec_p_periodic      (3-D (i, j, k) grid, 7-pt horizontal + dense L_z)
#   4. gpu_matvec_hlt_15pt_periodic (3-D (i, j, k) grid, 15-pt FISL-H stencil)
# ===----------------------------------------------------------------------=== #

from max.gpu import block_dim, block_idx, thread_idx
from max.gpu.host import DeviceContext
from std.collections import Array
from std.math import exp, floor, max, min
from std.python import PythonObject
from std.python.numpy import from_numpy_array
from std.sys.info import has_accelerator

from gem_mojo_kernels.common import RGASD, _flat_numpy, _idx3


@always_inline
def _wrap(i: Int, n: Int) -> Int:
    var r = i % n
    if r < 0:
        r = r + n
    return r


@always_inline
def _lagrange4_uniform_dev(t: Float64) -> Array[Float64, 4]:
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
def _lagrange4_nonuniform_dev(
    z: Float64, z0: Float64, z1: Float64, z2: Float64, z3: Float64
) -> Array[Float64, 4]:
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


# --------------------------------------------------------------------------- #
# 1. GPU diag_fip_fislp: 2-D (i, j) grid, register-resident upward k loop
# --------------------------------------------------------------------------- #
def _diag_fip_gpu_kernel(
    fip: Pointer[Float64, MutAnyOrigin],
    s: Pointer[Float64, MutAnyOrigin],
    sl: Pointer[Float64, MutAnyOrigin],
    t: Pointer[Float64, MutAnyOrigin],
    q: Pointer[Float64, MutAnyOrigin],
    fis0: Pointer[Float64, MutAnyOrigin],
    dz_t: Pointer[Float64, MutAnyOrigin],
    dbdz_t: Pointer[Float64, MutAnyOrigin],
    dcdz_t: Pointer[Float64, MutAnyOrigin],
    wpstar: Pointer[Float64, MutAnyOrigin],
    wmstar: Pointer[Float64, MutAnyOrigin],
    wp_t: Pointer[Float64, MutAnyOrigin],
    wm_t: Pointer[Float64, MutAnyOrigin],
    onezero: Pointer[Float64, MutAnyOrigin],
    nk64: Int64,
    nj64: Int64,
    ni64: Int64,
    tstr: Float64,
    hydrostatic_int64: Int64,
):
    var nk = Int(nk64)
    var nj = Int(nj64)
    var ni = Int(ni64)
    var hydrostatic_int = Int(hydrostatic_int64)
    var i = Int(block_idx.x * block_dim.x + thread_idx.x)
    var j = Int(block_idx.y * block_dim.y + thread_idx.y)
    if i >= ni or j >= nj:
        return

    var plane = nj * ni
    var row_off = j * ni + i
    var acc = fis0[unsafe_offset=row_off]
    fip[unsafe_offset=nk * plane + row_off] = acc

    var s_val = s[unsafe_offset=row_off]
    var sl_val = sl[unsafe_offset=row_off]
    var hydrostatic = hydrostatic_int != 0

    for k_rev in range(nk):
        var k = nk - 1 - k_rev
        var km = k - 1 if k > 0 else 0
        var w1 = RGASD * dz_t[unsafe_offset=k]
        var metric = (
            Float64(1.0)
            + dbdz_t[unsafe_offset=k] * s_val
            + dcdz_t[unsafe_offset=k] * sl_val
        )
        var k_idx = k * plane + row_off
        if hydrostatic:
            acc = acc + w1 * (t[unsafe_offset=k_idx] * metric - tstr)
        else:
            var kp1_idx = (k + 1) * plane + row_off
            var km_idx = km * plane + row_off
            var qk = q[unsafe_offset=k_idx]
            var qkp1 = q[unsafe_offset=kp1_idx]
            var qkm = q[unsafe_offset=km_idx]
            var qbar = (
                wpstar[unsafe_offset=k] * qkp1
                + wmstar[unsafe_offset=k] * Float64(0.5) * (qk + qkm)
            )
            qbar = (
                wp_t[unsafe_offset=k] * qbar
                + (wm_t[unsafe_offset=k] * onezero[unsafe_offset=k]) * qk
            )
            acc = acc + w1 * (t[unsafe_offset=k_idx] * exp(-qbar) * metric - tstr)
        fip[unsafe_offset=k_idx] = acc


# --------------------------------------------------------------------------- #
# 2. GPU tricubic_batched_3d: 3-D (i, j, k) grid, batched across n_fields
# --------------------------------------------------------------------------- #
def _tricubic_batched_gpu_kernel(
    dst: Pointer[Float64, MutAnyOrigin],
    src: Pointer[Float64, MutAnyOrigin],
    px: Pointer[Float64, MutAnyOrigin],
    py: Pointer[Float64, MutAnyOrigin],
    pz: Pointer[Float64, MutAnyOrigin],
    z_lev: Pointer[Float64, MutAnyOrigin],
    n_fields64: Int64,
    nk64: Int64,
    nj64: Int64,
    ni64: Int64,
    nj_ext64: Int64,
    ni_ext64: Int64,
):
    var n_fields = Int(n_fields64)
    var nk = Int(nk64)
    var nj = Int(nj64)
    var ni = Int(ni64)
    var nj_ext = Int(nj_ext64)
    var ni_ext = Int(ni_ext64)
    var i = Int(block_idx.x * block_dim.x + thread_idx.x)
    var j = Int(block_idx.y * block_dim.y + thread_idx.y)
    var k = Int(block_idx.z * block_dim.z + thread_idx.z)
    if i >= ni or j >= nj or k >= nk:
        return

    var plane_ext = nj_ext * ni_ext
    var vol_ext = nk * plane_ext
    var vol_dst = nk * nj * ni
    var pos_idx = _idx3(k, j, i, nj, ni)

    var fx = px[unsafe_offset=pos_idx]
    var fy = py[unsafe_offset=pos_idx]
    var fz = pz[unsafe_offset=pos_idx]

    var ix = min(max(Int(floor(fx)), 1), ni_ext - 3)
    var iy = min(max(Int(floor(fy)), 1), nj_ext - 3)
    var iz = min(max(Int(floor(fz)), 0), nk - 2)

    var wx = _lagrange4_uniform_dev(fx - Float64(ix))
    var wy = _lagrange4_uniform_dev(fy - Float64(iy))

    var z_cubic = (iz >= 1) and (iz <= nk - 3)
    var wz = Array[Float64, 4](fill=Float64(0.0))
    var tz = fz - Float64(iz)
    if z_cubic:
        var z_phys = z_lev[unsafe_offset=iz] + tz * (
            z_lev[unsafe_offset=iz + 1] - z_lev[unsafe_offset=iz]
        )
        wz = _lagrange4_nonuniform_dev(
            z_phys,
            z_lev[unsafe_offset=iz - 1],
            z_lev[unsafe_offset=iz],
            z_lev[unsafe_offset=iz + 1],
            z_lev[unsafe_offset=iz + 2],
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
                        wx[0] * src[unsafe_offset=row_off]
                        + wx[1] * src[unsafe_offset=row_off + 1]
                        + wx[2] * src[unsafe_offset=row_off + 2]
                        + wx[3] * src[unsafe_offset=row_off + 3]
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
                        wx[0] * src[unsafe_offset=row_off]
                        + wx[1] * src[unsafe_offset=row_off + 1]
                        + wx[2] * src[unsafe_offset=row_off + 2]
                        + wx[3] * src[unsafe_offset=row_off + 3]
                    )
                    plane_val += wy[ky] * row_val
                acc += wz[kz + 1] * plane_val
        dst[unsafe_offset=m * vol_dst + pos_idx] = acc


# --------------------------------------------------------------------------- #
# 3. GPU matvec_p_periodic: 3-D (i, j, k) grid, 7-pt horizontal + dense L_z
# --------------------------------------------------------------------------- #
def _matvec_p_gpu_kernel(
    ap: Pointer[Float64, MutAnyOrigin],
    p: Pointer[Float64, MutAnyOrigin],
    lz: Pointer[Float64, MutAnyOrigin],
    nk64: Int64,
    nj64: Int64,
    ni64: Int64,
    idx2: Float64,
    idy2: Float64,
):
    var nk = Int(nk64)
    var nj = Int(nj64)
    var ni = Int(ni64)
    var i = Int(block_idx.x * block_dim.x + thread_idx.x)
    var j = Int(block_idx.y * block_dim.y + thread_idx.y)
    var k = Int(block_idx.z * block_dim.z + thread_idx.z)
    if i >= ni or j >= nj or k >= nk:
        return

    var im = ni - 1 if i == 0 else i - 1
    var ip = 0 if i == ni - 1 else i + 1
    var jm = nj - 1 if j == 0 else j - 1
    var jp = 0 if j == nj - 1 else j + 1

    var base = _idx3(k, j, i, nj, ni)
    var pc = p[unsafe_offset=base]
    var lap_x = (
        p[unsafe_offset=_idx3(k, j, ip, nj, ni)]
        - Float64(2.0) * pc
        + p[unsafe_offset=_idx3(k, j, im, nj, ni)]
    ) * idx2
    var lap_y = (
        p[unsafe_offset=_idx3(k, jp, i, nj, ni)]
        - Float64(2.0) * pc
        + p[unsafe_offset=_idx3(k, jm, i, nj, ni)]
    ) * idy2

    var lz_p = Float64(0.0)
    var lz_row = k * nk
    for m in range(nk):
        lz_p += lz[unsafe_offset=lz_row + m] * p[unsafe_offset=_idx3(m, j, i, nj, ni)]

    ap[unsafe_offset=base] = lap_x + lap_y + lz_p


# --------------------------------------------------------------------------- #
# 4. GPU matvec_hlt_15pt_periodic: 3-D (i, j, k) grid, 15-pt FISL-H stencil
# --------------------------------------------------------------------------- #
def _matvec_hlt_15pt_gpu_kernel(
    prod: Pointer[Float64, MutAnyOrigin],
    vec: Pointer[Float64, MutAnyOrigin],
    stencil: Pointer[Float64, MutAnyOrigin],
    nk64: Int64,
    nj64: Int64,
    ni64: Int64,
):
    var nk = Int(nk64)
    var nj = Int(nj64)
    var ni = Int(ni64)
    var i = Int(block_idx.x * block_dim.x + thread_idx.x)
    var j = Int(block_idx.y * block_dim.y + thread_idx.y)
    var k = Int(block_idx.z * block_dim.z + thread_idx.z)
    if i >= ni or j >= nj or k >= nk:
        return

    var km = k - 1 if k > 0 else 0
    var kp = k + 1 if k < nk - 1 else nk - 1
    var jm = _wrap(j - 1, nj)
    var jp = _wrap(j + 1, nj)
    var im = _wrap(i - 1, ni)
    var ip = _wrap(i + 1, ni)

    var base = _idx3(k, j, i, nj, ni)
    var s0 = base * 15
    var acc = Float64(0.0)
    acc += stencil[unsafe_offset=s0 + 0] * vec[unsafe_offset=_idx3(k, j, i, nj, ni)]
    acc += stencil[unsafe_offset=s0 + 1] * vec[unsafe_offset=_idx3(k, j, im, nj, ni)]
    acc += stencil[unsafe_offset=s0 + 2] * vec[unsafe_offset=_idx3(k, j, ip, nj, ni)]
    acc += stencil[unsafe_offset=s0 + 3] * vec[unsafe_offset=_idx3(km, j, i, nj, ni)]
    acc += stencil[unsafe_offset=s0 + 4] * vec[unsafe_offset=_idx3(kp, j, i, nj, ni)]
    acc += stencil[unsafe_offset=s0 + 5] * vec[unsafe_offset=_idx3(km, j, im, nj, ni)]
    acc += stencil[unsafe_offset=s0 + 6] * vec[unsafe_offset=_idx3(kp, j, im, nj, ni)]
    acc += stencil[unsafe_offset=s0 + 7] * vec[unsafe_offset=_idx3(km, j, ip, nj, ni)]
    acc += stencil[unsafe_offset=s0 + 8] * vec[unsafe_offset=_idx3(kp, j, ip, nj, ni)]
    acc += stencil[unsafe_offset=s0 + 9] * vec[unsafe_offset=_idx3(k, jm, i, nj, ni)]
    acc += stencil[unsafe_offset=s0 + 10] * vec[unsafe_offset=_idx3(k, jp, i, nj, ni)]
    acc += stencil[unsafe_offset=s0 + 11] * vec[unsafe_offset=_idx3(km, jm, i, nj, ni)]
    acc += stencil[unsafe_offset=s0 + 12] * vec[unsafe_offset=_idx3(kp, jm, i, nj, ni)]
    acc += stencil[unsafe_offset=s0 + 13] * vec[unsafe_offset=_idx3(km, jp, i, nj, ni)]
    acc += stencil[unsafe_offset=s0 + 14] * vec[unsafe_offset=_idx3(kp, jp, i, nj, ni)]
    prod[unsafe_offset=base] = acc


# --------------------------------------------------------------------------- #
# Python entry points
# --------------------------------------------------------------------------- #
def py_gpu_available() raises -> PythonObject:
    """Return True if a compatible GPU accelerator can be initialized via DeviceContext."""
    if not has_accelerator():
        return PythonObject(False)
    try:
        var ctx = DeviceContext()
        ctx.synchronize()
        return PythonObject(True)
    except:
        return PythonObject(False)


def py_gpu_diag_fip_fislp(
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
    var nk = Int(py=meta[0])
    var nj = Int(py=meta[1])
    var ni = Int(py=meta[2])
    var tstr = Float64(py=meta[3])
    var hydro_int = Int(py=meta[4])

    var fip_o = _flat_numpy(fip_arr)
    var s_o = _flat_numpy(s_arr)
    var sl_o = _flat_numpy(sl_arr)
    var t_o = _flat_numpy(t_arr)
    var q_o = _flat_numpy(q_arr)
    var fis0_o = _flat_numpy(fis0_arr)
    var dzt_o = _flat_numpy(dz_t_arr)
    var db_o = _flat_numpy(dbdz_t_arr)
    var dc_o = _flat_numpy(dcdz_t_arr)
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
    var dbdz_t = from_numpy_array[DType.float64](db_o)
    var dcdz_t = from_numpy_array[DType.float64](dc_o)
    var wpstar = from_numpy_array[DType.float64](wps_o)
    var wmstar = from_numpy_array[DType.float64](wms_o)
    var wp_t = from_numpy_array[DType.float64](wpt_o)
    var wm_t = from_numpy_array[DType.float64](wmt_o)
    var onezero = from_numpy_array[DType.float64](oz_o)

    var ctx = DeviceContext()
    var d_fip = ctx.enqueue_create_buffer[DType.float64](len(fip))
    var d_s = ctx.enqueue_create_buffer[DType.float64](len(s))
    var d_sl = ctx.enqueue_create_buffer[DType.float64](len(sl))
    var d_t = ctx.enqueue_create_buffer[DType.float64](len(t))
    var d_q = ctx.enqueue_create_buffer[DType.float64](len(q))
    var d_fis0 = ctx.enqueue_create_buffer[DType.float64](len(fis0))
    var d_dzt = ctx.enqueue_create_buffer[DType.float64](len(dz_t))
    var d_db = ctx.enqueue_create_buffer[DType.float64](len(dbdz_t))
    var d_dc = ctx.enqueue_create_buffer[DType.float64](len(dcdz_t))
    var d_wps = ctx.enqueue_create_buffer[DType.float64](len(wpstar))
    var d_wms = ctx.enqueue_create_buffer[DType.float64](len(wmstar))
    var d_wpt = ctx.enqueue_create_buffer[DType.float64](len(wp_t))
    var d_wmt = ctx.enqueue_create_buffer[DType.float64](len(wm_t))
    var d_oz = ctx.enqueue_create_buffer[DType.float64](len(onezero))

    ctx.enqueue_copy(d_s, s.unsafe_ptr())
    ctx.enqueue_copy(d_sl, sl.unsafe_ptr())
    ctx.enqueue_copy(d_t, t.unsafe_ptr())
    ctx.enqueue_copy(d_q, q.unsafe_ptr())
    ctx.enqueue_copy(d_fis0, fis0.unsafe_ptr())
    ctx.enqueue_copy(d_dzt, dz_t.unsafe_ptr())
    ctx.enqueue_copy(d_db, dbdz_t.unsafe_ptr())
    ctx.enqueue_copy(d_dc, dcdz_t.unsafe_ptr())
    ctx.enqueue_copy(d_wps, wpstar.unsafe_ptr())
    ctx.enqueue_copy(d_wms, wmstar.unsafe_ptr())
    ctx.enqueue_copy(d_wpt, wp_t.unsafe_ptr())
    ctx.enqueue_copy(d_wmt, wm_t.unsafe_ptr())
    ctx.enqueue_copy(d_oz, onezero.unsafe_ptr())

    ctx.enqueue_function[_diag_fip_gpu_kernel](
        d_fip, d_s, d_sl, d_t, d_q, d_fis0,
        d_dzt, d_db, d_dc, d_wps, d_wms, d_wpt, d_wmt, d_oz,
        Int64(nk), Int64(nj), Int64(ni), tstr, Int64(hydro_int),
        grid_dim=((ni + 31) // 32, (nj + 7) // 8, 1),
        block_dim=(32, 8, 1),
    )
    ctx.enqueue_copy(fip.unsafe_ptr(), d_fip)
    ctx.synchronize()
    return PythonObject(None)


def py_gpu_tricubic_batched_3d(
    out_arr: PythonObject,
    src_arr: PythonObject,
    px_arr: PythonObject,
    py_arr: PythonObject,
    pz_arr: PythonObject,
    z_levels_arr: PythonObject,
    meta: PythonObject,
) raises -> PythonObject:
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

    var ctx = DeviceContext()
    var d_out = ctx.enqueue_create_buffer[DType.float64](len(out))
    var d_src = ctx.enqueue_create_buffer[DType.float64](len(src))
    var d_px = ctx.enqueue_create_buffer[DType.float64](len(px))
    var d_py = ctx.enqueue_create_buffer[DType.float64](len(py))
    var d_pz = ctx.enqueue_create_buffer[DType.float64](len(pz))
    var d_zl = ctx.enqueue_create_buffer[DType.float64](len(z_lev))

    ctx.enqueue_copy(d_src, src.unsafe_ptr())
    ctx.enqueue_copy(d_px, px.unsafe_ptr())
    ctx.enqueue_copy(d_py, py.unsafe_ptr())
    ctx.enqueue_copy(d_pz, pz.unsafe_ptr())
    ctx.enqueue_copy(d_zl, z_lev.unsafe_ptr())

    ctx.enqueue_function[_tricubic_batched_gpu_kernel](
        d_out, d_src, d_px, d_py, d_pz, d_zl,
        Int64(n_fields), Int64(nk), Int64(nj), Int64(ni), Int64(nj_ext), Int64(ni_ext),
        grid_dim=((ni + 31) // 32, (nj + 3) // 4, nk),
        block_dim=(32, 4, 1),
    )
    ctx.enqueue_copy(out.unsafe_ptr(), d_out)
    ctx.synchronize()
    return PythonObject(None)


def py_gpu_matvec_p_periodic(
    ap_arr: PythonObject,
    p_arr: PythonObject,
    lz_arr: PythonObject,
    meta: PythonObject,
) raises -> PythonObject:
    var nk = Int(py=meta[0])
    var nj = Int(py=meta[1])
    var ni = Int(py=meta[2])
    var inv_dx = Float64(py=meta[3])
    var inv_dy = Float64(py=meta[4])

    var ap_o = _flat_numpy(ap_arr)
    var p_o = _flat_numpy(p_arr)
    var lz_o = _flat_numpy(lz_arr)

    var ap = from_numpy_array[DType.float64](ap_o)
    var p = from_numpy_array[DType.float64](p_o)
    var lz = from_numpy_array[DType.float64](lz_o)

    var ctx = DeviceContext()
    var d_ap = ctx.enqueue_create_buffer[DType.float64](len(ap))
    var d_p = ctx.enqueue_create_buffer[DType.float64](len(p))
    var d_lz = ctx.enqueue_create_buffer[DType.float64](len(lz))

    ctx.enqueue_copy(d_p, p.unsafe_ptr())
    ctx.enqueue_copy(d_lz, lz.unsafe_ptr())

    ctx.enqueue_function[_matvec_p_gpu_kernel](
        d_ap, d_p, d_lz, Int64(nk), Int64(nj), Int64(ni), inv_dx * inv_dx, inv_dy * inv_dy,
        grid_dim=((ni + 31) // 32, (nj + 3) // 4, nk),
        block_dim=(32, 4, 1),
    )
    ctx.enqueue_copy(ap.unsafe_ptr(), d_ap)
    ctx.synchronize()
    return PythonObject(None)


def py_gpu_matvec_hlt_15pt_periodic(
    prod_arr: PythonObject,
    vec_arr: PythonObject,
    stencil_arr: PythonObject,
    meta: PythonObject,
) raises -> PythonObject:
    var nk = Int(py=meta[0])
    var nj = Int(py=meta[1])
    var ni = Int(py=meta[2])

    var prod_o = _flat_numpy(prod_arr)
    var vec_o = _flat_numpy(vec_arr)
    var st_o = _flat_numpy(stencil_arr)

    var prod = from_numpy_array[DType.float64](prod_o)
    var vec = from_numpy_array[DType.float64](vec_o)
    var stencil = from_numpy_array[DType.float64](st_o)

    var ctx = DeviceContext()
    var d_prod = ctx.enqueue_create_buffer[DType.float64](len(prod))
    var d_vec = ctx.enqueue_create_buffer[DType.float64](len(vec))
    var d_st = ctx.enqueue_create_buffer[DType.float64](len(stencil))

    ctx.enqueue_copy(d_vec, vec.unsafe_ptr())
    ctx.enqueue_copy(d_st, stencil.unsafe_ptr())

    ctx.enqueue_function[_matvec_hlt_15pt_gpu_kernel](
        d_prod, d_vec, d_st, Int64(nk), Int64(nj), Int64(ni),
        grid_dim=((ni + 31) // 32, (nj + 3) // 4, nk),
        block_dim=(32, 4, 1),
    )
    ctx.enqueue_copy(prod.unsafe_ptr(), d_prod)
    ctx.synchronize()
    return PythonObject(None)
