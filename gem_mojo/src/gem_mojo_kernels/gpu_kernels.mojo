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
from std.math import exp, floor, log, max, min
from std.python import PythonObject
from std.python.numpy import from_numpy_array
from std.sys.info import has_accelerator

from gem_mojo_kernels.common import CAPPA, GRAV, RGASD, _flat_numpy, _idx3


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
        var lkm = lz[unsafe_offset=lz_row + m]
        if lkm != Float64(0.0):
            lz_p += lkm * p[unsafe_offset=_idx3(m, j, i, nj, ni)]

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

    var n_repeats = 1
    try:
        n_repeats = max(1, Int(py=meta[6]))
    except:
        pass

    for _rep in range(n_repeats):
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
    var n_repeats = 1
    try:
        n_repeats = max(1, Int(py=meta[5]))
    except:
        pass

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

    for _rep in range(n_repeats):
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
    var n_repeats = 1
    try:
        n_repeats = max(1, Int(py=meta[3]))
    except:
        pass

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

    for _rep in range(n_repeats):
        ctx.enqueue_function[_matvec_hlt_15pt_gpu_kernel](
            d_prod, d_vec, d_st, Int64(nk), Int64(nj), Int64(ni),
            grid_dim=((ni + 31) // 32, (nj + 3) // 4, nk),
            block_dim=(32, 4, 1),
        )
    ctx.enqueue_copy(prod.unsafe_ptr(), d_prod)
    ctx.synchronize()
    return PythonObject(None)


# --------------------------------------------------------------------------- #
# 5. GPU diag_mu_fislp: 3-D (i, j, k) grid
# --------------------------------------------------------------------------- #
def _diag_mu_gpu_kernel(
    mu: Pointer[Float64, MutAnyOrigin],
    q: Pointer[Float64, MutAnyOrigin],
    s: Pointer[Float64, MutAnyOrigin],
    sl: Pointer[Float64, MutAnyOrigin],
    idz_t: Pointer[Float64, MutAnyOrigin],
    dbdz_t: Pointer[Float64, MutAnyOrigin],
    dcdz_t: Pointer[Float64, MutAnyOrigin],
    wpstar: Pointer[Float64, MutAnyOrigin],
    wmstar: Pointer[Float64, MutAnyOrigin],
    wp_t: Pointer[Float64, MutAnyOrigin],
    wm_t: Pointer[Float64, MutAnyOrigin],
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
    var plane = nj * ni
    var row_off = j * ni + i
    var k_idx = k * plane + row_off
    var kp1_idx = (k + 1) * plane + row_off
    var km_idx = km * plane + row_off

    var w1 = (
        Float64(1.0)
        + dbdz_t[unsafe_offset=k] * s[unsafe_offset=row_off]
        + dcdz_t[unsafe_offset=k] * sl[unsafe_offset=row_off]
    )
    var qk = q[unsafe_offset=k_idx]
    var qkp1 = q[unsafe_offset=kp1_idx]
    var qkm = q[unsafe_offset=km_idx]
    var dqdz = idz_t[unsafe_offset=k] * (qkp1 - qk) / w1
    var qbar = (
        wpstar[unsafe_offset=k] * qkp1
        + wmstar[unsafe_offset=k] * Float64(0.5) * (qk + qkm)
    )
    qbar = wp_t[unsafe_offset=k] * qbar + wm_t[unsafe_offset=k] * qk
    mu[unsafe_offset=k_idx] = exp(qbar) * (dqdz + Float64(1.0)) - Float64(1.0)


def py_gpu_diag_mu_fislp(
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
    var nk = Int(py=meta[0])
    var nj = Int(py=meta[1])
    var ni = Int(py=meta[2])
    var n_repeats = 1
    try:
        n_repeats = max(1, Int(py=meta[3]))
    except:
        pass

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

    var ctx = DeviceContext()
    var d_mu = ctx.enqueue_create_buffer[DType.float64](len(mu))
    var d_q = ctx.enqueue_create_buffer[DType.float64](len(q))
    var d_s = ctx.enqueue_create_buffer[DType.float64](len(s))
    var d_sl = ctx.enqueue_create_buffer[DType.float64](len(sl))
    var d_idz = ctx.enqueue_create_buffer[DType.float64](len(idz_t))
    var d_db = ctx.enqueue_create_buffer[DType.float64](len(dbdz_t))
    var d_dc = ctx.enqueue_create_buffer[DType.float64](len(dcdz_t))
    var d_wps = ctx.enqueue_create_buffer[DType.float64](len(wpstar))
    var d_wms = ctx.enqueue_create_buffer[DType.float64](len(wmstar))
    var d_wpt = ctx.enqueue_create_buffer[DType.float64](len(wp_t))
    var d_wmt = ctx.enqueue_create_buffer[DType.float64](len(wm_t))

    ctx.enqueue_copy(d_q, q.unsafe_ptr())
    ctx.enqueue_copy(d_s, s.unsafe_ptr())
    ctx.enqueue_copy(d_sl, sl.unsafe_ptr())
    ctx.enqueue_copy(d_idz, idz_t.unsafe_ptr())
    ctx.enqueue_copy(d_db, dbdz_t.unsafe_ptr())
    ctx.enqueue_copy(d_dc, dcdz_t.unsafe_ptr())
    ctx.enqueue_copy(d_wps, wpstar.unsafe_ptr())
    ctx.enqueue_copy(d_wms, wmstar.unsafe_ptr())
    ctx.enqueue_copy(d_wpt, wp_t.unsafe_ptr())
    ctx.enqueue_copy(d_wmt, wm_t.unsafe_ptr())

    for _rep in range(n_repeats):
        ctx.enqueue_function[_diag_mu_gpu_kernel](
            d_mu, d_q, d_s, d_sl, d_idz, d_db, d_dc, d_wps, d_wms, d_wpt, d_wmt,
            Int64(nk), Int64(nj), Int64(ni),
            grid_dim=((ni + 31) // 32, (nj + 3) // 4, nk),
            block_dim=(32, 4, 1),
        )
    ctx.enqueue_copy(mu.unsafe_ptr(), d_mu)
    ctx.synchronize()
    return PythonObject(None)


# --------------------------------------------------------------------------- #
# 6. GPU hzd_del2n_periodic: device-resident multi-step horizontal diffusion
# --------------------------------------------------------------------------- #
def _hzd_copy_or_diff_gpu_kernel(
    field: Pointer[Float64, MutAnyOrigin],
    temp: Pointer[Float64, MutAnyOrigin],
    npts64: Int64,
    is_copy64: Int64,
):
    var idx = Int(block_idx.x * block_dim.x + thread_idx.x)
    if idx >= Int(npts64):
        return
    if Int(is_copy64) != 0:
        field[unsafe_offset=idx] = temp[unsafe_offset=idx]
    else:
        temp[unsafe_offset=idx] = field[unsafe_offset=idx] - temp[unsafe_offset=idx]


def _hzd_del2_gpu_kernel(
    lap: Pointer[Float64, MutAnyOrigin],
    src: Pointer[Float64, MutAnyOrigin],
    geom: Pointer[Float64, MutAnyOrigin],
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

    var im1 = ni - 1 if i == 0 else i - 1
    var ip1 = 0 if i == ni - 1 else i + 1
    var jm1 = nj - 1 if j == 0 else j - 1
    var jp1 = 0 if j == nj - 1 else j + 1
    var g0 = j * 5
    var p = _idx3(k, j, i, nj, ni)
    lap[unsafe_offset=p] = (
        geom[unsafe_offset=g0] * src[unsafe_offset=p]
        + geom[unsafe_offset=g0 + 1] * src[unsafe_offset=_idx3(k, j, im1, nj, ni)]
        + geom[unsafe_offset=g0 + 2] * src[unsafe_offset=_idx3(k, j, ip1, nj, ni)]
        + geom[unsafe_offset=g0 + 3] * src[unsafe_offset=_idx3(k, jm1, i, nj, ni)]
        + geom[unsafe_offset=g0 + 4] * src[unsafe_offset=_idx3(k, jp1, i, nj, ni)]
    )


def _hzd_apply_gpu_kernel(
    field: Pointer[Float64, MutAnyOrigin],
    temp: Pointer[Float64, MutAnyOrigin],
    lap: Pointer[Float64, MutAnyOrigin],
    coef: Pointer[Float64, MutAnyOrigin],
    nk64: Int64,
    nj64: Int64,
    ni64: Int64,
    is_last64: Int64,
):
    var nk = Int(nk64)
    var nj = Int(nj64)
    var ni = Int(ni64)
    var i = Int(block_idx.x * block_dim.x + thread_idx.x)
    var j = Int(block_idx.y * block_dim.y + thread_idx.y)
    var k = Int(block_idx.z * block_dim.z + thread_idx.z)
    if i >= ni or j >= nj or k >= nk:
        return

    var p = _idx3(k, j, i, nj, ni)
    var v = field[unsafe_offset=p] + coef[unsafe_offset=k] * lap[unsafe_offset=p]
    if Int(is_last64) != 0:
        field[unsafe_offset=p] = v
        temp[unsafe_offset=p] = v
    else:
        temp[unsafe_offset=p] = v


def py_gpu_hzd_del2n_periodic(
    field_arr: PythonObject,
    temp_arr: PythonObject,
    geom_arr: PythonObject,
    coef_arr: PythonObject,
    meta: PythonObject,
) raises -> PythonObject:
    var nk = Int(py=meta[0])
    var nj = Int(py=meta[1])
    var ni = Int(py=meta[2])
    var dpwr = Int(py=meta[3])
    var niter = Int(py=meta[4])
    if niter <= 0 or dpwr <= 0:
        return PythonObject(None)

    var fld_o = _flat_numpy(field_arr)
    var tmp_o = _flat_numpy(temp_arr)
    var geom_o = _flat_numpy(geom_arr)
    var coef_o = _flat_numpy(coef_arr)

    var field = from_numpy_array[DType.float64](fld_o)
    var temp = from_numpy_array[DType.float64](tmp_o)
    var geom = from_numpy_array[DType.float64](geom_o)
    var coef = from_numpy_array[DType.float64](coef_o)

    var npts = nk * nj * ni
    var ctx = DeviceContext()
    var d_fld = ctx.enqueue_create_buffer[DType.float64](npts)
    var d_tmp = ctx.enqueue_create_buffer[DType.float64](npts)
    var d_lap = ctx.enqueue_create_buffer[DType.float64](npts)
    var d_geom = ctx.enqueue_create_buffer[DType.float64](len(geom))
    var d_coef = ctx.enqueue_create_buffer[DType.float64](len(coef))

    ctx.enqueue_copy(d_fld, field.unsafe_ptr())
    ctx.enqueue_copy(d_tmp, temp.unsafe_ptr())
    ctx.enqueue_copy(d_geom, geom.unsafe_ptr())
    ctx.enqueue_copy(d_coef, coef.unsafe_ptr())

    var g1d = ((npts + 255) // 256, 1, 1)
    var b1d = (256, 1, 1)
    var g3d = ((ni + 31) // 32, (nj + 3) // 4, nk)
    var b3d = (32, 4, 1)

    for _iter in range(niter):
        for mm in range(1, dpwr + 1):
            var is_copy = Int64(1) if mm == 1 else Int64(0)
            ctx.enqueue_function[_hzd_copy_or_diff_gpu_kernel](
                d_fld, d_tmp, Int64(npts), is_copy,
                grid_dim=g1d, block_dim=b1d,
            )
            ctx.enqueue_function[_hzd_del2_gpu_kernel](
                d_lap, d_tmp, d_geom, Int64(nk), Int64(nj), Int64(ni),
                grid_dim=g3d, block_dim=b3d,
            )
            var is_last = Int64(1) if mm == dpwr else Int64(0)
            ctx.enqueue_function[_hzd_apply_gpu_kernel](
                d_fld, d_tmp, d_lap, d_coef, Int64(nk), Int64(nj), Int64(ni), is_last,
                grid_dim=g3d, block_dim=b3d,
            )

    ctx.enqueue_copy(field.unsafe_ptr(), d_fld)
    ctx.enqueue_copy(temp.unsafe_ptr(), d_tmp)
    ctx.synchronize()
    return PythonObject(None)


# --------------------------------------------------------------------------- #
# 7. GPU fislp_rhs: 3-D (i, j, k) grid for explicit FISL-P RHS (Ru..Rf)
# --------------------------------------------------------------------------- #
def _fislp_rhs_gpu_kernel(
    ru: Pointer[Float64, MutAnyOrigin],
    rv: Pointer[Float64, MutAnyOrigin],
    rc: Pointer[Float64, MutAnyOrigin],
    rt: Pointer[Float64, MutAnyOrigin],
    rw: Pointer[Float64, MutAnyOrigin],
    rf: Pointer[Float64, MutAnyOrigin],
    u: Pointer[Float64, MutAnyOrigin],
    v: Pointer[Float64, MutAnyOrigin],
    w: Pointer[Float64, MutAnyOrigin],
    t: Pointer[Float64, MutAnyOrigin],
    zd: Pointer[Float64, MutAnyOrigin],
    s: Pointer[Float64, MutAnyOrigin],
    sl: Pointer[Float64, MutAnyOrigin],
    q: Pointer[Float64, MutAnyOrigin],
    fip: Pointer[Float64, MutAnyOrigin],
    mu: Pointer[Float64, MutAnyOrigin],
    b_m: Pointer[Float64, MutAnyOrigin],
    c_m: Pointer[Float64, MutAnyOrigin],
    idz_m: Pointer[Float64, MutAnyOrigin],
    dbdz_m: Pointer[Float64, MutAnyOrigin],
    dcdz_m: Pointer[Float64, MutAnyOrigin],
    wp_M: Pointer[Float64, MutAnyOrigin],
    wm_M: Pointer[Float64, MutAnyOrigin],
    wp_C: Pointer[Float64, MutAnyOrigin],
    wm_C: Pointer[Float64, MutAnyOrigin],
    wpstar: Pointer[Float64, MutAnyOrigin],
    wmstar: Pointer[Float64, MutAnyOrigin],
    wp_t: Pointer[Float64, MutAnyOrigin],
    wm_t: Pointer[Float64, MutAnyOrigin],
    onezero: Pointer[Float64, MutAnyOrigin],
    nk64: Int64,
    nj64: Int64,
    ni64: Int64,
    inv_dx: Float64,
    inv_dy: Float64,
    tstr: Float64,
    inv_t: Float64,
    beta: Float64,
    bar1: Float64,
    hydrostatic64: Int64,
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
    var ip = i + 1 if i + 1 < ni else 0
    var im = i - 1 if i > 0 else ni - 1
    var jp = j + 1 if j + 1 < nj else 0
    var jm = j - 1 if j > 0 else nj - 1

    var plane = nj * ni
    var row = j * ni
    var row_p = jp * ni
    var row_m = jm * ni
    var k_base = k * plane + row
    var km_base = km * plane + row
    var kp1_base = (k + 1) * plane + row
    var k_base_p = k * plane + row_p
    var km_base_p = km * plane + row_p
    var k_base_m = k * plane + row_m

    var wpM = wp_M[unsafe_offset=k]
    var wmM = wm_M[unsafe_offset=k]
    var wpC = wp_C[unsafe_offset=k]
    var wmC = wm_C[unsafe_offset=k]
    var wps = wpstar[unsafe_offset=k]
    var wms = wmstar[unsafe_offset=k]
    var wpt = wp_t[unsafe_offset=k]
    var wmt = wm_t[unsafe_offset=k]
    var oz = onezero[unsafe_offset=k]
    var idzm = idz_m[unsafe_offset=k]
    var dbm = dbdz_m[unsafe_offset=k]
    var dcm = dcdz_m[unsafe_offset=k]
    var bm = b_m[unsafe_offset=k]
    var cm = c_m[unsafe_offset=k]
    var bm1 = b_m[unsafe_offset=k + 1]
    var cm1 = c_m[unsafe_offset=k + 1]
    var bmk = b_m[unsafe_offset=km]
    var cmk = c_m[unsafe_offset=km]

    var ti = t[unsafe_offset=k_base + i]
    var tkm = t[unsafe_offset=km_base + i]
    var mui = mu[unsafe_offset=k_base + i]
    var mukm = mu[unsafe_offset=km_base + i]
    var tz_ij = wpM * ti + wmM * tkm
    var tz_ip = wpM * t[unsafe_offset=k_base + ip] + wmM * t[unsafe_offset=km_base + ip]
    var muz_ij = wpM * mui + wmM * mukm
    var muz_ip = wpM * mu[unsafe_offset=k_base + ip] + wmM * mu[unsafe_offset=km_base + ip]
    var t_u = Float64(0.5) * (tz_ij + tz_ip)
    var mu_u = Float64(0.5) * (muz_ij + muz_ip)

    var si = s[unsafe_offset=row + i]
    var sli = sl[unsafe_offset=row + i]
    var bspq_i = bm * si + cm * sli + q[unsafe_offset=k_base + i]
    var bspq_ip = bm * s[unsafe_offset=row + ip] + cm * sl[unsafe_offset=row + ip] + q[unsafe_offset=k_base + ip]
    var fi_k = fip[unsafe_offset=k_base + i]
    ru[unsafe_offset=k_base + i] = inv_t * u[unsafe_offset=k_base + i] - beta * (
        RGASD * t_u * (bspq_ip - bspq_i) * inv_dx
        + (Float64(1.0) + mu_u) * (fip[unsafe_offset=k_base + ip] - fi_k) * inv_dx
    )

    var tz_jp = wpM * t[unsafe_offset=k_base_p + i] + wmM * t[unsafe_offset=km_base_p + i]
    var muz_jp = wpM * mu[unsafe_offset=k_base_p + i] + wmM * mu[unsafe_offset=km_base_p + i]
    var t_v = Float64(0.5) * (tz_ij + tz_jp)
    var mu_v = Float64(0.5) * (muz_ij + muz_jp)
    var bspq_jp = bm * s[unsafe_offset=row_p + i] + cm * sl[unsafe_offset=row_p + i] + q[unsafe_offset=k_base_p + i]
    rv[unsafe_offset=k_base + i] = inv_t * v[unsafe_offset=k_base + i] - beta * (
        RGASD * t_v * (bspq_jp - bspq_i) * inv_dy
        + (Float64(1.0) + mu_v) * (fip[unsafe_offset=k_base_p + i] - fi_k) * inv_dy
    )

    var bspq_kp1 = bm1 * si + cm1 * sli + q[unsafe_offset=kp1_base + i]
    var bspq_km = bmk * si + cmk * sli + q[unsafe_offset=km_base + i]
    var w1b = wps * bspq_kp1 + wms * Float64(0.5) * (bspq_i + bspq_km)
    var bspq_barz = wpt * w1b + wmt * bspq_i
    var zdi = zd[unsafe_offset=k_base + i]
    var zdkm = zd[unsafe_offset=km_base + i]
    var zd_star = wps * zdi + wms * zdkm
    rt[unsafe_offset=k_base + i] = (
        inv_t * (log(ti / tstr) - bar1 * CAPPA * bspq_barz)
        + beta * CAPPA * zd_star
    )

    var hdiv = (u[unsafe_offset=k_base + i] - u[unsafe_offset=k_base + im]) * inv_dx + (
        v[unsafe_offset=k_base + i] - v[unsafe_offset=k_base_m + i]
    ) * inv_dy
    var tdiv = (
        hdiv
        + (zdi - oz * zdkm) * idzm
        + wpC * zdi
        + wmC * oz * zdkm
    )
    var log_m = log(Float64(1.0) + dbm * si + dcm * sli)
    rc[unsafe_offset=k_base + i] = (
        inv_t * (bar1 * (bm * si + cm * sli) + log_m)
        - beta * tdiv
    )

    var wi = w[unsafe_offset=k_base + i]
    if Int(hydrostatic64) != 0:
        rw[unsafe_offset=k_base + i] = Float64(0.0)
    else:
        rw[unsafe_offset=k_base + i] = inv_t * wi + beta * GRAV * mui

    var fi_kp1 = fip[unsafe_offset=kp1_base + i]
    var fi_km = fip[unsafe_offset=km_base + i]
    var w1f = wps * fi_kp1 + wms * Float64(0.5) * (fi_k + fi_km)
    var fi_barz = wpt * w1f + wmt * fi_k
    rf[unsafe_offset=k_base + i] = (
        inv_t * fi_barz
        + beta * RGASD * tstr * zd_star
        + beta * GRAV * wi
    )


def py_gpu_fislp_rhs(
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
    var nk = Int(py=meta[0])
    var nj = Int(py=meta[1])
    var ni = Int(py=meta[2])
    var inv_dx = Float64(py=meta[3])
    var inv_dy = Float64(py=meta[4])
    var tstr = Float64(py=meta[5])
    var inv_t = Float64(py=meta[6])
    var beta = Float64(py=meta[7])
    var bar1 = Float64(py=meta[8])
    var hydro_int = Int(py=meta[9])
    var n_repeats = 1
    try:
        n_repeats = max(1, Int(py=meta[10]))
    except:
        pass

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

    var ctx = DeviceContext()
    var d_ru = ctx.enqueue_create_buffer[DType.float64](len(ru))
    var d_rv = ctx.enqueue_create_buffer[DType.float64](len(rv))
    var d_rc = ctx.enqueue_create_buffer[DType.float64](len(rc))
    var d_rt = ctx.enqueue_create_buffer[DType.float64](len(rt))
    var d_rw = ctx.enqueue_create_buffer[DType.float64](len(rw))
    var d_rf = ctx.enqueue_create_buffer[DType.float64](len(rf))
    var d_u = ctx.enqueue_create_buffer[DType.float64](len(u))
    var d_v = ctx.enqueue_create_buffer[DType.float64](len(v))
    var d_w = ctx.enqueue_create_buffer[DType.float64](len(w))
    var d_t = ctx.enqueue_create_buffer[DType.float64](len(t))
    var d_zd = ctx.enqueue_create_buffer[DType.float64](len(zd))
    var d_s = ctx.enqueue_create_buffer[DType.float64](len(s))
    var d_sl = ctx.enqueue_create_buffer[DType.float64](len(sl))
    var d_q = ctx.enqueue_create_buffer[DType.float64](len(q))
    var d_fip = ctx.enqueue_create_buffer[DType.float64](len(fip))
    var d_mu = ctx.enqueue_create_buffer[DType.float64](len(mu))
    var d_bm = ctx.enqueue_create_buffer[DType.float64](len(b_m))
    var d_cm = ctx.enqueue_create_buffer[DType.float64](len(c_m))
    var d_idzm = ctx.enqueue_create_buffer[DType.float64](len(idz_m))
    var d_dbm = ctx.enqueue_create_buffer[DType.float64](len(dbdz_m))
    var d_dcm = ctx.enqueue_create_buffer[DType.float64](len(dcdz_m))
    var d_wpM = ctx.enqueue_create_buffer[DType.float64](len(wp_M))
    var d_wmM = ctx.enqueue_create_buffer[DType.float64](len(wm_M))
    var d_wpC = ctx.enqueue_create_buffer[DType.float64](len(wp_C))
    var d_wmC = ctx.enqueue_create_buffer[DType.float64](len(wm_C))
    var d_wps = ctx.enqueue_create_buffer[DType.float64](len(wpstar))
    var d_wms = ctx.enqueue_create_buffer[DType.float64](len(wmstar))
    var d_wpt = ctx.enqueue_create_buffer[DType.float64](len(wp_t))
    var d_wmt = ctx.enqueue_create_buffer[DType.float64](len(wm_t))
    var d_oz = ctx.enqueue_create_buffer[DType.float64](len(onezero))

    ctx.enqueue_copy(d_u, u.unsafe_ptr())
    ctx.enqueue_copy(d_v, v.unsafe_ptr())
    ctx.enqueue_copy(d_w, w.unsafe_ptr())
    ctx.enqueue_copy(d_t, t.unsafe_ptr())
    ctx.enqueue_copy(d_zd, zd.unsafe_ptr())
    ctx.enqueue_copy(d_s, s.unsafe_ptr())
    ctx.enqueue_copy(d_sl, sl.unsafe_ptr())
    ctx.enqueue_copy(d_q, q.unsafe_ptr())
    ctx.enqueue_copy(d_fip, fip.unsafe_ptr())
    ctx.enqueue_copy(d_mu, mu.unsafe_ptr())
    ctx.enqueue_copy(d_bm, b_m.unsafe_ptr())
    ctx.enqueue_copy(d_cm, c_m.unsafe_ptr())
    ctx.enqueue_copy(d_idzm, idz_m.unsafe_ptr())
    ctx.enqueue_copy(d_dbm, dbdz_m.unsafe_ptr())
    ctx.enqueue_copy(d_dcm, dcdz_m.unsafe_ptr())
    ctx.enqueue_copy(d_wpM, wp_M.unsafe_ptr())
    ctx.enqueue_copy(d_wmM, wm_M.unsafe_ptr())
    ctx.enqueue_copy(d_wpC, wp_C.unsafe_ptr())
    ctx.enqueue_copy(d_wmC, wm_C.unsafe_ptr())
    ctx.enqueue_copy(d_wps, wpstar.unsafe_ptr())
    ctx.enqueue_copy(d_wms, wmstar.unsafe_ptr())
    ctx.enqueue_copy(d_wpt, wp_t.unsafe_ptr())
    ctx.enqueue_copy(d_wmt, wm_t.unsafe_ptr())
    ctx.enqueue_copy(d_oz, onezero.unsafe_ptr())

    for _rep in range(n_repeats):
        ctx.enqueue_function[_fislp_rhs_gpu_kernel](
            d_ru, d_rv, d_rc, d_rt, d_rw, d_rf,
            d_u, d_v, d_w, d_t, d_zd, d_s, d_sl, d_q, d_fip, d_mu,
            d_bm, d_cm, d_idzm, d_dbm, d_dcm,
            d_wpM, d_wmM, d_wpC, d_wmC, d_wps, d_wms, d_wpt, d_wmt, d_oz,
            Int64(nk), Int64(nj), Int64(ni),
            inv_dx, inv_dy, tstr, inv_t, beta, bar1, Int64(hydro_int),
            grid_dim=((ni + 31) // 32, (nj + 3) // 4, nk),
            block_dim=(32, 4, 1),
        )

    ctx.enqueue_copy(ru.unsafe_ptr(), d_ru)
    ctx.enqueue_copy(rv.unsafe_ptr(), d_rv)
    ctx.enqueue_copy(rc.unsafe_ptr(), d_rc)
    ctx.enqueue_copy(rt.unsafe_ptr(), d_rt)
    ctx.enqueue_copy(rw.unsafe_ptr(), d_rw)
    ctx.enqueue_copy(rf.unsafe_ptr(), d_rf)
    ctx.synchronize()
    return PythonObject(None)


# --------------------------------------------------------------------------- #
# 8. GPU fislp_pre: device-resident linear elimination into Helmholtz RHS RP
# --------------------------------------------------------------------------- #
def _fislp_pre_elim_gpu_kernel(
    rp: Pointer[Float64, MutAnyOrigin],
    rt_out: Pointer[Float64, MutAnyOrigin],
    rf_out: Pointer[Float64, MutAnyOrigin],
    ru: Pointer[Float64, MutAnyOrigin],
    rv: Pointer[Float64, MutAnyOrigin],
    rc: Pointer[Float64, MutAnyOrigin],
    rt: Pointer[Float64, MutAnyOrigin],
    rw: Pointer[Float64, MutAnyOrigin],
    rf: Pointer[Float64, MutAnyOrigin],
    wp_A: Pointer[Float64, MutAnyOrigin],
    wm_A: Pointer[Float64, MutAnyOrigin],
    onezero: Pointer[Float64, MutAnyOrigin],
    nk64: Int64,
    nj64: Int64,
    ni64: Int64,
    inv_dx: Float64,
    inv_dy: Float64,
    tau: Float64,
    igt: Float64,
    igt2: Float64,
    w1: Float64,
    w2: Float64,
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
    var im = i - 1 if i > 0 else ni - 1
    var jm = j - 1 if j > 0 else nj - 1
    var plane = nj * ni
    var k_base = k * plane + j * ni
    var km_base = km * plane + j * ni
    var k_base_m = k * plane + jm * ni

    var rc_p = rc[unsafe_offset=k_base + i] - igt * (
        wp_A[unsafe_offset=k] * rw[unsafe_offset=k_base + i]
        + wm_A[unsafe_offset=k] * onezero[unsafe_offset=k] * rw[unsafe_offset=km_base + i]
    )
    var rdiv = (ru[unsafe_offset=k_base + i] - ru[unsafe_offset=k_base + im]) * inv_dx + (
        rv[unsafe_offset=k_base + i] - rv[unsafe_offset=k_base_m + i]
    ) * inv_dy
    rp[unsafe_offset=k_base + i] = rdiv - rc_p / tau
    var w_rt = rt[unsafe_offset=k_base + i] + igt * rw[unsafe_offset=k_base + i]
    rt_out[unsafe_offset=k_base + i] = w2 * (w_rt + igt2 * rf[unsafe_offset=k_base + i])
    rf_out[unsafe_offset=k_base + i] = w2 * (w_rt - w1 * rf[unsafe_offset=k_base + i])


def _fislp_pre_bot_rt_gpu_kernel(
    rt_out: Pointer[Float64, MutAnyOrigin],
    wpstar: Pointer[Float64, MutAnyOrigin],
    wmstar: Pointer[Float64, MutAnyOrigin],
    nk64: Int64,
    nj64: Int64,
    ni64: Int64,
):
    var nk = Int(nk64)
    var nj = Int(nj64)
    var ni = Int(ni64)
    var i = Int(block_idx.x * block_dim.x + thread_idx.x)
    var j = Int(block_idx.y * block_dim.y + thread_idx.y)
    if i >= ni or j >= nj:
        return
    var plane = nj * ni
    var k_bot = nk - 1
    var k_abv = nk - 2
    var row = j * ni + i
    var bot = k_bot * plane + row
    var abv = k_abv * plane + row
    rt_out[unsafe_offset=bot] = (
        rt_out[unsafe_offset=bot] - wmstar[unsafe_offset=k_bot] * rt_out[unsafe_offset=abv]
    ) / wpstar[unsafe_offset=k_bot]


def _fislp_pre_assemble_gpu_kernel(
    rp: Pointer[Float64, MutAnyOrigin],
    rt_out: Pointer[Float64, MutAnyOrigin],
    rf_out: Pointer[Float64, MutAnyOrigin],
    fis0: Pointer[Float64, MutAnyOrigin],
    idz_m: Pointer[Float64, MutAnyOrigin],
    wp_m: Pointer[Float64, MutAnyOrigin],
    wm_m: Pointer[Float64, MutAnyOrigin],
    wp_A: Pointer[Float64, MutAnyOrigin],
    wm_A: Pointer[Float64, MutAnyOrigin],
    onezero: Pointer[Float64, MutAnyOrigin],
    nk64: Int64,
    nj64: Int64,
    ni64: Int64,
    epsi: Float64,
    bar0: Float64,
    bar1: Float64,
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
    var plane = nj * ni
    var row = j * ni + i
    var k_idx = k * plane + row
    var km_idx = km * plane + row
    var oz = onezero[unsafe_offset=k]
    var c1 = (idz_m[unsafe_offset=k] + wp_m[unsafe_offset=k]) * bar1
    var c2 = (idz_m[unsafe_offset=k] - wm_m[unsafe_offset=k]) * oz * bar1
    var c3 = wp_A[unsafe_offset=k] * epsi * bar1
    var c4 = wm_A[unsafe_offset=k] * epsi * oz * bar1
    rp[unsafe_offset=k_idx] = (
        rp[unsafe_offset=k_idx]
        - bar0 * fis0[unsafe_offset=row]
        - c1 * rt_out[unsafe_offset=k_idx]
        + c2 * rt_out[unsafe_offset=km_idx]
        - c3 * rf_out[unsafe_offset=k_idx]
        - c4 * rf_out[unsafe_offset=km_idx]
    )


def _fislp_pre_bot_bc_gpu_kernel(
    rp: Pointer[Float64, MutAnyOrigin],
    rt_out: Pointer[Float64, MutAnyOrigin],
    fis0: Pointer[Float64, MutAnyOrigin],
    wpstar: Pointer[Float64, MutAnyOrigin],
    nk64: Int64,
    nj64: Int64,
    ni64: Int64,
    w_bc: Float64,
    cssp: Float64,
):
    var nk = Int(nk64)
    var nj = Int(nj64)
    var ni = Int(ni64)
    var i = Int(block_idx.x * block_dim.x + thread_idx.x)
    var j = Int(block_idx.y * block_dim.y + thread_idx.y)
    if i >= ni or j >= nj:
        return
    var plane = nj * ni
    var k_bot = nk - 1
    var row = j * ni + i
    var bot = k_bot * plane + row
    var rt_v = wpstar[unsafe_offset=k_bot] * (rt_out[unsafe_offset=bot] - w_bc * fis0[unsafe_offset=row])
    rt_out[unsafe_offset=bot] = rt_v
    rp[unsafe_offset=bot] = rp[unsafe_offset=bot] + cssp * rt_v


def py_gpu_fislp_pre(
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
    var n_repeats = 1
    try:
        n_repeats = max(1, Int(py=meta[14]))
    except:
        pass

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

    var ctx = DeviceContext()
    var d_rp = ctx.enqueue_create_buffer[DType.float64](len(rp))
    var d_rto = ctx.enqueue_create_buffer[DType.float64](len(rt_out))
    var d_rfo = ctx.enqueue_create_buffer[DType.float64](len(rf_out))
    var d_ru = ctx.enqueue_create_buffer[DType.float64](len(ru))
    var d_rv = ctx.enqueue_create_buffer[DType.float64](len(rv))
    var d_rc = ctx.enqueue_create_buffer[DType.float64](len(rc))
    var d_rt = ctx.enqueue_create_buffer[DType.float64](len(rt))
    var d_rw = ctx.enqueue_create_buffer[DType.float64](len(rw))
    var d_rf = ctx.enqueue_create_buffer[DType.float64](len(rf))
    var d_fis0 = ctx.enqueue_create_buffer[DType.float64](len(fis0))
    var d_wpA = ctx.enqueue_create_buffer[DType.float64](len(wp_A))
    var d_wmA = ctx.enqueue_create_buffer[DType.float64](len(wm_A))
    var d_oz = ctx.enqueue_create_buffer[DType.float64](len(onezero))
    var d_idzm = ctx.enqueue_create_buffer[DType.float64](len(idz_m))
    var d_wpm = ctx.enqueue_create_buffer[DType.float64](len(wp_m))
    var d_wmm = ctx.enqueue_create_buffer[DType.float64](len(wm_m))
    var d_wps = ctx.enqueue_create_buffer[DType.float64](len(wpstar))
    var d_wms = ctx.enqueue_create_buffer[DType.float64](len(wmstar))

    ctx.enqueue_copy(d_ru, ru.unsafe_ptr())
    ctx.enqueue_copy(d_rv, rv.unsafe_ptr())
    ctx.enqueue_copy(d_rc, rc.unsafe_ptr())
    ctx.enqueue_copy(d_rt, rt.unsafe_ptr())
    ctx.enqueue_copy(d_rw, rw.unsafe_ptr())
    ctx.enqueue_copy(d_rf, rf.unsafe_ptr())
    ctx.enqueue_copy(d_fis0, fis0.unsafe_ptr())
    ctx.enqueue_copy(d_wpA, wp_A.unsafe_ptr())
    ctx.enqueue_copy(d_wmA, wm_A.unsafe_ptr())
    ctx.enqueue_copy(d_oz, onezero.unsafe_ptr())
    ctx.enqueue_copy(d_idzm, idz_m.unsafe_ptr())
    ctx.enqueue_copy(d_wpm, wp_m.unsafe_ptr())
    ctx.enqueue_copy(d_wmm, wm_m.unsafe_ptr())
    ctx.enqueue_copy(d_wps, wpstar.unsafe_ptr())
    ctx.enqueue_copy(d_wms, wmstar.unsafe_ptr())

    var w1 = CAPPA / (RGASD * tstr)
    var w2 = inv_t / (CAPPA + epsi)
    var w_bc = (inv_t * inv_t) / (RGASD * tstr)
    var g3d = ((ni + 31) // 32, (nj + 3) // 4, nk)
    var b3d = (32, 4, 1)
    var g2d = ((ni + 31) // 32, (nj + 7) // 8, 1)
    var b2d = (32, 8, 1)

    for _rep in range(n_repeats):
        ctx.enqueue_function[_fislp_pre_elim_gpu_kernel](
            d_rp, d_rto, d_rfo, d_ru, d_rv, d_rc, d_rt, d_rw, d_rf,
            d_wpA, d_wmA, d_oz, Int64(nk), Int64(nj), Int64(ni),
            inv_dx, inv_dy, tau, igt, igt2, w1, w2,
            grid_dim=g3d, block_dim=b3d,
        )
        ctx.enqueue_function[_fislp_pre_bot_rt_gpu_kernel](
            d_rto, d_wps, d_wms, Int64(nk), Int64(nj), Int64(ni),
            grid_dim=g2d, block_dim=b2d,
        )
        ctx.enqueue_function[_fislp_pre_assemble_gpu_kernel](
            d_rp, d_rto, d_rfo, d_fis0, d_idzm, d_wpm, d_wmm, d_wpA, d_wmA, d_oz,
            Int64(nk), Int64(nj), Int64(ni), epsi, bar0, bar1,
            grid_dim=g3d, block_dim=b3d,
        )
        ctx.enqueue_function[_fislp_pre_bot_bc_gpu_kernel](
            d_rp, d_rto, d_fis0, d_wps, Int64(nk), Int64(nj), Int64(ni), w_bc, cssp,
            grid_dim=g2d, block_dim=b2d,
        )

    ctx.enqueue_copy(rp.unsafe_ptr(), d_rp)
    ctx.enqueue_copy(rt_out.unsafe_ptr(), d_rto)
    ctx.enqueue_copy(rf_out.unsafe_ptr(), d_rfo)
    ctx.synchronize()
    return PythonObject(None)


# --------------------------------------------------------------------------- #
# 9. GPU fislp_bac: 2-D (i, j) column-parallel FISL-P back-substitution
# --------------------------------------------------------------------------- #
def _fislp_bac_gpu_kernel(
    u: Pointer[Float64, MutAnyOrigin],
    v: Pointer[Float64, MutAnyOrigin],
    w: Pointer[Float64, MutAnyOrigin],
    t: Pointer[Float64, MutAnyOrigin],
    zd: Pointer[Float64, MutAnyOrigin],
    s: Pointer[Float64, MutAnyOrigin],
    q: Pointer[Float64, MutAnyOrigin],
    gp: Pointer[Float64, MutAnyOrigin],
    lhs: Pointer[Float64, MutAnyOrigin],
    ru: Pointer[Float64, MutAnyOrigin],
    rv: Pointer[Float64, MutAnyOrigin],
    rt: Pointer[Float64, MutAnyOrigin],
    rw: Pointer[Float64, MutAnyOrigin],
    rf: Pointer[Float64, MutAnyOrigin],
    nu: Pointer[Float64, MutAnyOrigin],
    nv: Pointer[Float64, MutAnyOrigin],
    nt: Pointer[Float64, MutAnyOrigin],
    nw: Pointer[Float64, MutAnyOrigin],
    nf: Pointer[Float64, MutAnyOrigin],
    sl: Pointer[Float64, MutAnyOrigin],
    fis0: Pointer[Float64, MutAnyOrigin],
    b_m: Pointer[Float64, MutAnyOrigin],
    c_m: Pointer[Float64, MutAnyOrigin],
    b_t: Pointer[Float64, MutAnyOrigin],
    c_t: Pointer[Float64, MutAnyOrigin],
    dz_t: Pointer[Float64, MutAnyOrigin],
    idz_t: Pointer[Float64, MutAnyOrigin],
    dbdz_t: Pointer[Float64, MutAnyOrigin],
    dcdz_t: Pointer[Float64, MutAnyOrigin],
    wp_t: Pointer[Float64, MutAnyOrigin],
    wm_t: Pointer[Float64, MutAnyOrigin],
    wpstar: Pointer[Float64, MutAnyOrigin],
    wmstar: Pointer[Float64, MutAnyOrigin],
    nk64: Int64,
    nj64: Int64,
    ni64: Int64,
    inv_dx: Float64,
    inv_dy: Float64,
    tstr: Float64,
    tau: Float64,
    inv_t: Float64,
    gama: Float64,
    epsi: Float64,
    bar1: Float64,
    alfas: Float64,
    betas: Float64,
    css: Float64,
    hydrostatic64: Int64,
):
    var nk = Int(nk64)
    var nj = Int(nj64)
    var ni = Int(ni64)
    var i = Int(block_idx.x * block_dim.x + thread_idx.x)
    var j = Int(block_idx.y * block_dim.y + thread_idx.y)
    if i >= ni or j >= nj:
        return

    var ip = i + 1 if i + 1 < ni else 0
    var jp = j + 1 if j + 1 < nj else 0
    var plane = nj * ni
    var row = j * ni
    var row_p = jp * ni
    var w_fac = tau * RGASD * tstr / GRAV

    for k in range(nk):
        gp[unsafe_offset=k * plane + row + i] = lhs[unsafe_offset=k * plane + row + i]
    var bot = (nk - 1) * plane + row + i
    var abv = (nk - 2) * plane + row + i
    gp[unsafe_offset=nk * plane + row + i] = (
        alfas * lhs[unsafe_offset=bot]
        + betas * lhs[unsafe_offset=abv]
        - css * (rt[unsafe_offset=bot] - nt[unsafe_offset=bot])
    )

    for k in range(nk):
        var km = k - 1 if k > 0 else 0
        var k_base = k * plane + row + i
        var kp1 = (k + 1) * plane + row + i
        var km_i = km * plane + row + i
        var w1p = wpstar[unsafe_offset=k] * gp[unsafe_offset=kp1] + wmstar[unsafe_offset=k] * Float64(0.5) * (
            gp[unsafe_offset=k_base] + gp[unsafe_offset=km_i]
        )
        var p_bar = wp_t[unsafe_offset=k] * w1p + wm_t[unsafe_offset=k] * gp[unsafe_offset=k_base]
        w[unsafe_offset=k_base] = w_fac * (
            rf[unsafe_offset=k_base]
            - nf[unsafe_offset=k_base]
            + gama * (idz_t[unsafe_offset=k] * (gp[unsafe_offset=kp1] - gp[unsafe_offset=k_base]) + CAPPA * p_bar)
        )

    for kk in range(nk + 1):
        q[unsafe_offset=kk * plane + row + i] = Float64(0.0)
    if Int(hydrostatic64) == 0:
        for k in range(nk):
            var km = k - 1 if k > 0 else 0
            var w4 = Float64(1.0) / (Float64(1.0) + wp_t[unsafe_offset=k] * wpstar[unsafe_offset=k] * dz_t[unsafe_offset=k])
            var w3 = Float64(0.5) * wp_t[unsafe_offset=k] * wmstar[unsafe_offset=k] * dz_t[unsafe_offset=k] * w4
            var w2q = (
                Float64(1.0)
                - (wm_t[unsafe_offset=k] + Float64(0.5) * wp_t[unsafe_offset=k] * wmstar[unsafe_offset=k]) * dz_t[unsafe_offset=k]
            ) * w4
            var w1q = (dz_t[unsafe_offset=k] / GRAV) * w4
            var k_base = k * plane + row + i
            q[unsafe_offset=(k + 1) * plane + row + i] = (
                -w3 * q[unsafe_offset=km * plane + row + i]
                + w2q * q[unsafe_offset=k_base]
                - w1q * (rw[unsafe_offset=k_base] - nw[unsafe_offset=k_base] - inv_t * w[unsafe_offset=k_base])
            )

    for k in range(nk):
        var k_base = k * plane + row + i
        u[unsafe_offset=k_base] = tau * (
            ru[unsafe_offset=k_base]
            - nu[unsafe_offset=k_base]
            - (lhs[unsafe_offset=k * plane + row + ip] - lhs[unsafe_offset=k_base]) * inv_dx
        )
        v[unsafe_offset=k_base] = tau * (
            rv[unsafe_offset=k_base]
            - nv[unsafe_offset=k_base]
            - (lhs[unsafe_offset=k * plane + row_p + i] - lhs[unsafe_offset=k_base]) * inv_dy
        )

    var s_val = (gp[unsafe_offset=nk * plane + row + i] - fis0[unsafe_offset=row + i]) / (RGASD * tstr) - q[unsafe_offset=nk * plane + row + i]
    s[unsafe_offset=row + i] = s_val
    var sl_val = sl[unsafe_offset=row + i]

    for k in range(nk):
        zd[unsafe_offset=k * plane + row + i] = Float64(0.0)
    for k in range(nk - 1):
        var k_base = k * plane + row + i
        var kp1 = (k + 1) * plane + row + i
        var pbar_t = wp_t[unsafe_offset=k] * gp[unsafe_offset=kp1] + wm_t[unsafe_offset=k] * gp[unsafe_offset=k_base]
        var qbar_t = wp_t[unsafe_offset=k] * q[unsafe_offset=kp1] + wm_t[unsafe_offset=k] * q[unsafe_offset=k_base]
        zd[unsafe_offset=k_base] = (
            -tau
            * (
                rt[unsafe_offset=k_base]
                - nt[unsafe_offset=k_base]
                + gama * idz_t[unsafe_offset=k] * (gp[unsafe_offset=kp1] - gp[unsafe_offset=k_base])
                - gama * epsi * pbar_t
            )
            - inv_t * bar1 * (b_t[unsafe_offset=k] * s_val + c_t[unsafe_offset=k] * sl_val + qbar_t)
        )

    for k in range(nk):
        var k_base = k * plane + row + i
        gp[unsafe_offset=k_base] = gp[unsafe_offset=k_base] - RGASD * tstr * (
            b_m[unsafe_offset=k] * s_val + c_m[unsafe_offset=k] * sl_val + q[unsafe_offset=k_base]
        )
    gp[unsafe_offset=nk * plane + row + i] = fis0[unsafe_offset=row + i]

    for k in range(nk):
        var km = k - 1 if k > 0 else 0
        var k_base = k * plane + row + i
        var kp1 = (k + 1) * plane + row + i
        var km_i = km * plane + row + i
        var qbar = wpstar[unsafe_offset=k] * q[unsafe_offset=kp1] + wmstar[unsafe_offset=k] * Float64(0.5) * (
            q[unsafe_offset=k_base] + q[unsafe_offset=km_i]
        )
        qbar = wp_t[unsafe_offset=k] * qbar + wm_t[unsafe_offset=k] * q[unsafe_offset=k_base]
        var w2t = exp(-qbar) * (Float64(1.0) + dbdz_t[unsafe_offset=k] * s_val + dcdz_t[unsafe_offset=k] * sl_val)
        t[unsafe_offset=k_base] = (tstr - (idz_t[unsafe_offset=k] / RGASD) * (gp[unsafe_offset=kp1] - gp[unsafe_offset=k_base])) / w2t


def py_gpu_fislp_bac(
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
    var hydro_int = Int(py=meta[14])
    var n_repeats = 1
    try:
        n_repeats = max(1, Int(py=meta[15]))
    except:
        pass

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

    var ctx = DeviceContext()
    var d_u = ctx.enqueue_create_buffer[DType.float64](len(u))
    var d_v = ctx.enqueue_create_buffer[DType.float64](len(v))
    var d_w = ctx.enqueue_create_buffer[DType.float64](len(w))
    var d_t = ctx.enqueue_create_buffer[DType.float64](len(t))
    var d_zd = ctx.enqueue_create_buffer[DType.float64](len(zd))
    var d_s = ctx.enqueue_create_buffer[DType.float64](len(s))
    var d_q = ctx.enqueue_create_buffer[DType.float64](len(q))
    var d_gp = ctx.enqueue_create_buffer[DType.float64](len(gp))
    var d_lhs = ctx.enqueue_create_buffer[DType.float64](len(lhs))
    var d_ru = ctx.enqueue_create_buffer[DType.float64](len(ru))
    var d_rv = ctx.enqueue_create_buffer[DType.float64](len(rv))
    var d_rt = ctx.enqueue_create_buffer[DType.float64](len(rt))
    var d_rw = ctx.enqueue_create_buffer[DType.float64](len(rw))
    var d_rf = ctx.enqueue_create_buffer[DType.float64](len(rf))
    var d_nu = ctx.enqueue_create_buffer[DType.float64](len(nu))
    var d_nv = ctx.enqueue_create_buffer[DType.float64](len(nv))
    var d_nt = ctx.enqueue_create_buffer[DType.float64](len(nt))
    var d_nw = ctx.enqueue_create_buffer[DType.float64](len(nw))
    var d_nf = ctx.enqueue_create_buffer[DType.float64](len(nf))
    var d_sl = ctx.enqueue_create_buffer[DType.float64](len(sl))
    var d_fis0 = ctx.enqueue_create_buffer[DType.float64](len(fis0))
    var d_bm = ctx.enqueue_create_buffer[DType.float64](len(b_m))
    var d_cm = ctx.enqueue_create_buffer[DType.float64](len(c_m))
    var d_bt = ctx.enqueue_create_buffer[DType.float64](len(b_t))
    var d_ct = ctx.enqueue_create_buffer[DType.float64](len(c_t))
    var d_dzt = ctx.enqueue_create_buffer[DType.float64](len(dz_t))
    var d_idzt = ctx.enqueue_create_buffer[DType.float64](len(idz_t))
    var d_dbt = ctx.enqueue_create_buffer[DType.float64](len(dbdz_t))
    var d_dct = ctx.enqueue_create_buffer[DType.float64](len(dcdz_t))
    var d_wpt = ctx.enqueue_create_buffer[DType.float64](len(wp_t))
    var d_wmt = ctx.enqueue_create_buffer[DType.float64](len(wm_t))
    var d_wps = ctx.enqueue_create_buffer[DType.float64](len(wpstar))
    var d_wms = ctx.enqueue_create_buffer[DType.float64](len(wmstar))

    ctx.enqueue_copy(d_lhs, lhs.unsafe_ptr())
    ctx.enqueue_copy(d_ru, ru.unsafe_ptr())
    ctx.enqueue_copy(d_rv, rv.unsafe_ptr())
    ctx.enqueue_copy(d_rt, rt.unsafe_ptr())
    ctx.enqueue_copy(d_rw, rw.unsafe_ptr())
    ctx.enqueue_copy(d_rf, rf.unsafe_ptr())
    ctx.enqueue_copy(d_nu, nu.unsafe_ptr())
    ctx.enqueue_copy(d_nv, nv.unsafe_ptr())
    ctx.enqueue_copy(d_nt, nt.unsafe_ptr())
    ctx.enqueue_copy(d_nw, nw.unsafe_ptr())
    ctx.enqueue_copy(d_nf, nf.unsafe_ptr())
    ctx.enqueue_copy(d_sl, sl.unsafe_ptr())
    ctx.enqueue_copy(d_fis0, fis0.unsafe_ptr())
    ctx.enqueue_copy(d_bm, b_m.unsafe_ptr())
    ctx.enqueue_copy(d_cm, c_m.unsafe_ptr())
    ctx.enqueue_copy(d_bt, b_t.unsafe_ptr())
    ctx.enqueue_copy(d_ct, c_t.unsafe_ptr())
    ctx.enqueue_copy(d_dzt, dz_t.unsafe_ptr())
    ctx.enqueue_copy(d_idzt, idz_t.unsafe_ptr())
    ctx.enqueue_copy(d_dbt, dbdz_t.unsafe_ptr())
    ctx.enqueue_copy(d_dct, dcdz_t.unsafe_ptr())
    ctx.enqueue_copy(d_wpt, wp_t.unsafe_ptr())
    ctx.enqueue_copy(d_wmt, wm_t.unsafe_ptr())
    ctx.enqueue_copy(d_wps, wpstar.unsafe_ptr())
    ctx.enqueue_copy(d_wms, wmstar.unsafe_ptr())

    for _rep in range(n_repeats):
        ctx.enqueue_function[_fislp_bac_gpu_kernel](
            d_u, d_v, d_w, d_t, d_zd, d_s, d_q, d_gp,
            d_lhs, d_ru, d_rv, d_rt, d_rw, d_rf,
            d_nu, d_nv, d_nt, d_nw, d_nf, d_sl, d_fis0,
            d_bm, d_cm, d_bt, d_ct, d_dzt, d_idzt, d_dbt, d_dct,
            d_wpt, d_wmt, d_wps, d_wms,
            Int64(nk), Int64(nj), Int64(ni),
            inv_dx, inv_dy, tstr, tau, inv_t, gama, epsi, bar1, alfas, betas, css,
            Int64(hydro_int),
            grid_dim=((ni + 31) // 32, (nj + 7) // 8, 1),
            block_dim=(32, 8, 1),
        )

    ctx.enqueue_copy(u.unsafe_ptr(), d_u)
    ctx.enqueue_copy(v.unsafe_ptr(), d_v)
    ctx.enqueue_copy(w.unsafe_ptr(), d_w)
    ctx.enqueue_copy(t.unsafe_ptr(), d_t)
    ctx.enqueue_copy(zd.unsafe_ptr(), d_zd)
    ctx.enqueue_copy(s.unsafe_ptr(), d_s)
    ctx.enqueue_copy(q.unsafe_ptr(), d_q)
    ctx.enqueue_copy(gp.unsafe_ptr(), d_gp)
    ctx.synchronize()
    return PythonObject(None)
