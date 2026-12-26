# Phase 6.1–6.2 FISL-H kernels: GVM terrain metrics and 15-point matvec_hlt.
# Mojo 1.2 / MAX 26.7. Self-contained (does not import gem_mojo_kernels.common).
# Canonical C-order: 3D (nk, nj, ni), 2D (nj, ni), stencil (nk, nj, ni, 15).

from max.algorithm import parallelize
from std.math import log, min, max
from std.os import getenv
from std.python import PythonObject
from std.python.numpy import from_numpy_array
from std.sys.info import num_physical_cores
from gem_mojo_kernels.common import _flat_numpy


def _effective_workers() -> Int:
    """Respect PBS/OpenMP cgroup quota (OMP_NUM_THREADS) on HPC nodes."""
    var hw = max(1, num_physical_cores())
    var cap = min(hw, 32)
    var env_val = getenv("OMP_NUM_THREADS")
    if env_val.byte_length() > 0:
        try:
            var parsed = Int(env_val)
            if parsed > 0:
                return min(parsed, hw)
        except:
            pass
    return cap


def _idx3(k: Int, j: Int, i: Int, nj: Int, ni: Int) -> Int:
    return (k * nj + j) * ni + i


def _wrap(i: Int, n: Int) -> Int:
    var r = i % n
    if r < 0:
        r = r + n
    return r


def matvec_hlt_15pt_periodic_core[
    op: MutOrigin,
    ov: Origin,
    os: Origin, //
](
    prod: Span[Float64, op],
    vec: Span[Float64, ov],
    stencil: Span[Float64, os],
    nk: Int,
    nj: Int,
    ni: Int,
):
    """Fused 15-point Helmholtz stencil (matvec_hlt.F90) with periodic wrap."""
    var nkj = nk * nj
    var nworkers = min(_effective_workers(), max(1, nkj))
    var chunk = (nkj + nworkers - 1) // nworkers

    def work(wid: Int) {imm prod, imm vec, imm stencil, imm nk, imm nj, imm ni, imm nkj, imm chunk}:
        var t0 = wid * chunk
        var t1 = min(t0 + chunk, nkj)
        for t in range(t0, t1):
            var k = t // nj
            var j = t - k * nj
            var km = k - 1
            if km < 0:
                km = 0
            var kp = k + 1
            if kp > nk - 1:
                kp = nk - 1
            var jm = _wrap(j - 1, nj)
            var jp = _wrap(j + 1, nj)
            for i in range(ni):
                var im = _wrap(i - 1, ni)
                var ip = _wrap(i + 1, ni)
                var base = _idx3(k, j, i, nj, ni)
                var s0 = base * 15
                var acc = Float64(0.0)
                acc = acc + stencil[s0 + 0] * vec[_idx3(k, j, i, nj, ni)]
                acc = acc + stencil[s0 + 1] * vec[_idx3(k, j, im, nj, ni)]
                acc = acc + stencil[s0 + 2] * vec[_idx3(k, j, ip, nj, ni)]
                acc = acc + stencil[s0 + 3] * vec[_idx3(km, j, i, nj, ni)]
                acc = acc + stencil[s0 + 4] * vec[_idx3(kp, j, i, nj, ni)]
                acc = acc + stencil[s0 + 5] * vec[_idx3(km, j, im, nj, ni)]
                acc = acc + stencil[s0 + 6] * vec[_idx3(kp, j, im, nj, ni)]
                acc = acc + stencil[s0 + 7] * vec[_idx3(km, j, ip, nj, ni)]
                acc = acc + stencil[s0 + 8] * vec[_idx3(kp, j, ip, nj, ni)]
                acc = acc + stencil[s0 + 9] * vec[_idx3(k, jm, i, nj, ni)]
                acc = acc + stencil[s0 + 10] * vec[_idx3(k, jp, i, nj, ni)]
                acc = acc + stencil[s0 + 11] * vec[_idx3(km, jm, i, nj, ni)]
                acc = acc + stencil[s0 + 12] * vec[_idx3(kp, jm, i, nj, ni)]
                acc = acc + stencil[s0 + 13] * vec[_idx3(km, jp, i, nj, ni)]
                acc = acc + stencil[s0 + 14] * vec[_idx3(kp, jp, i, nj, ni)]
                prod[base] = acc

    parallelize(work, nworkers)


def _ztht_ix[
    om: Origin, ot: Origin, ozt: Origin, //
](
    zmom: Span[Float64, om],
    ztht: Span[Float64, ot],
    z_t_ref: Span[Float64, ozt],
    k_tht: Int,
    j: Int,
    i: Int,
    nk: Int,
    nj: Int,
    ni: Int,
) -> Float64:
    """Thermo height with vertical_metric.F90 temporary ztht(nk) = zmom(nk+1)."""
    if k_tht == 0:
        return z_t_ref[0]
    if k_tht == nk:
        return zmom[_idx3(nk + 1, j, i, nj, ni)]
    return ztht[_idx3(k_tht, j, i, nj, ni)]


def fislh_vertical_metrics_core[
    ojx: MutOrigin,
    ojy: MutOrigin,
    oijz: MutOrigin,
    oljz: MutOrigin,
    oix: MutOrigin,
    oiy: MutOrigin,
    oiz: MutOrigin,
    ojz: MutOrigin,
    om: Origin,
    ot: Origin,
    ozm: Origin,
    ozt: Origin,
    oidz: Origin, //
](
    jx: Span[Float64, ojx],
    jy: Span[Float64, ojy],
    ijz: Span[Float64, oijz],
    logjz: Span[Float64, oljz],
    ix: Span[Float64, oix],
    iy: Span[Float64, oiy],
    iz: Span[Float64, oiz],
    jz: Span[Float64, ojz],
    zmom: Span[Float64, om],
    ztht: Span[Float64, ot],
    z_m_ref: Span[Float64, ozm],
    z_t_ref: Span[Float64, ozt],
    idz_m: Span[Float64, oidz],
    nk: Int,
    nj: Int,
    ni: Int,
    inv_dx: Float64,
    inv_dy: Float64,
):
    """Terrain-following GVM metrics matching vertical_metric.F90 (C-order)."""
    var nworkers = min(_effective_workers(), max(1, nk * nj))
    var nkj = nk * nj
    var chunk = (nkj + nworkers - 1) // nworkers
    var half = Float64(0.5)

    def work(wid: Int) {imm jx, imm jy, imm ijz, imm logjz, imm ix, imm iy, imm iz, imm jz, imm zmom, imm ztht, imm z_m_ref, imm z_t_ref, imm idz_m, imm nk, imm nj, imm ni, imm inv_dx, imm inv_dy, imm nkj, imm chunk, imm half}:
        var t0 = wid * chunk
        var t1 = min(t0 + chunk, nkj)
        for t in range(t0, t1):
            var k = t // nj
            var j = t - k * nj
            var jp = _wrap(j + 1, nj)
            var jm = _wrap(j - 1, nj)
            var kk = k + 1
            for i in range(ni):
                var ip = _wrap(i + 1, ni)
                var im = _wrap(i - 1, ni)
                var out = _idx3(k, j, i, nj, ni)
                var z_here = zmom[_idx3(kk, j, i, nj, ni)]
                var z_below = zmom[_idx3(kk + 1, j, i, nj, ni)]
                var dz = z_here - z_below
                var dz_ref = z_m_ref[kk] - z_m_ref[kk + 1]
                jx[out] = (zmom[_idx3(kk, j, ip, nj, ni)] - z_here) * inv_dx
                jy[out] = (zmom[_idx3(kk, jp, i, nj, ni)] - z_here) * inv_dy
                ijz[out] = Float64(1.0) / dz
                var jz_val = dz / dz_ref
                jz[out] = jz_val
                logjz[out] = log(jz_val)

                var thick_ip = _ztht_ix(zmom, ztht, z_t_ref, kk, j, ip, nk, nj, ni) - _ztht_ix(
                    zmom, ztht, z_t_ref, kk - 1, j, ip, nk, nj, ni
                )
                var thick_im = _ztht_ix(zmom, ztht, z_t_ref, kk, j, im, nk, nj, ni) - _ztht_ix(
                    zmom, ztht, z_t_ref, kk - 1, j, im, nk, nj, ni
                )
                var thick_jp = _ztht_ix(zmom, ztht, z_t_ref, kk, jp, i, nk, nj, ni) - _ztht_ix(
                    zmom, ztht, z_t_ref, kk - 1, jp, i, nk, nj, ni
                )
                var thick_jm = _ztht_ix(zmom, ztht, z_t_ref, kk, jm, i, nk, nj, ni) - _ztht_ix(
                    zmom, ztht, z_t_ref, kk - 1, jm, i, nk, nj, ni
                )
                ix[out] = log(thick_ip / thick_im) * half * inv_dx
                iy[out] = log(thick_jp / thick_jm) * half * inv_dy

                var z_above = zmom[_idx3(kk - 1, j, i, nj, ni)]
                var dz_up = z_above - z_here
                var dz_up_ref = z_m_ref[kk - 1] - z_m_ref[kk]
                iz[out] = log((dz / dz_ref) / (dz_up / dz_up_ref)) * idz_m[k]

    parallelize(work, nworkers)


def py_matvec_hlt_15pt_periodic(
    prod_arr: PythonObject,
    vec_arr: PythonObject,
    stencil_arr: PythonObject,
    meta_obj: PythonObject,
) raises -> PythonObject:
    """Python binding: 15-point periodic matvec_hlt in float64.

    meta = (nk, nj, ni)
    """
    var nk = Int(py=meta_obj[0])
    var nj = Int(py=meta_obj[1])
    var ni = Int(py=meta_obj[2])
    var prod_a = _flat_numpy(prod_arr)
    var vec_a = _flat_numpy(vec_arr)
    var st_a = _flat_numpy(stencil_arr)
    var prod = from_numpy_array[DType.float64](prod_a)
    var vec = from_numpy_array[DType.float64](vec_a)
    var stencil = from_numpy_array[DType.float64](st_a)
    matvec_hlt_15pt_periodic_core(prod, vec, stencil, nk, nj, ni)
    return PythonObject(None)


def py_fislh_vertical_metrics(
    jx_arr: PythonObject,
    jy_arr: PythonObject,
    ijz_arr: PythonObject,
    logjz_arr: PythonObject,
    ix_arr: PythonObject,
    iy_arr: PythonObject,
    iz_arr: PythonObject,
    jz_arr: PythonObject,
    zmom_arr: PythonObject,
    ztht_arr: PythonObject,
    zm_arr: PythonObject,
    zt_arr: PythonObject,
    idz_arr: PythonObject,
    meta_obj: PythonObject,
) raises -> PythonObject:
    """Python binding: GVM metrics (mc_Jx/Jy/iJz/logJz/Ix/Iy/Iz) in float64.

    meta = (nk, nj, ni, inv_dx, inv_dy)
    """
    var nk = Int(py=meta_obj[0])
    var nj = Int(py=meta_obj[1])
    var ni = Int(py=meta_obj[2])
    var inv_dx = Float64(py=meta_obj[3])
    var inv_dy = Float64(py=meta_obj[4])
    var jx_a = _flat_numpy(jx_arr)
    var jy_a = _flat_numpy(jy_arr)
    var ijz_a = _flat_numpy(ijz_arr)
    var logjz_a = _flat_numpy(logjz_arr)
    var ix_a = _flat_numpy(ix_arr)
    var iy_a = _flat_numpy(iy_arr)
    var iz_a = _flat_numpy(iz_arr)
    var jz_a = _flat_numpy(jz_arr)
    var zmom_a = _flat_numpy(zmom_arr)
    var ztht_a = _flat_numpy(ztht_arr)
    var zm_a = _flat_numpy(zm_arr)
    var zt_a = _flat_numpy(zt_arr)
    var idz_a = _flat_numpy(idz_arr)
    var jx = from_numpy_array[DType.float64](jx_a)
    var jy = from_numpy_array[DType.float64](jy_a)
    var ijz = from_numpy_array[DType.float64](ijz_a)
    var logjz = from_numpy_array[DType.float64](logjz_a)
    var ix = from_numpy_array[DType.float64](ix_a)
    var iy = from_numpy_array[DType.float64](iy_a)
    var iz = from_numpy_array[DType.float64](iz_a)
    var jz = from_numpy_array[DType.float64](jz_a)
    var zmom = from_numpy_array[DType.float64](zmom_a)
    var ztht = from_numpy_array[DType.float64](ztht_a)
    var z_m_ref = from_numpy_array[DType.float64](zm_a)
    var z_t_ref = from_numpy_array[DType.float64](zt_a)
    var idz_m = from_numpy_array[DType.float64](idz_a)
    fislh_vertical_metrics_core(
        jx, jy, ijz, logjz, ix, iy, iz, jz,
        zmom, ztht, z_m_ref, z_t_ref, idz_m,
        nk, nj, ni, inv_dx, inv_dy,
    )
    return PythonObject(None)
