# Mojo 1.2 / MAX 26.7 kernels for the FISL-P 3D Helmholtz solver (SOL):
#   - py_matvec_p_periodic : fused 7-point (nabla_H^2 + L_z) P   (matvec_p.F90)
#   - py_thomas_batch_y    : batched tridiagonal Thomas solve in y
#                            (sol_direct / pre_jacobi_hlt Thomas stage)
#
# Memory layout: row-major (nk, nj, ni), float64 accumulation throughout.
# Parallelization: max.algorithm.parallelize over j (matvec) or (k, i) (Thomas),
# with worker count capped by _effective_workers() (OMP_NUM_THREADS on PBS).

from std.algorithm import vectorize
from std.math import max, min
from max.algorithm import parallelize
from std.python import PythonObject
from std.python.numpy import from_numpy_array
from gem_mojo_kernels.common import (
    SIMD_F64,
    _effective_workers,
    _idx3,
    _flat_numpy,
)


def py_matvec_p_periodic(
    ap_arr: PythonObject,
    p_arr: PythonObject,
    lz_arr: PythonObject,
    meta: PythonObject,
) raises -> PythonObject:
    """Apply discrete (nabla_H^2 + L_z) P on a doubly-periodic C-grid.

    Horizontal 5-point Laplacian uses periodic wrap in i and j.
    Vertical L_z is the (nk, nk) operator from set_oprz. Parallelizes over
    (k, j) rows with SIMD vectorize along contiguous unit-stride i, peeling
    periodic i=0 and i=ni-1 boundaries and skipping exact zeros in L_z.

    meta = (nk, nj, ni, inv_dx, inv_dy)
    """
    var nk = Int(py=meta[0])
    var nj = Int(py=meta[1])
    var ni = Int(py=meta[2])
    var inv_dx = Float64(py=meta[3])
    var inv_dy = Float64(py=meta[4])
    var idx2 = inv_dx * inv_dx
    var idy2 = inv_dy * inv_dy

    var ap_o = _flat_numpy(ap_arr)
    var p_o = _flat_numpy(p_arr)
    var lz_o = _flat_numpy(lz_arr)

    var ap = from_numpy_array[DType.float64](ap_o)
    var p = from_numpy_array[DType.float64](p_o)
    var lz = from_numpy_array[DType.float64](lz_o)

    var ap_p = ap.unsafe_ptr()
    var p_p = p.unsafe_ptr()
    var lz_p = lz.unsafe_ptr()

    var total = nk * nj
    var nworkers = min(_effective_workers(), max(1, total))
    var plane = nj * ni

    def row_work(wid: Int) {
        imm ap_p, imm p_p, imm lz_p,
        imm nk, imm nj, imm ni, imm plane, imm total, imm nworkers,
        imm idx2, imm idy2
    }:
        var chunk = (total + nworkers - 1) // nworkers
        var start = wid * chunk
        var end = min(start + chunk, total)
        for idx in range(start, end):
            var k = idx // nj
            var j = idx - k * nj
            var jm = nj - 1 if j == 0 else j - 1
            var jp = 0 if j == nj - 1 else j + 1
            var row_off = j * ni
            var row_base = k * plane + row_off
            var jm_base = k * plane + jm * ni
            var jp_base = k * plane + jp * ni
            var lz_row = k * nk

            if ni == 1:
                var pc = p_p[unsafe_offset=row_base]
                var lap_y = (
                    p_p[unsafe_offset=jp_base]
                    - Float64(2.0) * pc
                    + p_p[unsafe_offset=jm_base]
                ) * idy2
                var acc = lap_y
                for m in range(nk):
                    var lkm = lz_p[unsafe_offset=lz_row + m]
                    if lkm != Float64(0.0):
                        acc += lkm * p_p[unsafe_offset=m * plane + row_off]
                ap_p[unsafe_offset=row_base] = acc
                continue

            # Peel i = 0 (periodic wrap im = ni - 1)
            var pc0 = p_p[unsafe_offset=row_base]
            var acc0 = (
                (p_p[unsafe_offset=row_base + 1] - Float64(2.0) * pc0 + p_p[unsafe_offset=row_base + ni - 1]) * idx2
                + (p_p[unsafe_offset=jp_base] - Float64(2.0) * pc0 + p_p[unsafe_offset=jm_base]) * idy2
            )
            for m in range(nk):
                var lkm = lz_p[unsafe_offset=lz_row + m]
                if lkm != Float64(0.0):
                    acc0 += lkm * p_p[unsafe_offset=m * plane + row_off]
            ap_p[unsafe_offset=row_base] = acc0

            # Interior i in [1, ni - 1): unit-stride SIMD vectorize
            if ni > 2:
                var ap_w = ap_p

                def vec_body[w: Int](ii: Int) {
                    mut ap_w, imm p_p, imm lz_p,
                    imm row_base, imm jm_base, imm jp_base, imm row_off,
                    imm plane, imm lz_row, imm nk, imm idx2, imm idy2
                }:
                    var i = 1 + ii
                    var pc = p_p.unsafe_load[width=w](row_base + i)
                    var two = SIMD[DType.float64, w](2.0)
                    var lap_x = (
                        p_p.unsafe_load[width=w](row_base + i + 1)
                        - two * pc
                        + p_p.unsafe_load[width=w](row_base + i - 1)
                    ) * SIMD[DType.float64, w](idx2)
                    var lap_y = (
                        p_p.unsafe_load[width=w](jp_base + i)
                        - two * pc
                        + p_p.unsafe_load[width=w](jm_base + i)
                    ) * SIMD[DType.float64, w](idy2)
                    var acc = lap_x + lap_y
                    for m in range(nk):
                        var lkm = lz_p[unsafe_offset=lz_row + m]
                        if lkm != Float64(0.0):
                            acc += SIMD[DType.float64, w](lkm) * p_p.unsafe_load[width=w](
                                m * plane + row_off + i
                            )
                    ap_w.unsafe_store(row_base + i, acc)

                vectorize[SIMD_F64](ni - 2, vec_body)

            # Peel i = ni - 1 (periodic wrap ip = 0)
            var il = ni - 1
            var pcl = p_p[unsafe_offset=row_base + il]
            var accl = (
                (p_p[unsafe_offset=row_base] - Float64(2.0) * pcl + p_p[unsafe_offset=row_base + il - 1]) * idx2
                + (p_p[unsafe_offset=jp_base + il] - Float64(2.0) * pcl + p_p[unsafe_offset=jm_base + il]) * idy2
            )
            for m in range(nk):
                var lkm = lz_p[unsafe_offset=lz_row + m]
                if lkm != Float64(0.0):
                    accl += lkm * p_p[unsafe_offset=m * plane + row_off + il]
            ap_p[unsafe_offset=row_base + il] = accl

    parallelize(row_work, nworkers)
    var _keep = len(ap) + len(p) + len(lz)
    if _keep < 0:
        raise Error("py_matvec_p_periodic: impossible span length")
    return PythonObject(None)


def py_thomas_batch_y(
    sol_arr: PythonObject,
    rhs_arr: PythonObject,
    a_arr: PythonObject,
    b_arr: PythonObject,
    c_arr: PythonObject,
    cp_arr: PythonObject,
    dp_arr: PythonObject,
    y_arr: PythonObject,
    z_arr: PythonObject,
    meta: PythonObject,
) raises -> PythonObject:
    """Batched Thomas tridiagonal solve along y, independent for each (k, i).

    Primary arrays and workspace are (nk, nj, ni) float64, C-order.
    a[j] multiplies x[j-1]; c[j] multiplies x[j+1]; b[j] is the diagonal.
    For cyclic=1, a[:, 0, :] is the wrap coeff of x[nj-1] in row 0 and
    c[:, nj-1, :] is the wrap coeff of x[0] in row nj-1.

    Workspace: cp, dp hold the non-cyclic LU factors; y, z hold the two
    Sherman-Morrison solves when cyclic=1 (unused but must be allocated).

    meta = (nk, nj, ni, cyclic)
    """
    var nk = Int(py=meta[0])
    var nj = Int(py=meta[1])
    var ni = Int(py=meta[2])
    var cyclic = Int(py=meta[3]) != 0

    var sol_o = _flat_numpy(sol_arr)
    var rhs_o = _flat_numpy(rhs_arr)
    var a_o = _flat_numpy(a_arr)
    var b_o = _flat_numpy(b_arr)
    var c_o = _flat_numpy(c_arr)
    var cp_o = _flat_numpy(cp_arr)
    var dp_o = _flat_numpy(dp_arr)
    var y_o = _flat_numpy(y_arr)
    var z_o = _flat_numpy(z_arr)

    var sol = from_numpy_array[DType.float64](sol_o)
    var rhs = from_numpy_array[DType.float64](rhs_o)
    var a = from_numpy_array[DType.float64](a_o)
    var b = from_numpy_array[DType.float64](b_o)
    var c = from_numpy_array[DType.float64](c_o)
    var cp = from_numpy_array[DType.float64](cp_o)
    var dp = from_numpy_array[DType.float64](dp_o)
    var yv = from_numpy_array[DType.float64](y_o)
    var zv = from_numpy_array[DType.float64](z_o)

    var total = nk * ni
    var nworkers = min(_effective_workers(), max(1, total))

    def line_work(wid: Int) {
        imm sol, imm rhs, imm a, imm b, imm c, imm cp, imm dp, imm yv, imm zv,
        imm nk, imm nj, imm ni, imm nworkers, imm total, imm cyclic
    }:
        var chunk = (total + nworkers - 1) // nworkers
        var start = wid * chunk
        var end = min(start + chunk, total)
        for idx in range(start, end):
            var k = idx // ni
            var i = idx - k * ni
            if not cyclic:
                var b0 = b[_idx3(k, 0, i, nj, ni)]
                cp[_idx3(k, 0, i, nj, ni)] = c[_idx3(k, 0, i, nj, ni)] / b0
                dp[_idx3(k, 0, i, nj, ni)] = rhs[_idx3(k, 0, i, nj, ni)] / b0
                for j in range(1, nj):
                    var aj = a[_idx3(k, j, i, nj, ni)]
                    var bj = b[_idx3(k, j, i, nj, ni)]
                    var denom = bj - aj * cp[_idx3(k, j - 1, i, nj, ni)]
                    if j < nj - 1:
                        cp[_idx3(k, j, i, nj, ni)] = c[_idx3(k, j, i, nj, ni)] / denom
                    else:
                        cp[_idx3(k, j, i, nj, ni)] = Float64(0.0)
                    dp[_idx3(k, j, i, nj, ni)] = (
                        rhs[_idx3(k, j, i, nj, ni)]
                        - aj * dp[_idx3(k, j - 1, i, nj, ni)]
                    ) / denom
                sol[_idx3(k, nj - 1, i, nj, ni)] = dp[_idx3(k, nj - 1, i, nj, ni)]
                for j_rev in range(nj - 1):
                    var j = nj - 2 - j_rev
                    sol[_idx3(k, j, i, nj, ni)] = (
                        dp[_idx3(k, j, i, nj, ni)]
                        - cp[_idx3(k, j, i, nj, ni)] * sol[_idx3(k, j + 1, i, nj, ni)]
                    )
            else:
                var b0 = b[_idx3(k, 0, i, nj, ni)]
                var a_wrap = a[_idx3(k, 0, i, nj, ni)]
                var c_wrap = c[_idx3(k, nj - 1, i, nj, ni)]
                var gamma = -b0
                if gamma == Float64(0.0):
                    gamma = Float64(-1.0)
                var bb0 = b0 - gamma
                var bbn = b[_idx3(k, nj - 1, i, nj, ni)] - a_wrap * c_wrap / gamma

                # y = T^{-1} rhs with modified corners
                cp[_idx3(k, 0, i, nj, ni)] = c[_idx3(k, 0, i, nj, ni)] / bb0
                dp[_idx3(k, 0, i, nj, ni)] = rhs[_idx3(k, 0, i, nj, ni)] / bb0
                for j in range(1, nj):
                    var aj = a[_idx3(k, j, i, nj, ni)]
                    var bj = bbn if j == nj - 1 else b[_idx3(k, j, i, nj, ni)]
                    var denom = bj - aj * cp[_idx3(k, j - 1, i, nj, ni)]
                    if j < nj - 1:
                        cp[_idx3(k, j, i, nj, ni)] = c[_idx3(k, j, i, nj, ni)] / denom
                    else:
                        cp[_idx3(k, j, i, nj, ni)] = Float64(0.0)
                    dp[_idx3(k, j, i, nj, ni)] = (
                        rhs[_idx3(k, j, i, nj, ni)]
                        - aj * dp[_idx3(k, j - 1, i, nj, ni)]
                    ) / denom
                yv[_idx3(k, nj - 1, i, nj, ni)] = dp[_idx3(k, nj - 1, i, nj, ni)]
                for j_rev in range(nj - 1):
                    var j = nj - 2 - j_rev
                    yv[_idx3(k, j, i, nj, ni)] = (
                        dp[_idx3(k, j, i, nj, ni)]
                        - cp[_idx3(k, j, i, nj, ni)] * yv[_idx3(k, j + 1, i, nj, ni)]
                    )

                # z = T^{-1} u, u = [gamma, 0, ..., 0, c_wrap]
                dp[_idx3(k, 0, i, nj, ni)] = gamma / bb0
                for j in range(1, nj):
                    var aj = a[_idx3(k, j, i, nj, ni)]
                    var bj = bbn if j == nj - 1 else b[_idx3(k, j, i, nj, ni)]
                    var denom = bj - aj * cp[_idx3(k, j - 1, i, nj, ni)]
                    var uj = c_wrap if j == nj - 1 else Float64(0.0)
                    dp[_idx3(k, j, i, nj, ni)] = (
                        uj - aj * dp[_idx3(k, j - 1, i, nj, ni)]
                    ) / denom
                zv[_idx3(k, nj - 1, i, nj, ni)] = dp[_idx3(k, nj - 1, i, nj, ni)]
                for j_rev in range(nj - 1):
                    var j = nj - 2 - j_rev
                    zv[_idx3(k, j, i, nj, ni)] = (
                        dp[_idx3(k, j, i, nj, ni)]
                        - cp[_idx3(k, j, i, nj, ni)] * zv[_idx3(k, j + 1, i, nj, ni)]
                    )

                var y0 = yv[_idx3(k, 0, i, nj, ni)]
                var yn = yv[_idx3(k, nj - 1, i, nj, ni)]
                var z0 = zv[_idx3(k, 0, i, nj, ni)]
                var zn = zv[_idx3(k, nj - 1, i, nj, ni)]
                var scale = (y0 + (a_wrap / gamma) * yn) / (
                    Float64(1.0) + z0 + (a_wrap / gamma) * zn
                )
                for j in range(nj):
                    sol[_idx3(k, j, i, nj, ni)] = (
                        yv[_idx3(k, j, i, nj, ni)]
                        - scale * zv[_idx3(k, j, i, nj, ni)]
                    )

    parallelize(line_work, nworkers)
    return PythonObject(None)
