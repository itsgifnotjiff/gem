# Mojo 1.2 / MAX 26.7 kernels for the FISL-P 3D Helmholtz solver (SOL):
#   - py_matvec_p_periodic : fused 7-point (nabla_H^2 + L_z) P   (matvec_p.F90)
#   - py_thomas_batch_y    : batched tridiagonal Thomas solve in y
#                            (sol_direct / pre_jacobi_hlt Thomas stage)
#
# Memory layout: row-major (nk, nj, ni), float64 accumulation throughout.
# Parallelization: max.algorithm.parallelize over j (matvec) or (k, i) (Thomas),
# with worker count capped by _effective_workers() (OMP_NUM_THREADS on PBS).

from std.math import max, min
from max.algorithm import parallelize
from std.python import PythonObject
from std.python.numpy import from_numpy_array
from gem_mojo_kernels.common import _effective_workers, _idx3, _flat_numpy


def py_matvec_p_periodic(
    ap_arr: PythonObject,
    p_arr: PythonObject,
    lz_arr: PythonObject,
    meta: PythonObject,
) raises -> PythonObject:
    """Apply discrete (nabla_H^2 + L_z) P on a doubly-periodic C-grid.

    Horizontal 5-point Laplacian uses periodic wrap in i and j.
    Vertical L_z is the (nk, nk) operator from set_oprz, applied as a column
    GEMV so the fused stencil matches the canonical NumPy oracle.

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

    var nworkers = min(_effective_workers(), max(1, nj))

    def row_work(jid: Int) {
        imm ap, imm p, imm lz,
        imm nk, imm nj, imm ni, imm nworkers, imm idx2, imm idy2
    }:
        var chunk = (nj + nworkers - 1) // nworkers
        var j0 = jid * chunk
        var j1 = min(j0 + chunk, nj)
        for j in range(j0, j1):
            var jm = nj - 1 if j == 0 else j - 1
            var jp = 0 if j == nj - 1 else j + 1
            for i in range(ni):
                var im = ni - 1 if i == 0 else i - 1
                var ip = 0 if i == ni - 1 else i + 1
                for k in range(nk):
                    var pc = p[_idx3(k, j, i, nj, ni)]
                    var lap_x = (
                        p[_idx3(k, j, ip, nj, ni)]
                        - Float64(2.0) * pc
                        + p[_idx3(k, j, im, nj, ni)]
                    ) * idx2
                    var lap_y = (
                        p[_idx3(k, jp, i, nj, ni)]
                        - Float64(2.0) * pc
                        + p[_idx3(k, jm, i, nj, ni)]
                    ) * idy2
                    var lz_p = Float64(0.0)
                    var lz_row = k * nk
                    for m in range(nk):
                        lz_p += lz[lz_row + m] * p[_idx3(m, j, i, nj, ni)]
                    ap[_idx3(k, j, i, nj, ni)] = lap_x + lap_y + lz_p

    parallelize(row_work, nworkers)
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
