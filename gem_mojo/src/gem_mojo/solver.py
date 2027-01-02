"""Phase 3 Python API for the FISL-P 3D Helmholtz solver (SOL).

Solves (nabla_H^2 + L_z) P = rhs_sol on a doubly-periodic Cartesian C-grid
in canonical C-order (nk, nj, ni), matching:
  - src/gemdyn/src/base/matvec_p.F90
  - src/gemdyn/src/base/sol_direct.F90
  - src/gemdyn/src/base/sol_fgmres.F90
  - src/gemdyn/src/base/pre_jacobi_hlt.F90
  - validation/gem_val/canonical/fislp_step.py

Mojo kernels in gem_mojo_kernels.solver are used when the extension is loaded
and the Step-2 registry exports matvec_p_periodic / thomas_batch_y. Otherwise
the float64 NumPy paths below are used (Windows authoring, pre-registration).
"""

from __future__ import annotations

from typing import Any, Callable, Optional, Union

import numpy as np

from ._mojo import mojo_available

Array = np.ndarray
MatvecFn = Callable[[Array], Array]
PrecondFn = Callable[[Array], Array]
LzLike = Union[Array, Any]


def _lz_matrix(vops_or_lz: LzLike) -> Array:
    if hasattr(vops_or_lz, "lz_matrix"):
        lz = np.asarray(vops_or_lz.lz_matrix, dtype=np.float64)
    else:
        lz = np.asarray(vops_or_lz, dtype=np.float64)
    if lz.ndim != 2 or lz.shape[0] != lz.shape[1]:
        raise ValueError(f"L_z must be square (nk, nk), got shape {lz.shape}")
    return np.ascontiguousarray(lz)


def _as_f64_3d(arr: Array, name: str) -> Array:
    out = np.ascontiguousarray(arr, dtype=np.float64)
    if out.ndim != 3:
        raise ValueError(f"{name} must be 3D (nk, nj, ni), got shape {out.shape}")
    return out


def _lz_gemv(lz: Array, field: Array) -> Array:
    """Apply (nk, nk) L_z independently at every horizontal column of field via BLAS matmul."""
    nk, nj, ni = field.shape
    return (lz @ field.reshape(nk, nj * ni)).reshape(nk, nj, ni)


def _mode_gemv(evec: Array, field: Array) -> Array:
    """Apply (nk, nk) vertical eigenvectors to a (nk, nj, ni) field via BLAS matmul."""
    nk, nj, ni = field.shape
    return (evec @ field.reshape(nk, nj * ni)).reshape(nk, nj, ni)


def _kernel(name: str) -> Optional[Any]:
    if not mojo_available():
        return None
    try:
        from ._mojo import get_kernels

        kernels = get_kernels()
    except ImportError:
        return None
    fn = getattr(kernels, name, None)
    return fn


def _matvec_p_numpy(p: Array, lz: Array, inv_dx: float, inv_dy: float) -> Array:
    lap_x = (np.roll(p, -1, axis=-1) - 2.0 * p + np.roll(p, 1, axis=-1)) * (inv_dx * inv_dx)
    lap_y = (np.roll(p, -1, axis=-2) - 2.0 * p + np.roll(p, 1, axis=-2)) * (inv_dy * inv_dy)
    return lap_x + lap_y + _lz_gemv(lz, p)


def matvec_p(
    p: Array,
    vops_or_lz: LzLike,
    inv_dx: float,
    inv_dy: float,
    out: Optional[Array] = None,
) -> Array:
    """Apply the fused 7-point Helmholtz operator (nabla_H^2 + L_z) P.

    Periodic wrap on a Cartesian C-grid. Accumulates in float64.
    """
    p64 = _as_f64_3d(p, "p")
    lz = _lz_matrix(vops_or_lz)
    nk, nj, ni = p64.shape
    if lz.shape[0] != nk:
        raise ValueError(f"L_z nk={lz.shape[0]} does not match p nk={nk}")

    ap = out if out is not None else np.empty_like(p64)
    ap64 = np.ascontiguousarray(ap, dtype=np.float64)
    kern = _kernel("matvec_p_periodic")
    if kern is not None:
        kern(ap64, p64, lz, (nk, nj, ni, float(inv_dx), float(inv_dy)))
        if out is not None and ap is not ap64:
            np.copyto(out, ap64)
            return out
        return ap64

    result = _matvec_p_numpy(p64, lz, float(inv_dx), float(inv_dy))
    if out is not None:
        np.copyto(out, result)
        return out
    return result


def _thomas_line_numpy(
    a: Array, b: Array, c: Array, d: Array, cyclic: bool
) -> Array:
    """Solve one tridiagonal (or cyclic tridiagonal) system in float64."""
    n = int(b.shape[0])
    if n == 1:
        return np.array([d[0] / b[0]], dtype=np.float64)

    if not cyclic:
        cp = np.empty(n, dtype=np.float64)
        dp = np.empty(n, dtype=np.float64)
        cp[0] = c[0] / b[0]
        dp[0] = d[0] / b[0]
        for j in range(1, n):
            denom = b[j] - a[j] * cp[j - 1]
            cp[j] = (c[j] / denom) if j < n - 1 else 0.0
            dp[j] = (d[j] - a[j] * dp[j - 1]) / denom
        x = np.empty(n, dtype=np.float64)
        x[-1] = dp[-1]
        for j in range(n - 2, -1, -1):
            x[j] = dp[j] - cp[j] * x[j + 1]
        return x

    a_wrap = float(a[0])
    c_wrap = float(c[-1])
    gamma = -float(b[0])
    if gamma == 0.0:
        gamma = -1.0
    bb = np.array(b, dtype=np.float64, copy=True)
    bb[0] = b[0] - gamma
    bb[-1] = b[-1] - a_wrap * c_wrap / gamma

    aa = np.array(a, dtype=np.float64, copy=True)
    cc = np.array(c, dtype=np.float64, copy=True)
    aa[0] = 0.0
    cc[-1] = 0.0
    y = _thomas_line_numpy(aa, bb, cc, d, cyclic=False)
    u = np.zeros(n, dtype=np.float64)
    u[0] = gamma
    u[-1] = c_wrap
    z = _thomas_line_numpy(aa, bb, cc, u, cyclic=False)
    scale = (y[0] + (a_wrap / gamma) * y[-1]) / (1.0 + z[0] + (a_wrap / gamma) * z[-1])
    return y - scale * z


def _thomas_batch_y_numpy(
    rhs: Array, a: Array, b: Array, c: Array, cyclic: bool
) -> Array:
    nk, nj, ni = rhs.shape
    sol = np.empty_like(rhs)
    for k in range(nk):
        for i in range(ni):
            sol[k, :, i] = _thomas_line_numpy(
                a[k, :, i], b[k, :, i], c[k, :, i], rhs[k, :, i], cyclic
            )
    return sol


def thomas_batch_y(
    rhs: Array,
    a: Array,
    b: Array,
    c: Array,
    cyclic: bool = False,
    out: Optional[Array] = None,
) -> Array:
    """Batched tridiagonal Thomas solve along axis j, independent in (k, i).

    Arrays are (nk, nj, ni) float64. Set cyclic=True for periodic wrap.
    """
    rhs64 = _as_f64_3d(rhs, "rhs")
    a64 = _as_f64_3d(a, "a")
    b64 = _as_f64_3d(b, "b")
    c64 = _as_f64_3d(c, "c")
    if not (a64.shape == b64.shape == c64.shape == rhs64.shape):
        raise ValueError("rhs, a, b, c must share shape (nk, nj, ni)")

    nk, nj, ni = rhs64.shape
    sol = out if out is not None else np.empty_like(rhs64)
    sol64 = np.ascontiguousarray(sol, dtype=np.float64)

    kern = _kernel("thomas_batch_y")
    if kern is not None:
        cp = np.empty_like(rhs64)
        dp = np.empty_like(rhs64)
        yv = np.empty_like(rhs64)
        zv = np.empty_like(rhs64)
        kern(
            sol64, rhs64, a64, b64, c64, cp, dp, yv, zv,
            (nk, nj, ni, 1 if cyclic else 0),
        )
        if out is not None and sol is not sol64:
            np.copyto(out, sol64)
            return out
        return sol64

    result = _thomas_batch_y_numpy(rhs64, a64, b64, c64, cyclic)
    if out is not None:
        np.copyto(out, result)
        return out
    return result


def _direct_fft(rhs: Array, vops: Any, inv_dx: float, inv_dy: float) -> Array:
    nk, nj, ni = rhs.shape
    rhs_hat = _mode_gemv(np.asarray(vops.left_evec, dtype=np.float64), rhs)
    rhs_fft = np.fft.fft2(rhs_hat, axes=(-2, -1))
    kx = 2.0 * np.pi * np.fft.fftfreq(ni)
    ky = 2.0 * np.pi * np.fft.fftfreq(nj)
    lam_x = 2.0 * (np.cos(kx) - 1.0) * (inv_dx * inv_dx)
    lam_y = 2.0 * (np.cos(ky) - 1.0) * (inv_dy * inv_dy)
    denom = (
        np.asarray(vops.eigenvalues, dtype=np.float64)[:, None, None]
        + lam_y[None, :, None]
        + lam_x[None, None, :]
    )
    p_hat = np.real(np.fft.ifft2(rhs_fft / denom, axes=(-2, -1)))
    return _mode_gemv(np.asarray(vops.right_evec, dtype=np.float64), p_hat)


def _direct_thomas(rhs: Array, vops: Any, inv_dx: float, inv_dy: float) -> Array:
    """Vertical eigenmodes + 1D FFT in x + cyclic Thomas in y (sol_direct)."""
    nk, nj, ni = rhs.shape
    left = np.asarray(vops.left_evec, dtype=np.float64)
    right = np.asarray(vops.right_evec, dtype=np.float64)
    evals = np.asarray(vops.eigenvalues, dtype=np.float64)
    rhs_hat = _mode_gemv(left, rhs)
    rhs_fx = np.fft.fft(rhs_hat, axis=-1)

    kx = 2.0 * np.pi * np.fft.fftfreq(ni)
    lam_x = 2.0 * (np.cos(kx) - 1.0) * (inv_dx * inv_dx)
    idy2 = inv_dy * inv_dy

    p_fx = np.empty_like(rhs_fx)
    a = np.full((1, nj, ni), idy2, dtype=np.float64)
    c = np.full((1, nj, ni), idy2, dtype=np.float64)
    for m in range(nk):
        b = np.broadcast_to(
            (evals[m] + lam_x - 2.0 * idy2)[None, None, :], (1, nj, ni)
        ).copy()
        yr = thomas_batch_y(np.real(rhs_fx[m])[None, :, :], a, b, c, cyclic=True)
        yi = thomas_batch_y(np.imag(rhs_fx[m])[None, :, :], a, b, c, cyclic=True)
        p_fx[m] = yr[0] + 1j * yi[0]

    p_hat = np.real(np.fft.ifft(p_fx, axis=-1))
    return _mode_gemv(right, p_hat)


def solve_helmholtz_direct(
    rhs_sol: Array,
    vops: Any,
    inv_dx: float,
    inv_dy: float,
    method: str = "fft",
) -> Array:
    """Direct 3D Helmholtz solve via vertical eigenmodes + 2D FFT or FFT/Thomas.

    method='fft' matches validation/gem_val/canonical/fislp_step.py.
    method='thomas' uses 1D FFT in x and cyclic Thomas in y (sol_direct).
    """
    rhs = _as_f64_3d(rhs_sol, "rhs_sol")
    key = method.lower()
    if key == "fft":
        return _direct_fft(rhs, vops, float(inv_dx), float(inv_dy))
    if key == "thomas":
        return _direct_thomas(rhs, vops, float(inv_dx), float(inv_dy))
    raise ValueError(f"Unknown direct solver method '{method}' (use 'fft' or 'thomas')")


def jacobi_preconditioner(
    vops_or_lz: LzLike,
    inv_dx: float,
    inv_dy: float,
) -> PrecondFn:
    """Point-Jacobi preconditioner using diag(L_z) - 2/dx^2 - 2/dy^2."""
    lz = _lz_matrix(vops_or_lz)
    diag_z = np.diag(lz).astype(np.float64, copy=False)
    diag = diag_z[:, None, None] - 2.0 * (inv_dx * inv_dx) - 2.0 * (inv_dy * inv_dy)
    diag = np.where(np.abs(diag) < 1e-30, 1.0, diag)

    def _apply(r: Array) -> Array:
        return np.asarray(r, dtype=np.float64) / diag

    return _apply


def _dot(a: Array, b: Array) -> float:
    return float(np.dot(np.ravel(a), np.ravel(b)))


def _norm(a: Array) -> float:
    return float(np.linalg.norm(np.ravel(a)))


def solve_helmholtz_fgmres(
    rhs: Array,
    matvec: Optional[MatvecFn] = None,
    preconditioner: Optional[PrecondFn] = None,
    x0: Optional[Array] = None,
    vops_or_lz: Optional[LzLike] = None,
    inv_dx: Optional[float] = None,
    inv_dy: Optional[float] = None,
    tol: float = 1e-10,
    restart: int = 40,
    max_iter: int = 400,
) -> Array:
    """Float64 Flexible GMRES for A x = rhs (sol_fgmres.F90).

    Accepts any matvec callable. If matvec is omitted, vops_or_lz, inv_dx and
    inv_dy must be provided and matvec_p is used. The optional preconditioner
    maps a residual-like vector to an approximate inverse action; FGMRES stores
    the preconditioned Arnoldi vectors separately from the Krylov basis.
    """
    b = _as_f64_3d(rhs, "rhs")
    if matvec is None:
        if vops_or_lz is None or inv_dx is None or inv_dy is None:
            raise ValueError("Provide matvec, or vops_or_lz with inv_dx and inv_dy")

        def matvec_default(p: Array) -> Array:
            return matvec_p(p, vops_or_lz, float(inv_dx), float(inv_dy))

        matvec = matvec_default

    x = np.zeros_like(b) if x0 is None else np.array(x0, dtype=np.float64, copy=True)
    bn = _norm(b)
    if bn == 0.0:
        return np.zeros_like(b)

    m = max(1, int(restart))
    n_max = max(1, int(max_iter))
    apply_m = preconditioner if preconditioner is not None else (lambda r: np.array(r, dtype=np.float64, copy=True))

    iters = 0
    while iters < n_max:
        r = b - matvec(x)
        beta = _norm(r)
        if beta <= tol * bn:
            return x

        V = np.zeros((m + 1,) + b.shape, dtype=np.float64)
        Z = np.zeros((m,) + b.shape, dtype=np.float64)
        H = np.zeros((m + 1, m), dtype=np.float64)
        cs = np.zeros(m, dtype=np.float64)
        sn = np.zeros(m, dtype=np.float64)
        g = np.zeros(m + 1, dtype=np.float64)
        V[0] = r / beta
        g[0] = beta

        j_done = 0
        for j in range(m):
            if iters >= n_max:
                break
            Z[j] = apply_m(V[j])
            w = np.array(matvec(Z[j]), dtype=np.float64, copy=True)
            for i in range(j + 1):
                H[i, j] = _dot(w, V[i])
                w -= H[i, j] * V[i]
            H[j + 1, j] = _norm(w)
            if H[j + 1, j] > 0.0:
                V[j + 1] = w / H[j + 1, j]

            for i in range(j):
                temp = cs[i] * H[i, j] + sn[i] * H[i + 1, j]
                H[i + 1, j] = -sn[i] * H[i, j] + cs[i] * H[i + 1, j]
                H[i, j] = temp

            denom = np.hypot(H[j, j], H[j + 1, j])
            if denom == 0.0:
                cs[j] = 1.0
                sn[j] = 0.0
            else:
                cs[j] = H[j, j] / denom
                sn[j] = H[j + 1, j] / denom
            H[j, j] = cs[j] * H[j, j] + sn[j] * H[j + 1, j]
            H[j + 1, j] = 0.0
            g[j + 1] = -sn[j] * g[j]
            g[j] = cs[j] * g[j]

            iters += 1
            j_done = j + 1
            if abs(g[j + 1]) <= tol * bn:
                break
            if H[j + 1, j] == 0.0 and abs(g[j + 1]) > tol * bn:
                # Happy breakdown: Krylov space exhausted.
                if abs(H[j, j]) == 0.0:
                    break

        if j_done == 0:
            return x

        y = np.zeros(j_done, dtype=np.float64)
        for i in range(j_done - 1, -1, -1):
            rhs_i = g[i]
            for k in range(i + 1, j_done):
                rhs_i -= H[i, k] * y[k]
            if H[i, i] == 0.0:
                y[i] = 0.0
            else:
                y[i] = rhs_i / H[i, i]

        for i in range(j_done):
            x = x + y[i] * Z[i]

        r = b - matvec(x)
        if _norm(r) <= tol * bn:
            return x

    return x


def helmholtz_relative_residual(
    p: Array,
    rhs: Array,
    vops_or_lz: LzLike,
    inv_dx: float,
    inv_dy: float,
) -> float:
    """Return ||A P - rhs||_2 / ||rhs||_2 in float64."""
    b = _as_f64_3d(rhs, "rhs")
    ap = matvec_p(p, vops_or_lz, inv_dx, inv_dy)
    bn = _norm(b)
    if bn == 0.0:
        return _norm(ap)
    return _norm(ap - b) / bn
