"""Phase 2 Semi-Lagrangian Advection (ADZ) & Bermejo-Conde verification tests."""

import numpy as np

import gem_mojo as gm
from gem_val import StageName, compute_conservation_metrics, evaluate_stage


def test_tricubic_exact_cubic_polynomial_reproduction_nonuniform_z():
    """Any 3D degree-<=3 polynomial on a stretched vertical grid must reproduce to <1e-12."""
    nk, nj, ni = 14, 16, 20
    hx, hy = 3, 3
    nj_ext, ni_ext = nj + 2 * hy, ni + 2 * hx

    # Non-uniform stretched vertical coordinate (like FISL-P zeta = ln(pi*))
    z_lev = np.log(np.geomspace(1e-2, 1.0, nk))
    x_ext = np.arange(ni_ext, dtype=np.float64)
    y_ext = np.arange(nj_ext, dtype=np.float64)
    zz, yy, xx = np.meshgrid(z_lev, y_ext, x_ext, indexing="ij")

    def poly(x: np.ndarray, y: np.ndarray, z: np.ndarray) -> np.ndarray:
        return (
            1.5
            + 0.2 * x - 0.1 * y + 0.3 * z
            + 0.01 * x * x - 0.02 * x * y + 0.03 * y * z
            - 0.0005 * x**3 + 0.0004 * y**3 + 0.02 * z**3
        )

    src = poly(xx, yy, zz)

    # Evaluate at interior departure points (where z is strictly in cubic range [1, nk-3])
    rng = np.random.default_rng(2026)
    px = rng.uniform(hx + 0.1, hx + ni - 1.1, (nk, nj, ni))
    py = rng.uniform(hy + 0.1, hy + nj - 1.1, (nk, nj, ni))
    pz = rng.uniform(1.05, nk - 2.05, (nk, nj, ni))

    iz = np.floor(pz).astype(int)
    tz = pz - iz
    z_phys = z_lev[iz] + tz * (z_lev[iz + 1] - z_lev[iz])
    expected = poly(px, py, z_phys)

    got = gm.advect_fields_tricubic(src, px, py, pz, z_lev)
    rep = evaluate_stage(StageName.ADZ.value, {"poly3": got}, {"poly3": expected})
    assert rep.passed, f"Cubic polynomial reproduction failed: {rep}"


def test_batched_tricubic_matches_single_field_bit_for_bit():
    nk, nj, ni = 10, 12, 14
    hx, hy = 2, 2
    z_lev = np.linspace(0.0, 1.0, nk)
    rng = np.random.default_rng(7)
    stack = rng.normal(0.0, 1.0, (4, nk, nj + 2 * hy, ni + 2 * hx))
    px = rng.uniform(hx + 0.2, hx + ni - 1.2, (nk, nj, ni))
    py = rng.uniform(hy + 0.2, hy + nj - 1.2, (nk, nj, ni))
    pz = rng.uniform(0.2, nk - 1.2, (nk, nj, ni))

    batched = gm.advect_fields_tricubic(stack, px, py, pz, z_lev)
    for m in range(4):
        single = gm.advect_fields_tricubic(stack[m], px, py, pz, z_lev)
        np.testing.assert_array_equal(batched[m], single)


def test_solid_body_periodic_advection_cfl_gt_1():
    """Advect a smooth 3D Gaussian bell at CFL = 2.5 across one full revolution."""
    nk, nj, ni = 12, 32, 32
    hx, hy = 5, 5  # wide enough for CFL=2.5 + 2-cell cubic stencil
    z_lev = np.linspace(0.0, 10000.0, nk)
    vs = gm.build_vsearch_table(z_lev)

    # Uniform constant flow: 2.5 grid cells per step in x, 1.0 cell per step in y
    dx = 1000.0
    dt = 100.0
    u_val = 2.5 * dx / dt
    v_val = 1.0 * dx / dt

    u = np.full((nk, nj, ni), u_val, dtype=np.float64)
    v = np.full((nk, nj, ni), v_val, dtype=np.float64)
    w = np.zeros((nk, nj, ni), dtype=np.float64)
    u_ext = gm.pad_periodic_halo(u, hx, hy)
    v_ext = gm.pad_periodic_halo(v, hx, hy)
    w_ext = gm.pad_periodic_halo(w, hx, hy)

    # Smooth periodic Gaussian bell
    jj, ii = np.meshgrid(np.arange(nj, dtype=np.float64), np.arange(ni, dtype=np.float64), indexing="ij")
    r2 = ((ii - ni / 2.0) / 5.0) ** 2 + ((jj - nj / 2.0) / 5.0) ** 2
    q0 = np.broadcast_to(np.exp(-r2)[None, :, :], (nk, nj, ni)).copy()

    # 32 steps at (2.5, 1.0) cells/step = (80, 32) cells -> exact integer periodic wrap?
    # 80 = 2.5 * 32, so 64 steps = (160, 64) = (5*ni, 2*nj) -> exact return to start!
    q = q0.copy()
    coords = gm.compute_trajectories(
        u, v, w, u_ext, v_ext, w_ext, vs,
        hx=hx, hy=hy, dt=dt, inv_dx=1.0 / dx, inv_dy=1.0 / dx, n_iter=2,
    )
    for _ in range(64):
        q_ext = gm.pad_periodic_halo(q, hx, hy)
        q = gm.advect_fields_tricubic(q_ext, coords.px_m, coords.py_m, coords.pz_m, z_lev)

    # After 5 full revolutions at CFL=2.5, cubic SL should preserve shape tightly
    l2_rel = float(np.linalg.norm(q - q0) / np.linalg.norm(q0))
    assert l2_rel < 0.05


def test_bermejo_conde_conservation_and_monotonicity():
    """Sharp tracer plume advected with mono=True + Bermejo-Conde conserves mass < 1e-14."""
    nk, nj, ni = 10, 24, 24
    hx, hy = 4, 4
    z_lev = np.log(np.geomspace(1e-2, 1.0, nk))
    vs = gm.build_vsearch_table(z_lev)

    dx, dt = 1000.0, 100.0
    u = np.full((nk, nj, ni), 1.35 * dx / dt, dtype=np.float64)
    v = np.full((nk, nj, ni), 0.75 * dx / dt, dtype=np.float64)
    w = np.zeros((nk, nj, ni), dtype=np.float64)

    coords = gm.compute_trajectories(
        u, v, w,
        gm.pad_periodic_halo(u, hx, hy),
        gm.pad_periodic_halo(v, hx, hy),
        gm.pad_periodic_halo(w, hx, hy),
        vs, hx=hx, hy=hy, dt=dt, inv_dx=1.0 / dx, inv_dy=1.0 / dx,
        compute_staggered_uv=False,
    )

    # Sharp top-hat / slotted cylinder tracer (would normally produce strong undershoots!)
    jj, ii = np.meshgrid(np.arange(nj), np.arange(ni), indexing="ij")
    q0 = np.where((ii >= 8) & (ii <= 15) & (jj >= 8) & (jj <= 15), 1.0, 0.0).astype(np.float64)
    q0 = np.broadcast_to(q0[None, :, :], (nk, nj, ni)).copy()

    air_mass = np.ones((nk, nj, ni), dtype=np.float64)
    area_mask = np.ones((nj, ni), dtype=np.float64)
    ps = np.full((nj, ni), 100000.0, dtype=np.float64)

    q = q0.copy()
    for _ in range(10):
        q = gm.advect_tracers_conservative(
            gm.pad_periodic_halo(q, hx, hy),
            tracer_prev_interior=q,
            air_mass_prev=air_mass,
            air_mass_curr=air_mass,
            area_mask=area_mask,
            px=coords.px_m, py=coords.py_m, pz=coords.pz_m,
            z_levels=z_lev,
            mono=True, conserve="BC", min_val=0.0,
        )

    cons = compute_conservation_metrics(
        ps_initial=ps, ps_final=ps, area_mask=area_mask,
        tracers_initial={"SO2": q0}, tracers_final={"SO2": q},
    )
    assert cons.tracer_mass_rel_drifts["SO2"] < 1e-14
    assert cons.tracer_negativity_violations["SO2"] == 0
    assert float(np.min(q)) >= 0.0
