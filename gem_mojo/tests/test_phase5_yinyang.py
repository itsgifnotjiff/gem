"""Phase 5.1 Yin-Yang pilot exchange and 2x2 wind-rotation tests (YYG).

Analytical spherical-harmonic scalars and solid-body rotation winds are
sampled on both panels. The discrete oracle is GEM bicubic Lagrange exchange
(plus ``smat`` rotation for vectors) of those analytical samples. Continuum
interpolation error is checked separately and is O(dx^4).
"""

from __future__ import annotations

import numpy as np

from gem_mojo.yinyang import (
    YANG_POLE,
    YIN_POLE,
    YinYangStencils,
    build_yinyang_stencils,
    local_to_geographic,
    rotate_winds,
    yy_smat,
    yyg_blend,
    yyg_exchange_scalar,
    yyg_exchange_vector_uv,
)
from gem_val import StageName, evaluate_stage


def spherical_harmonic_scalar(lon_deg: np.ndarray, lat_deg: np.ndarray) -> np.ndarray:
    """Smooth real spherical harmonic combination Y_2^2 + 0.35 Y_1^0 + 0.2 Y_3^1."""
    lon = np.deg2rad(np.asarray(lon_deg, dtype=np.float64))
    lat = np.deg2rad(np.asarray(lat_deg, dtype=np.float64))
    clat = np.cos(lat)
    slat = np.sin(lat)
    y22 = clat * clat * np.cos(2.0 * lon)
    y10 = slat
    y31 = clat * (5.0 * slat * slat - 1.0) * np.cos(lon)
    return y22 + 0.35 * y10 + 0.2 * y31


def solid_body_winds_geographic(
    lon_deg: np.ndarray,
    lat_deg: np.ndarray,
    u0: float = 20.0,
    alpha_deg: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Williamson / solid-body rotation winds in the geographic frame."""
    lon = np.deg2rad(np.asarray(lon_deg, dtype=np.float64))
    lat = np.deg2rad(np.asarray(lat_deg, dtype=np.float64))
    alpha = np.deg2rad(alpha_deg)
    u = u0 * (np.cos(lat) * np.cos(alpha) + np.cos(lon) * np.sin(lat) * np.sin(alpha))
    v = -u0 * np.sin(lon) * np.sin(alpha)
    return u.astype(np.float64), v.astype(np.float64)


def _rotate_geo_to_yang(u_geo: np.ndarray, v_geo: np.ndarray, st: YinYangStencils) -> tuple[np.ndarray, np.ndarray]:
    """Map geographic winds into the Yang local tangent frame via smat."""
    nj, ni = st.nj, st.ni
    u_y = np.empty((nj, ni), dtype=np.float64)
    v_y = np.empty((nj, ni), dtype=np.float64)
    for j in range(nj):
        for i in range(ni):
            _, _, smat = yy_smat(float(st.x_axis[i]), float(st.y_axis[j]))
            u_y[j, i] = smat[0, 0] * u_geo[j, i] + smat[0, 1] * v_geo[j, i]
            v_y[j, i] = smat[1, 0] * u_geo[j, i] + smat[1, 1] * v_geo[j, i]
    return u_y, v_y


def _sample_scalar_panels(st: YinYangStencils, nk: int) -> np.ndarray:
    yin = spherical_harmonic_scalar(st.yin_lon, st.yin_lat)
    yang = spherical_harmonic_scalar(st.yang_lon, st.yang_lat)
    field = np.empty((2, nk, st.nj, st.ni), dtype=np.float64)
    for k in range(nk):
        scale = 1.0 + 0.05 * k
        field[0, k] = scale * yin
        field[1, k] = scale * yang
    return field


def _sample_wind_panels(st: YinYangStencils, nk: int, alpha_deg: float = 30.0) -> tuple[np.ndarray, np.ndarray]:
    u_yin, v_yin = solid_body_winds_geographic(st.yin_lon, st.yin_lat, alpha_deg=alpha_deg)
    u_geo_yang, v_geo_yang = solid_body_winds_geographic(st.yang_lon, st.yang_lat, alpha_deg=alpha_deg)
    u_yang, v_yang = _rotate_geo_to_yang(u_geo_yang, v_geo_yang, st)
    u = np.empty((2, nk, st.nj, st.ni), dtype=np.float64)
    v = np.empty((2, nk, st.nj, st.ni), dtype=np.float64)
    for k in range(nk):
        scale = 1.0 + 0.02 * k
        u[0, k] = scale * u_yin
        v[0, k] = scale * v_yin
        u[1, k] = scale * u_yang
        v[1, k] = scale * v_yang
    return u, v


def _corrupt_pilots(field: np.ndarray, st: YinYangStencils, fill: float = 0.0) -> np.ndarray:
    out = np.array(field, copy=True, dtype=np.float64)
    out[:, :, st.pilot_mask] = fill
    return out


def _pilot_values(field: np.ndarray, st: YinYangStencils) -> np.ndarray:
    vals = np.empty((st.n_pilt, field.shape[1]), dtype=np.float64)
    for p in range(st.n_pilt):
        vals[p] = field[int(st.pilt_dst_panel[p]), :, int(st.pilt_dst_j[p]), int(st.pilt_dst_i[p])]
    return vals


def _bicubic_ref_scalar(src: np.ndarray, st: YinYangStencils) -> np.ndarray:
    nk = src.shape[1]
    ref = np.empty((st.n_pilt, nk), dtype=np.float64)
    for p in range(st.n_pilt):
        sp = int(st.pilt_src_panel[p])
        i0 = int(st.pilt_src_i0[p])
        j0 = int(st.pilt_src_j0[p])
        wx = st.pilt_wx[p]
        wy = st.pilt_wy[p]
        for k in range(nk):
            acc = 0.0
            for jj in range(4):
                row = 0.0
                for ii in range(4):
                    row += float(wx[ii]) * float(src[sp, k, j0 + jj, i0 + ii])
                acc += float(wy[jj]) * row
            ref[p, k] = acc
    return ref


def _bicubic_ref_vector(u: np.ndarray, v: np.ndarray, st: YinYangStencils) -> tuple[np.ndarray, np.ndarray]:
    nk = u.shape[1]
    ru = np.empty((st.n_pilt, nk), dtype=np.float64)
    rv = np.empty((st.n_pilt, nk), dtype=np.float64)
    for p in range(st.n_pilt):
        sp = int(st.pilt_src_panel[p])
        i0 = int(st.pilt_src_i0[p])
        j0 = int(st.pilt_src_j0[p])
        wx = st.pilt_wx[p]
        wy = st.pilt_wy[p]
        s11 = float(st.pilt_s11[p])
        s12 = float(st.pilt_s12[p])
        s21 = float(st.pilt_s21[p])
        s22 = float(st.pilt_s22[p])
        for k in range(nk):
            uu = 0.0
            vv = 0.0
            for jj in range(4):
                row_u = 0.0
                row_v = 0.0
                for ii in range(4):
                    row_u += float(wx[ii]) * float(u[sp, k, j0 + jj, i0 + ii])
                    row_v += float(wx[ii]) * float(v[sp, k, j0 + jj, i0 + ii])
                uu += float(wy[jj]) * row_u
                vv += float(wy[jj]) * row_v
            ru[p, k] = s11 * uu + s12 * vv
            rv[p, k] = s21 * uu + s22 * vv
    return ru, rv


def test_smat_rotation_is_orthogonal_and_norm_preserving():
    st = build_yinyang_stencils(ni=36, nj=24, pil_w=3, pil_e=3, pil_s=3, pil_n=3)
    gram = np.empty(st.n_pilt, dtype=np.float64)
    det = np.empty(st.n_pilt, dtype=np.float64)
    rng = np.random.default_rng(2026)
    u = rng.normal(size=st.n_pilt)
    v = rng.normal(size=st.n_pilt)
    ur, vr = rotate_winds(u, v, st.pilt_s11, st.pilt_s12, st.pilt_s21, st.pilt_s22)
    for p in range(st.n_pilt):
        s = np.array(
            [[st.pilt_s11[p], st.pilt_s12[p]], [st.pilt_s21[p], st.pilt_s22[p]]],
            dtype=np.float64,
        )
        gram[p] = np.max(np.abs(np.einsum("ji,jk->ik", s, s) - np.eye(2)))
        det[p] = s[0, 0] * s[1, 1] - s[0, 1] * s[1, 0]
    n0 = np.sqrt(u * u + v * v)
    n1 = np.sqrt(ur * ur + vr * vr)
    rep = evaluate_stage(
        StageName.YYG.value,
        {
            "smat_gram_err": gram,
            "smat_det": det,
            "rotated_speed": n1,
        },
        {
            "smat_gram_err": np.zeros_like(gram),
            "smat_det": np.ones_like(det),
            "rotated_speed": n0,
        },
    )
    assert rep.passed, f"2x2 smat rotation failed YYG gate: {rep}"


def test_scalar_pilot_exchange_spherical_harmonic():
    nk = 4
    st = build_yinyang_stencils(ni=40, nj=28, pil_w=3, pil_e=3, pil_s=3, pil_n=3)
    analytic = _sample_scalar_panels(st, nk)
    corrupted = _corrupt_pilots(analytic, st, fill=0.0)
    exchanged = yyg_exchange_scalar(corrupted, st)
    ref = _bicubic_ref_scalar(analytic, st)
    cand = _pilot_values(exchanged, st)
    interior = ~st.pilot_mask
    rep = evaluate_stage(
        StageName.YYG.value,
        {
            "pilt_scalar": cand,
            "yin_interior": exchanged[0][:, interior],
            "yang_interior": exchanged[1][:, interior],
        },
        {
            "pilt_scalar": ref,
            "yin_interior": analytic[0][:, interior],
            "yang_interior": analytic[1][:, interior],
        },
    )
    assert rep.passed, f"Scalar Yin-Yang pilot exchange failed YYG gate: {rep}"

    continuum = np.empty_like(ref)
    for p in range(st.n_pilt):
        panel = int(st.pilt_dst_panel[p])
        j = int(st.pilt_dst_j[p])
        i = int(st.pilt_dst_i[p])
        lon = st.yin_lon[j, i] if panel == 0 else st.yang_lon[j, i]
        lat = st.yin_lat[j, i] if panel == 0 else st.yang_lat[j, i]
        for k in range(nk):
            continuum[p, k] = (1.0 + 0.05 * k) * spherical_harmonic_scalar(lon, lat)
    l2 = float(np.sqrt(np.mean((cand - continuum) ** 2)))
    assert l2 < 5.0e-3, f"Cubic SH interpolation error too large: L2={l2:.3e}"


def test_vector_pilot_exchange_solid_body_winds():
    nk = 3
    st = build_yinyang_stencils(ni=40, nj=28, pil_w=3, pil_e=3, pil_s=3, pil_n=3)
    u_an, v_an = _sample_wind_panels(st, nk, alpha_deg=25.0)
    u_ex, v_ex = yyg_exchange_vector_uv(_corrupt_pilots(u_an, st), _corrupt_pilots(v_an, st), st)
    ru, rv = _bicubic_ref_vector(u_an, v_an, st)
    cu = _pilot_values(u_ex, st)
    cv = _pilot_values(v_ex, st)
    speed_c = np.sqrt(cu * cu + cv * cv)
    speed_r = np.sqrt(ru * ru + rv * rv)
    interior = ~st.pilot_mask
    rep = evaluate_stage(
        StageName.YYG.value,
        {
            "pilt_u": cu,
            "pilt_v": cv,
            "pilt_speed": speed_c,
            "u_yin_interior": u_ex[0][:, interior],
            "v_yang_interior": v_ex[1][:, interior],
        },
        {
            "pilt_u": ru,
            "pilt_v": rv,
            "pilt_speed": speed_r,
            "u_yin_interior": u_an[0][:, interior],
            "v_yang_interior": v_an[1][:, interior],
        },
    )
    assert rep.passed, f"Vector Yin-Yang pilot exchange failed YYG gate: {rep}"


def test_scalar_blend_recovers_analytical_overlap():
    nk = 2
    st = build_yinyang_stencils(ni=36, nj=24, pil_w=3, pil_e=3, pil_s=3, pil_n=3)
    analytic = _sample_scalar_panels(st, nk)
    filled = yyg_exchange_scalar(_corrupt_pilots(analytic, st), st)
    blended = yyg_blend(filled, st)
    ref = np.array(filled, copy=True)
    for p in range(st.n_blen):
        dp = int(st.blen_dst_panel[p])
        dj = int(st.blen_dst_j[p])
        di = int(st.blen_dst_i[p])
        sp = int(st.blen_src_panel[p])
        i0 = int(st.blen_src_i0[p])
        j0 = int(st.blen_src_j0[p])
        wx = st.blen_wx[p]
        wy = st.blen_wy[p]
        for k in range(nk):
            other = 0.0
            for jj in range(4):
                row = 0.0
                for ii in range(4):
                    row += float(wx[ii]) * float(filled[sp, k, j0 + jj, i0 + ii])
                other += float(wy[jj]) * row
            ref[dp, k, dj, di] = 0.5 * filled[dp, k, dj, di] + 0.5 * other
    blend_vals = np.empty((st.n_blen, nk), dtype=np.float64)
    blend_ref = np.empty((st.n_blen, nk), dtype=np.float64)
    for p in range(st.n_blen):
        blend_vals[p] = blended[int(st.blen_dst_panel[p]), :, int(st.blen_dst_j[p]), int(st.blen_dst_i[p])]
        blend_ref[p] = ref[int(st.blen_dst_panel[p]), :, int(st.blen_dst_j[p]), int(st.blen_dst_i[p])]
    rep = evaluate_stage(
        StageName.YYG.value,
        {"blend_scalar": blend_vals, "full_scalar": blended},
        {"blend_scalar": blend_ref, "full_scalar": ref},
    )
    assert rep.passed, f"Yin-Yang scalar blend failed YYG gate: {rep}"
    assert st.n_blen > 0, "Expected a non-empty Yin-Yang overlap blend stencil."


def test_aether_yang_pole_matches_smat_centres():
    yin_lon, yin_lat = local_to_geographic(np.array([180.0]), np.array([0.0]), YIN_POLE)
    yang_lon, yang_lat = local_to_geographic(np.array([180.0]), np.array([0.0]), YANG_POLE)
    lon_s, lat_s, _ = yy_smat(180.0, 0.0)
    dlon_yin = abs(((float(yin_lon[0]) - 180.0 + 180.0) % 360.0) - 180.0)
    dlon_yang = abs(((float(yang_lon[0]) - 0.0 + 180.0) % 360.0) - 180.0)
    dlon_smat = abs(((lon_s - 0.0 + 180.0) % 360.0) - 180.0)
    rep = evaluate_stage(
        StageName.YYG.value,
        {
            "yin_centre_lat": np.array([float(yin_lat[0])]),
            "yin_centre_dlon": np.array([dlon_yin]),
            "yang_centre_lat": np.array([float(yang_lat[0])]),
            "yang_centre_dlon": np.array([dlon_yang]),
            "smat_centre_lat": np.array([lat_s]),
            "smat_centre_dlon": np.array([dlon_smat]),
        },
        {
            "yin_centre_lat": np.array([0.0]),
            "yin_centre_dlon": np.array([0.0]),
            "yang_centre_lat": np.array([0.0]),
            "yang_centre_dlon": np.array([0.0]),
            "smat_centre_lat": np.array([0.0]),
            "smat_centre_dlon": np.array([0.0]),
        },
    )
    assert rep.passed, f"Aether Yang pole / smat centre mismatch: {rep}"
