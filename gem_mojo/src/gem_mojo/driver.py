"""Phase 4.5 / 5.2 end-to-end FISL-P dynamical timestep driver.

Wires the Phase 1–5 Python APIs into the GEM ``dynstep`` / ``tstpdyn``
sequence (`dynstep.F90`, `tstpdyn.F90`):

    psadj_init
    -> outer Crank-Nicolson (Schm_itcn):
         RHS -> [ADZ] -> PRE -> inner (NLI -> SOL -> BAC) [-> Yin-Yang exchange]
         [hzd_momentum between CN iterations]
    -> [tracer SL + Bermejo-Conde]
    -> psadj_hlt
    -> hzd_main (del^{2n} + optional vertical sponge)
    -> yyg_blend

Sibling modules are imported directly so this file does not depend on
package-level ``gem_mojo.__init__`` registration (Batch 2 Step 2).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Optional

import numpy as np

from gem_mojo.advection import (
    VSearchTable,
    advect_fields_tricubic,
    advect_tracers_conservative,
    build_vsearch_table,
    compute_trajectories,
    pad_periodic_halo,
)
from gem_mojo.diffusion import (
    apply_horizontal_diffusion,
    apply_vertical_sponge,
    build_vspng_coefficients,
)
from gem_mojo.fislp import (
    FISLPState,
    fislp_bac,
    fislp_nli,
    fislp_pre,
    fislp_rhs,
)
from gem_mojo.psadj import PREF, apply_psadj, compute_dry_air_mass, psadj_init
from gem_mojo.solver import solve_helmholtz_direct, solve_helmholtz_fgmres
from gem_mojo.state import DynState
from gem_mojo.yinyang import (
    YinYangStencils,
    yyg_blend,
    yyg_blend_uv,
    yyg_exchange_scalar,
    yyg_exchange_vector_uv,
)

HelmholtzSolver = Callable[[np.ndarray, Any, float, float], np.ndarray]

_ADZ_HALO = 2


@dataclass
class DynStepConfig:
    """Timestep, solver, diffusion, conservation, and grid switches."""

    dt: float
    b_a: float = 0.6
    tstr: float = 240.0
    hydrostatic: bool = False
    schm_itcn: int = 2
    schm_itnlh: int = 2
    solver_mode: str = "direct"
    enable_advection: bool = False
    enable_hzd: bool = False
    hzd_pwr: int = 4
    hzd_lnr: float = 0.1
    vspng_nk: int = 0
    enable_psadj: bool = True
    is_yinyang: bool = False
    pref: float = PREF
    vspng_coeftop: float = 0.0


@dataclass
class StepDiagnostics:
    """Per-step conservation and amplitude diagnostics."""

    step: int
    dry_air_mass: float
    dry_air_mass_rel_drift: float
    max_abs_u: float
    max_abs_w: float
    t_min: float
    t_max: float
    extras: dict[str, float] = field(default_factory=dict)


def _c64(arr: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(arr, dtype=np.float64)


def _mojo_ready() -> bool:
    try:
        from gem_mojo._mojo import mojo_available

        return bool(mojo_available())
    except Exception:
        return False


def _is_dynstate(state: Any) -> bool:
    return isinstance(state, DynState)


def _copy_fislp(st: FISLPState) -> FISLPState:
    return FISLPState(
        u=_c64(st.u).copy(),
        v=_c64(st.v).copy(),
        w=_c64(st.w).copy(),
        t=_c64(st.t).copy(),
        zd=_c64(st.zd).copy(),
        s=_c64(st.s).copy(),
        sl=_c64(st.sl).copy(),
        q=_c64(st.q).copy(),
        fis0=_c64(st.fis0).copy(),
    )


def _to_fislp(state: Any) -> FISLPState:
    return FISLPState(
        u=_c64(state.u),
        v=_c64(state.v),
        w=_c64(state.w),
        t=_c64(state.t),
        zd=_c64(state.zd),
        s=_c64(state.s),
        sl=_c64(state.sl),
        q=_c64(state.q),
        fis0=_c64(state.fis0),
    )


def _from_fislp(template: Any, st: FISLPState, tracers: Optional[dict[str, np.ndarray]]) -> Any:
    if _is_dynstate(template):
        out_tr = {} if tracers is None else {k: _c64(v).copy() for k, v in tracers.items()}
        if tracers is None and getattr(template, "tracers", None):
            out_tr = {k: _c64(v).copy() for k, v in template.tracers.items()}
        return DynState(
            u=st.u.copy(),
            v=st.v.copy(),
            w=st.w.copy(),
            t=st.t.copy(),
            zd=st.zd.copy(),
            s=st.s.copy(),
            sl=st.sl.copy(),
            q=st.q.copy(),
            fis0=st.fis0.copy(),
            tracers=out_tr,
        )
    return _copy_fislp(st)


def _panel_state(st: FISLPState, p: int) -> FISLPState:
    return FISLPState(
        u=st.u[p],
        v=st.v[p],
        w=st.w[p],
        t=st.t[p],
        zd=st.zd[p],
        s=st.s[p],
        sl=st.sl[p],
        q=st.q[p],
        fis0=st.fis0[p],
    )


def _stack_panels(panels: list[FISLPState]) -> FISLPState:
    return FISLPState(
        u=np.stack([p.u for p in panels], axis=0),
        v=np.stack([p.v for p in panels], axis=0),
        w=np.stack([p.w for p in panels], axis=0),
        t=np.stack([p.t for p in panels], axis=0),
        zd=np.stack([p.zd for p in panels], axis=0),
        s=np.stack([p.s for p in panels], axis=0),
        sl=np.stack([p.sl for p in panels], axis=0),
        q=np.stack([p.q for p in panels], axis=0),
        fis0=np.stack([p.fis0 for p in panels], axis=0),
    )


def _default_solver(config: DynStepConfig) -> HelmholtzSolver:
    mode = str(config.solver_mode).lower()
    if mode in ("direct", "fft"):
        def _direct(rhs_sol: np.ndarray, vops: Any, inv_dx: float, inv_dy: float) -> np.ndarray:
            return solve_helmholtz_direct(rhs_sol, vops, inv_dx, inv_dy, method="fft")

        return _direct
    if mode in ("fgmres", "iterative", "iterative_3d"):
        def _fgmres(rhs_sol: np.ndarray, vops: Any, inv_dx: float, inv_dy: float) -> np.ndarray:
            return solve_helmholtz_fgmres(
                rhs_sol, vops_or_lz=vops, inv_dx=inv_dx, inv_dy=inv_dy
            )

        return _fgmres
    raise ValueError(f"Unknown solver_mode '{config.solver_mode}' (use 'direct' or 'fgmres')")


def _apply_phy_tendencies(
    rhs: dict[str, np.ndarray],
    phy_tendencies: Optional[dict[str, np.ndarray]],
    config: DynStepConfig,
) -> dict[str, np.ndarray]:
    """Add split physics tendencies with GEM coupling weights (fislp_rhs.F90)."""
    if not phy_tendencies:
        return rhs
    out = {k: np.array(v, dtype=np.float64, copy=True) for k, v in rhs.items()}
    b_a = float(config.b_a)
    cpl_m = float(phy_tendencies.get("cpl_m", phy_tendencies.get("phy_cplm", 0.0)))
    cpl_t = float(phy_tendencies.get("cpl_t", phy_tendencies.get("phy_cplt", 0.0)))
    wm = (1.0 - cpl_m) / b_a
    wt = (1.0 - cpl_t) / b_a
    if "u" in phy_tendencies or "uu" in phy_tendencies:
        fu = phy_tendencies.get("u", phy_tendencies.get("uu"))
        out["ru"] = out["ru"] + wm * _c64(fu)
    if "v" in phy_tendencies or "vv" in phy_tendencies:
        fv = phy_tendencies.get("v", phy_tendencies.get("vv"))
        out["rv"] = out["rv"] + wm * _c64(fv)
    if "t" in phy_tendencies or "tv" in phy_tendencies:
        ft = phy_tendencies.get("t", phy_tendencies.get("tv"))
        # Thermodynamic tendency enters as F_T / T; T is applied in _finish_thermo_tendency.
        out["_ft"] = _c64(ft)
        out["_wt"] = np.array(wt)
    if "w" in phy_tendencies:
        out["rw"] = out["rw"] + wm * _c64(phy_tendencies["w"])
    return out


def _finish_thermo_tendency(
    rhs: dict[str, np.ndarray],
    t_state: np.ndarray,
) -> dict[str, np.ndarray]:
    if "_ft" not in rhs:
        return rhs
    out = dict(rhs)
    ft = out.pop("_ft")
    wt = float(out.pop("_wt"))
    t64 = np.maximum(_c64(t_state), 1.0)
    out["rt"] = out["rt"] + wt * (ft / t64)
    return out


def _ensure_vsearch(vgrid: Any, vsearch: Optional[VSearchTable]) -> VSearchTable:
    if vsearch is not None:
        return vsearch
    z_lev = np.asarray(getattr(vgrid, "z_t", vgrid.z_m), dtype=np.float64).reshape(-1)
    # Thermo levels used by T/w/zd; drop unused trailing surface slot if present.
    nk = int(vgrid.nk)
    if z_lev.size > nk:
        z_lev = z_lev[:nk]
    return build_vsearch_table(z_lev)


def _advect_rhs_sl(
    rhs: dict[str, np.ndarray],
    st_arr: FISLPState,
    st_dep: FISLPState,
    vgrid: Any,
    vsearch: VSearchTable,
    config: DynStepConfig,
    inv_dx: float,
    inv_dy: float,
) -> dict[str, np.ndarray]:
    """Semi-Lagrangian interpolation of RHS fields at departure points."""
    hx = hy = _ADZ_HALO
    u_ext = pad_periodic_halo(st_dep.u, hx, hy)
    v_ext = pad_periodic_halo(st_dep.v, hx, hy)
    zd_ext = pad_periodic_halo(st_dep.zd, hx, hy)
    dep = compute_trajectories(
        st_arr.u,
        st_arr.v,
        st_arr.zd,
        u_ext,
        v_ext,
        zd_ext,
        vsearch,
        hx,
        hy,
        float(config.dt),
        float(inv_dx),
        float(inv_dy),
        b_a=float(config.b_a),
        n_iter=2,
        compute_staggered_uv=True,
    )
    z_lev = np.asarray(vsearch.z_levels, dtype=np.float64)
    out: dict[str, np.ndarray] = {}
    mapping = (
        ("ru", dep.px_u, dep.py_u, dep.pz_u),
        ("rv", dep.px_v, dep.py_v, dep.pz_v),
        ("rc", dep.px_m, dep.py_m, dep.pz_m),
        ("rt", dep.px_m, dep.py_m, dep.pz_m),
        ("rw", dep.px_m, dep.py_m, dep.pz_m),
        ("rf", dep.px_m, dep.py_m, dep.pz_m),
    )
    for key, px, py, pz in mapping:
        src = pad_periodic_halo(rhs[key], hx, hy)
        out[key] = advect_fields_tricubic(src, px, py, pz, z_lev)
    return out


def _maybe_advect_rhs(
    rhs: dict[str, np.ndarray],
    st_arr: FISLPState,
    st_dep: FISLPState,
    vgrid: Any,
    vsearch: Optional[VSearchTable],
    config: DynStepConfig,
    inv_dx: float,
    inv_dy: float,
) -> dict[str, np.ndarray]:
    if not config.enable_advection:
        return rhs
    if not _mojo_ready():
        # Windows / pre-registration: Eulerian limit (departure = arrival).
        return rhs
    vs = _ensure_vsearch(vgrid, vsearch)
    return _advect_rhs_sl(rhs, st_arr, st_dep, vgrid, vs, config, inv_dx, inv_dy)


def _tstpdyn_lam(
    st_guess: FISLPState,
    st_t1: FISLPState,
    vgrid: Any,
    vops: Any,
    inv_dx: float,
    inv_dy: float,
    config: DynStepConfig,
    solver: HelmholtzSolver,
    vsearch: Optional[VSearchTable],
    phy_tendencies: Optional[dict[str, np.ndarray]],
    recompute_rhs: bool,
    cached_orhs: Optional[dict[str, np.ndarray]],
    cached_pre: Optional[dict[str, np.ndarray]],
) -> tuple[FISLPState, dict[str, np.ndarray], dict[str, np.ndarray]]:
    if recompute_rhs or cached_orhs is None:
        orhs = fislp_rhs(
            st_t1, vgrid, vops, inv_dx, inv_dy,
            tstr=config.tstr, hydrostatic=config.hydrostatic,
        )
        orhs = _apply_phy_tendencies(orhs, phy_tendencies, config)
        orhs = _finish_thermo_tendency(orhs, st_t1.t)
    else:
        orhs = cached_orhs

    if cached_pre is None or recompute_rhs or config.enable_advection:
        rhs = _maybe_advect_rhs(
            orhs, st_guess, st_t1, vgrid, vsearch, config, inv_dx, inv_dy
        )
        pre_rhs = fislp_pre(rhs, st_t1.fis0, vgrid, vops, inv_dx, inv_dy, tstr=config.tstr)
    else:
        pre_rhs = cached_pre

    st0 = _copy_fislp(st_guess)
    for _ in range(int(config.schm_itnlh)):
        nl, rhs_sol = fislp_nli(
            st0, pre_rhs["rc"], vgrid, vops, inv_dx, inv_dy,
            tstr=config.tstr, hydrostatic=config.hydrostatic,
        )
        lhs_sol = solver(rhs_sol, vops, inv_dx, inv_dy)
        st0 = fislp_bac(
            lhs_sol, pre_rhs, nl, st_t1.sl, st_t1.fis0, vgrid, vops, inv_dx, inv_dy,
            tstr=config.tstr, hydrostatic=config.hydrostatic,
        )
    return st0, orhs, pre_rhs


def _yy_exchange_state(st: FISLPState, stencils: YinYangStencils) -> FISLPState:
    u, v = yyg_exchange_vector_uv(st.u, st.v, stencils)
    t = yyg_exchange_scalar(st.t, stencils)
    zd = yyg_exchange_scalar(st.zd, stencils)
    w = yyg_exchange_scalar(st.w, stencils)
    s = yyg_exchange_scalar(st.s[:, None, :, :], stencils)[:, 0]
    sl = yyg_exchange_scalar(st.sl[:, None, :, :], stencils)[:, 0]
    q = yyg_exchange_scalar(st.q, stencils)
    return FISLPState(u=u, v=v, w=w, t=t, zd=zd, s=s, sl=sl, q=q, fis0=st.fis0.copy())


def _yy_blend_state(st: FISLPState, stencils: YinYangStencils) -> FISLPState:
    u, v = yyg_blend_uv(st.u, st.v, stencils)
    t = yyg_blend(st.t, stencils)
    zd = yyg_blend(st.zd, stencils)
    w = yyg_blend(st.w, stencils)
    s = yyg_blend(st.s[:, None, :, :], stencils)[:, 0]
    sl = yyg_blend(st.sl[:, None, :, :], stencils)[:, 0]
    q = yyg_blend(st.q, stencils)
    return FISLPState(u=u, v=v, w=w, t=t, zd=zd, s=s, sl=sl, q=q, fis0=st.fis0.copy())


def _tstpdyn(
    st_guess: FISLPState,
    st_t1: FISLPState,
    vgrid: Any,
    vops: Any,
    inv_dx: float,
    inv_dy: float,
    config: DynStepConfig,
    solver: HelmholtzSolver,
    vsearch: Optional[VSearchTable],
    yyg_stencils: Optional[YinYangStencils],
    phy_tendencies: Optional[dict[str, np.ndarray]],
    recompute_rhs: bool,
    cached_orhs: Optional[Any],
    cached_pre: Optional[Any],
) -> tuple[FISLPState, Any, Any]:
    if not config.is_yinyang:
        return _tstpdyn_lam(
            st_guess, st_t1, vgrid, vops, inv_dx, inv_dy, config, solver, vsearch,
            phy_tendencies, recompute_rhs, cached_orhs, cached_pre,
        )

    if st_t1.u.ndim != 4 or st_t1.u.shape[0] != 2:
        raise ValueError("Yin-Yang dynstep requires state arrays shaped (2, nk, nj, ni)")
    panels: list[FISLPState] = []
    orhs_list: list[dict[str, np.ndarray]] = []
    pres: list[dict[str, np.ndarray]] = []
    cached_orhs_list = cached_orhs if isinstance(cached_orhs, list) else [None, None]
    cached_list = cached_pre if isinstance(cached_pre, list) else [None, None]
    for p in range(2):
        phy_p = None
        if phy_tendencies:
            phy_p = {}
            for key, val in phy_tendencies.items():
                arr = np.asarray(val)
                phy_p[key] = arr[p] if arr.ndim >= 3 and arr.shape[0] == 2 else val
        st_p, orhs_p, pre_p = _tstpdyn_lam(
            _panel_state(st_guess, p), _panel_state(st_t1, p),
            vgrid, vops, inv_dx, inv_dy, config, solver,
            vsearch, phy_p, recompute_rhs, cached_orhs_list[p], cached_list[p],
        )
        panels.append(st_p)
        orhs_list.append(orhs_p)
        pres.append(pre_p)
    st0 = _stack_panels(panels)
    if yyg_stencils is not None:
        st0 = _yy_exchange_state(st0, yyg_stencils)
    return st0, orhs_list, pres


def _hzd_dx_dy(inv_dx: float, inv_dy: float) -> tuple[float, float]:
    dx = 1.0 / float(inv_dx) if float(inv_dx) != 0.0 else 1.0
    dy = 1.0 / float(inv_dy) if float(inv_dy) != 0.0 else 1.0
    return dx, dy


def _apply_hzd_field(
    field: np.ndarray,
    config: DynStepConfig,
    inv_dx: float,
    inv_dy: float,
    vgrid: Any,
    sponge: bool,
) -> np.ndarray:
    dx, dy = _hzd_dx_dy(inv_dx, inv_dy)
    src = _c64(field)
    squeeze_panel = False
    if src.ndim == 4 and src.shape[0] == 2:
        out = np.empty_like(src)
        for p in range(2):
            out[p] = _apply_hzd_field(src[p], config, inv_dx, inv_dy, vgrid, sponge)
        return out
    if src.ndim == 2:
        src3 = src[None, :, :]
        squeeze_panel = True
    else:
        src3 = src

    diffused = apply_horizontal_diffusion(
        src3, pwr=int(config.hzd_pwr), lnr=float(config.hzd_lnr), dx=dx, dy=dy
    )
    if sponge and int(config.vspng_nk) > 0:
        z_m = np.asarray(vgrid.z_m, dtype=np.float64)
        coef, niter = build_vspng_coefficients(
            z_m,
            int(config.vspng_nk),
            float(config.vspng_coeftop) if config.vspng_coeftop > 0.0 else 1.0e-3,
            float(config.dt),
            dx,
            dy,
        )
        if coef.size > 0 and niter > 0:
            diffused = apply_vertical_sponge(
                diffused, int(config.vspng_nk), coef=coef, niter=niter, dx=dx, dy=dy
            )
    return diffused[0] if squeeze_panel else diffused


def _hzd_momentum(
    st: FISLPState,
    config: DynStepConfig,
    inv_dx: float,
    inv_dy: float,
    vgrid: Any,
) -> FISLPState:
    if not config.enable_hzd:
        return st
    return FISLPState(
        u=_apply_hzd_field(st.u, config, inv_dx, inv_dy, vgrid, sponge=False),
        v=_apply_hzd_field(st.v, config, inv_dx, inv_dy, vgrid, sponge=False),
        w=st.w, t=st.t, zd=st.zd, s=st.s, sl=st.sl, q=st.q, fis0=st.fis0,
    )


def _hzd_main(
    st: FISLPState,
    config: DynStepConfig,
    inv_dx: float,
    inv_dy: float,
    vgrid: Any,
) -> FISLPState:
    if not config.enable_hzd:
        return st
    return FISLPState(
        u=_apply_hzd_field(st.u, config, inv_dx, inv_dy, vgrid, sponge=True),
        v=_apply_hzd_field(st.v, config, inv_dx, inv_dy, vgrid, sponge=True),
        w=_apply_hzd_field(st.w, config, inv_dx, inv_dy, vgrid, sponge=True),
        t=_apply_hzd_field(st.t, config, inv_dx, inv_dy, vgrid, sponge=True),
        zd=_apply_hzd_field(st.zd, config, inv_dx, inv_dy, vgrid, sponge=True),
        s=st.s, sl=st.sl, q=st.q, fis0=st.fis0,
    )


def _advect_tracers(
    tracers: dict[str, np.ndarray],
    st: FISLPState,
    area_mask: np.ndarray,
    vgrid: Any,
    vsearch: Optional[VSearchTable],
    config: DynStepConfig,
    inv_dx: float,
    inv_dy: float,
    moisture_only: bool,
) -> dict[str, np.ndarray]:
    if not tracers or not config.enable_advection or not _mojo_ready():
        return {k: _c64(v).copy() for k, v in tracers.items()}
    vs = _ensure_vsearch(vgrid, vsearch)
    hx = hy = _ADZ_HALO
    u_ext = pad_periodic_halo(st.u, hx, hy)
    v_ext = pad_periodic_halo(st.v, hx, hy)
    zd_ext = pad_periodic_halo(st.zd, hx, hy)
    dep = compute_trajectories(
        st.u, st.v, st.zd, u_ext, v_ext, zd_ext, vs, hx, hy,
        float(config.dt), float(inv_dx), float(inv_dy),
        b_a=float(config.b_a), compute_staggered_uv=False,
    )
    moisture_names = {"hu", "tt", "qc", "qr", "qi", "qs", "qg", "tr", "hu_p"}
    # Air mass proxy: hydrostatic layer thickness ~ pref * exp(s) (uniform column).
    ps = float(config.pref) * np.exp(_c64(st.s))
    nk = int(st.u.shape[0])
    air = np.broadcast_to(ps[None, :, :], (nk,) + ps.shape).copy() / float(nk)
    out: dict[str, np.ndarray] = {}
    for name, qtr in tracers.items():
        is_moist = name.lower() in moisture_names or name.lower().startswith("hu")
        if moisture_only and not is_moist:
            out[name] = _c64(qtr).copy()
            continue
        if (not moisture_only) and is_moist:
            out[name] = _c64(qtr).copy()
            continue
        src = pad_periodic_halo(_c64(qtr), hx, hy)
        mask = area_mask[0] if np.asarray(area_mask).ndim == 3 else area_mask
        out[name] = advect_tracers_conservative(
            src, _c64(qtr), air, air, mask, dep.px_m, dep.py_m, dep.pz_m, vs.z_levels
        )
    return out


def dynstep(
    state: Any,
    vgrid: Any,
    vops: Any,
    inv_dx: float,
    inv_dy: float,
    area_mask: np.ndarray,
    config: DynStepConfig,
    tracers: Optional[dict[str, np.ndarray]] = None,
    vsearch: Optional[VSearchTable] = None,
    yyg_stencils: Optional[YinYangStencils] = None,
    phy_tendencies: Optional[dict[str, np.ndarray]] = None,
    helmholtz_solver: Optional[HelmholtzSolver] = None,
) -> Any:
    """Advance the dynamical state by one GEM ``dynstep``.

    ``state`` may be a ``DynState`` or ``FISLPState``. Returns the same type.
    ``helmholtz_solver`` overrides ``config.solver_mode`` when supplied
    (canonical ``solve_helmholtz_direct_periodic`` is accepted).
    """
    solver = helmholtz_solver if helmholtz_solver is not None else _default_solver(config)
    st1 = _to_fislp(state)
    tr = tracers
    if tr is None and _is_dynstate(state) and state.tracers:
        tr = {k: _c64(v) for k, v in state.tracers.items()}
    if tr is None:
        tr = {}

    target_mass = psadj_init(st1.s, area_mask, pref=config.pref)

    n_cn = max(1, int(config.schm_itcn))
    cached_orhs: Any = None
    cached_pre: Any = None
    st_t1 = _copy_fislp(st1)
    st0 = _copy_fislp(st1)
    for icn in range(1, n_cn + 1):
        # Fortran tstpdyn: RHS from t1 on icn==1; later CN iterations reuse
        # the t1 RHS (re-advected with updated arrival winds when ADZ is on).
        st0, cached_orhs, cached_pre = _tstpdyn(
            st0, st_t1,
            vgrid, vops, inv_dx, inv_dy, config, solver, vsearch,
            yyg_stencils, phy_tendencies,
            recompute_rhs=(icn == 1),
            cached_orhs=cached_orhs,
            cached_pre=cached_pre,
        )
        if icn < n_cn:
            st0 = _hzd_momentum(st0, config, inv_dx, inv_dy, vgrid)

    if tr:
        tr = _advect_tracers(
            tr, st0, area_mask, vgrid, vsearch, config, inv_dx, inv_dy, moisture_only=True
        )

    if config.enable_psadj:
        st0.s = apply_psadj(st0.s, target_mass, area_mask, pref=config.pref)

    if tr:
        tr = _advect_tracers(
            tr, st0, area_mask, vgrid, vsearch, config, inv_dx, inv_dy, moisture_only=False
        )

    st0 = _hzd_main(st0, config, inv_dx, inv_dy, vgrid)

    if config.is_yinyang and yyg_stencils is not None:
        st0 = _yy_blend_state(st0, yyg_stencils)

    return _from_fislp(state, st0, tr if tr else None)


def _diag_from_state(step: int, state: Any, mass0: float, area_mask: np.ndarray, pref: float) -> StepDiagnostics:
    mass = compute_dry_air_mass(state.s, area_mask, pref=pref)
    drift = abs(mass - mass0) / abs(mass0) if abs(mass0) > 1e-30 else abs(mass - mass0)
    return StepDiagnostics(
        step=step,
        dry_air_mass=mass,
        dry_air_mass_rel_drift=float(drift),
        max_abs_u=float(np.max(np.abs(state.u))),
        max_abs_w=float(np.max(np.abs(state.w))),
        t_min=float(np.min(state.t)),
        t_max=float(np.max(state.t)),
    )


def run_forecast(
    state: Any,
    n_steps: int,
    vgrid: Any,
    vops: Any,
    inv_dx: float,
    inv_dy: float,
    area_mask: np.ndarray,
    config: DynStepConfig,
    tracers: Optional[dict[str, np.ndarray]] = None,
    vsearch: Optional[VSearchTable] = None,
    yyg_stencils: Optional[YinYangStencils] = None,
    phy_tendencies: Optional[dict[str, np.ndarray]] = None,
    helmholtz_solver: Optional[HelmholtzSolver] = None,
) -> tuple[Any, list[StepDiagnostics]]:
    """Integrate ``n_steps`` dynamical timesteps and collect conservation diagnostics."""
    mass0 = compute_dry_air_mass(state.s, area_mask, pref=config.pref)
    st = state
    tr = tracers
    diags: list[StepDiagnostics] = []
    for istep in range(1, int(n_steps) + 1):
        st = dynstep(
            st, vgrid, vops, inv_dx, inv_dy, area_mask, config,
            tracers=tr, vsearch=vsearch, yyg_stencils=yyg_stencils,
            phy_tendencies=phy_tendencies, helmholtz_solver=helmholtz_solver,
        )
        if _is_dynstate(st):
            tr = st.tracers
        diags.append(_diag_from_state(istep, st, mass0, area_mask, config.pref))
    return st, diags
