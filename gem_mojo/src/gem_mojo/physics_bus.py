"""Phase 7.1 column-bus coupling for rpnphy / GEM-MACH 3.2.

Converts GEM ``DynState`` ``(nk, nj, ni)`` fields to the validation
``ColumnBusState`` ``(nk, ncol)`` contract, applies GEM
``Schm_phycpl_S = 'split'`` coupling, and injects ``cos_sza`` (``CX``)
from ``boreal.solar.solar_position`` when that package imports.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Callable, Optional

import numpy as np

from .state import DynState

GRAV: float = 9.80616
RGASD: float = 287.05
CPD: float = 1004.675
LV: float = 2.501e6
PREF: float = 100000.0

ColumnOperator = Callable[[Any, float], Any]


def _ensure_column_bus():
    try:
        from gem_val.column_bus import ColumnBusState, ColumnBusTendencies
    except ImportError:
        import sys
        from pathlib import Path

        validation = str(Path(__file__).resolve().parents[3] / "validation")
        if validation not in sys.path:
            sys.path.insert(0, validation)
        from gem_val.column_bus import ColumnBusState, ColumnBusTendencies
    return ColumnBusState, ColumnBusTendencies


def _c64(arr: Any) -> np.ndarray:
    return np.ascontiguousarray(np.asarray(arr, dtype=np.float64))


def qsat_tetens(temperature: np.ndarray, pressure: np.ndarray) -> np.ndarray:
    """Tetens saturation specific humidity (kg/kg), clipped to a physical range."""
    t = _c64(temperature)
    p = np.maximum(_c64(pressure), 1.0)
    es = 611.2 * np.exp(17.67 * (t - 273.15) / np.maximum(t - 29.65, 1.0))
    es = np.minimum(es, 0.5 * p)
    return 0.622 * es / np.maximum(p - 0.378 * es, 1.0)


def coupling_coefficients(
    schm_phycpl: str = "split",
    b_a: float = 0.6,
    b_a_m: float = 0.6,
) -> tuple[float, float]:
    """GEM ``phy_cplm``, ``phy_cplt`` from ``Schm_phycpl_S`` (`itf_phy_step.F90`)."""
    key = str(schm_phycpl).strip().lower()
    if key == "rhs":
        return 0.0, 0.0
    if key == "avg":
        return float(b_a_m), float(b_a)
    return 1.0, 1.0


def analytical_cos_sza(
    lat_deg: np.ndarray,
    lon_deg: np.ndarray,
    valid_time: Any,
) -> tuple[np.ndarray, np.ndarray]:
    """NOAA-style geometric ``cos_sza`` and day mask used when boreal-solar is absent."""
    lat = np.deg2rad(_c64(lat_deg))
    lon = _c64(lon_deg)
    if isinstance(valid_time, datetime):
        when = valid_time if valid_time.tzinfo is not None else valid_time.replace(tzinfo=timezone.utc)
        when = when.astimezone(timezone.utc)
    elif isinstance(valid_time, str):
        text = valid_time.replace("Z", "+00:00")
        when = datetime.fromisoformat(text)
        if when.tzinfo is None:
            when = when.replace(tzinfo=timezone.utc)
        when = when.astimezone(timezone.utc)
    else:
        when = datetime(2026, 6, 21, 16, 0, tzinfo=timezone.utc)

    doy = float(when.timetuple().tm_yday)
    hour = when.hour + when.minute / 60.0 + when.second / 3600.0
    gamma = 2.0 * np.pi / 365.0 * (doy - 1.0 + (hour - 12.0) / 24.0)
    decl = (
        0.006918
        - 0.399912 * np.cos(gamma)
        + 0.070257 * np.sin(gamma)
        - 0.006758 * np.cos(2.0 * gamma)
        + 0.000907 * np.sin(2.0 * gamma)
        - 0.002697 * np.cos(3.0 * gamma)
        + 0.001480 * np.sin(3.0 * gamma)
    )
    eqtime = 229.18 * (
        0.000075
        + 0.001868 * np.cos(gamma)
        - 0.032077 * np.sin(gamma)
        - 0.014615 * np.cos(2.0 * gamma)
        - 0.040849 * np.sin(2.0 * gamma)
    )
    tst = hour * 60.0 + eqtime + 4.0 * lon
    ha = np.deg2rad(tst / 4.0 - 180.0)
    cos_sza = np.sin(lat) * np.sin(decl) + np.cos(lat) * np.cos(decl) * np.cos(ha)
    cos_sza = np.clip(cos_sza, -1.0, 1.0)
    is_daylight = (cos_sza >= np.sin(np.deg2rad(-50.0 / 60.0))).astype(np.uint8)
    return _c64(cos_sza), is_daylight


def compute_cos_sza(
    lat_deg: np.ndarray,
    lon_deg: np.ndarray,
    valid_time: Any,
) -> tuple[np.ndarray, np.ndarray, str]:
    """Return ``(CX, J_N, backend)`` using boreal-solar when it imports."""
    lat = _c64(lat_deg)
    lon = _c64(lon_deg)
    try:
        from boreal.solar import solar_position  # type: ignore[import-not-found]
    except ImportError:
        cx, jn = analytical_cos_sza(lat, lon, valid_time)
        return cx, jn, "numpy-analytical"
    pos = solar_position(lat, lon, valid_time)
    cx = _c64(pos.cos_sza)
    jn = np.asarray(pos.is_daylight)
    if cx.shape != lat.shape:
        cx = np.reshape(cx, lat.shape)
        jn = np.reshape(jn, lat.shape)
    return cx, jn, "boreal-solar"


class ColumnBusAdapter:
    """Pack/unpack GEM 3D LAM (or Yin-Yang) fields to ``(nk, ncol)`` columns."""

    def __init__(self, nk: int, nj: int, ni: int, n_panel: int = 1) -> None:
        self.nk = int(nk)
        self.nj = int(nj)
        self.ni = int(ni)
        self.n_panel = int(n_panel)
        self.ncol = self.n_panel * self.nj * self.ni

    @classmethod
    def from_state(cls, state: DynState) -> "ColumnBusAdapter":
        if state.t.ndim == 4:
            n_panel, nk, nj, ni = state.t.shape
            return cls(nk=nk, nj=nj, ni=ni, n_panel=n_panel)
        nk, nj, ni = state.t.shape
        return cls(nk=nk, nj=nj, ni=ni, n_panel=1)

    def flatten(self, arr: np.ndarray) -> np.ndarray:
        a = _c64(arr)
        if self.n_panel == 1:
            if a.ndim == 3:
                return a.reshape(a.shape[0], self.ncol)
            if a.ndim == 2:
                return a.reshape(self.ncol)
        if a.ndim == 4:
            return a.reshape(a.shape[1], self.ncol)
        if a.ndim == 3 and a.shape[0] == self.n_panel:
            return a.reshape(self.ncol)
        raise ValueError(f"Cannot flatten array with shape {a.shape}")

    def unflatten_3d(self, cols: np.ndarray) -> np.ndarray:
        c = _c64(cols)
        if self.n_panel == 1:
            return c.reshape(c.shape[0], self.nj, self.ni)
        return c.reshape(self.n_panel, c.shape[0], self.nj, self.ni)

    def unflatten_2d(self, cols: np.ndarray) -> np.ndarray:
        c = _c64(cols)
        if self.n_panel == 1:
            return c.reshape(self.nj, self.ni)
        return c.reshape(self.n_panel, self.nj, self.ni)

    def pack(
        self,
        state: DynState,
        p_m: np.ndarray,
        dp: np.ndarray,
        hu: Optional[np.ndarray] = None,
        extra_tracers: Optional[dict[str, np.ndarray]] = None,
    ) -> Any:
        ColumnBusState, _ = _ensure_column_bus()
        humidity = hu
        if humidity is None:
            humidity = state.tracers.get("HU")
        if humidity is None:
            humidity = np.zeros_like(state.t)
        tracers: dict[str, np.ndarray] = {}
        for name, arr in state.tracers.items():
            if name == "HU":
                continue
            tracers[name] = self.flatten(arr)
        if extra_tracers:
            for name, arr in extra_tracers.items():
                tracers[name] = self.flatten(arr)
        return ColumnBusState(
            u=self.flatten(state.u),
            v=self.flatten(state.v),
            t=self.flatten(state.t),
            hu=self.flatten(humidity),
            p_m=self.flatten(p_m),
            dp=self.flatten(dp),
            tracers=tracers,
        )

    def tendencies_to_3d(self, tend: Any) -> dict[str, np.ndarray]:
        out = {
            "du_dt": self.unflatten_3d(tend.du_dt),
            "dv_dt": self.unflatten_3d(tend.dv_dt),
            "dt_dt": self.unflatten_3d(tend.dt_dt),
            "dhu_dt": self.unflatten_3d(tend.dhu_dt),
        }
        for name, arr in tend.dtracers_dt.items():
            out[f"d{name}_dt"] = self.unflatten_3d(arr)
        if tend.surface_precip_flux is not None:
            out["surface_precip_flux"] = self.unflatten_2d(tend.surface_precip_flux)
        return out


def kessler_warm_rain_column(state: Any, dt: float) -> Any:
    """Water-conserving Kessler warm-rain column operator (HU / QC / QR).

    Vertical index 0 is the model top; rain sediments toward increasing ``k``.
    Tendencies are diagnosed from a conservative update so Euler recovery of
    the audit equals the post-physics column.
    """
    _, ColumnBusTendencies = _ensure_column_bus()
    if dt <= 0.0:
        raise ValueError("dt must be positive")
    hu0 = _c64(state.hu)
    t0 = _c64(state.t)
    p = _c64(state.p_m)
    dp = np.maximum(_c64(state.dp), 1.0)
    qc0 = _c64(state.tracers.get("QC", np.zeros_like(hu0)))
    qr0 = _c64(state.tracers.get("QR", np.zeros_like(hu0)))
    hu = np.maximum(hu0, 0.0)
    t = t0.copy()
    qc = np.maximum(qc0, 0.0)
    qr = np.maximum(qr0, 0.0)
    nk, ncol = hu.shape

    qsat = qsat_tetens(t, p)
    excess = hu - qsat
    cond = np.maximum(excess, 0.0)
    evap_qc = np.minimum(np.maximum(-excess, 0.0), qc)
    hu = hu - cond + evap_qc
    qc = qc + cond - evap_qc
    t = t + (LV / CPD) * (cond - evap_qc)

    qc_thresh = 1.0e-3
    auto = np.where(qc > qc_thresh, np.minimum(qc, dt * 1.0e-3 * (qc - qc_thresh)), 0.0)
    qc = qc - auto
    qr = qr + auto

    acc = np.minimum(qc, dt * 2.2 * qc * np.power(np.maximum(qr, 0.0), 0.875))
    qc = qc - acc
    qr = qr + acc

    qsat = qsat_tetens(t, p)
    deficit = np.maximum(qsat - hu, 0.0)
    evr = np.minimum(qr, np.minimum(deficit, dt * 5.0e-4 * np.maximum(qr, 0.0)))
    qr = qr - evr
    hu = hu + evr
    t = t - (LV / CPD) * evr

    rho = p / (RGASD * np.maximum(t, 150.0))
    dz = dp / np.maximum(rho * GRAV, 1.0e-6)
    vt = 36.34 * np.power(np.maximum(qr * rho * 1.0e-3, 0.0), 0.1364)
    fall_frac = np.clip(vt * dt / np.maximum(dz, 1.0), 0.0, 1.0)

    mass = (dp / GRAV) * qr
    flux = fall_frac * mass
    mass_new = np.empty_like(mass)
    mass_new[0] = mass[0] - flux[0]
    if nk > 1:
        mass_new[1:] = mass[1:] + flux[:-1] - flux[1:]
    precip_mass = flux[-1]
    qr = np.maximum(mass_new * GRAV / dp, 0.0)
    hu = np.maximum(hu, 0.0)
    qc = np.maximum(qc, 0.0)

    inv_dt = 1.0 / dt
    dtracers = {
        "QC": (qc - qc0) * inv_dt,
        "QR": (qr - qr0) * inv_dt,
    }
    for name, arr in state.tracers.items():
        if name not in dtracers:
            dtracers[name] = np.zeros_like(arr, dtype=np.float64)
    return ColumnBusTendencies(
        du_dt=np.zeros_like(state.u, dtype=np.float64),
        dv_dt=np.zeros_like(state.v, dtype=np.float64),
        dt_dt=(t - t0) * inv_dt,
        dhu_dt=(hu - hu0) * inv_dt,
        dtracers_dt=dtracers,
        surface_precip_flux=precip_mass / dt,
    )


def simple_so2_so4_column(
    state: Any,
    dt: float,
    oxidation_rate: float = 1.0e-5,
) -> Any:
    """Sulfur-conserving first-order SO2 -> SO4 oxidation (GEM-MACH reference)."""
    _, ColumnBusTendencies = _ensure_column_bus()
    if dt <= 0.0:
        raise ValueError("dt must be positive")
    if "SO2" not in state.tracers or "SO4" not in state.tracers:
        raise KeyError("simple_so2_so4_column requires SO2 and SO4 tracers")
    so2 = np.maximum(_c64(state.tracers["SO2"]), 0.0)
    so4 = np.maximum(_c64(state.tracers["SO4"]), 0.0)
    temp = np.maximum(_c64(state.t), 150.0)
    rate = float(oxidation_rate) * np.exp(-200.0 * (1.0 / temp - 1.0 / 288.0))
    decay = np.exp(-rate * dt)
    so2_new = so2 * decay
    converted = so2 - so2_new
    so4_new = so4 + converted
    inv_dt = 1.0 / dt
    dtracers = {name: np.zeros_like(arr, dtype=np.float64) for name, arr in state.tracers.items()}
    dtracers["SO2"] = (so2_new - so2) * inv_dt
    dtracers["SO4"] = (so4_new - so4) * inv_dt
    return ColumnBusTendencies(
        du_dt=np.zeros_like(state.u, dtype=np.float64),
        dv_dt=np.zeros_like(state.v, dtype=np.float64),
        dt_dt=np.zeros_like(state.t, dtype=np.float64),
        dhu_dt=np.zeros_like(state.hu, dtype=np.float64),
        dtracers_dt=dtracers,
    )


@dataclass
class SplitCouplingResult:
    """Outputs of one ``Schm_phycpl_S='split'`` physics step."""

    state: DynState
    phy_uu_tend: np.ndarray
    phy_vv_tend: np.ndarray
    phy_tv_tend: np.ndarray
    phy_cplm: float
    phy_cplt: float
    rhs_uu: np.ndarray
    rhs_vv: np.ndarray
    rhs_t: np.ndarray
    tendencies_3d: dict[str, np.ndarray] = field(default_factory=dict)
    cos_sza: Optional[np.ndarray] = None
    is_daylight: Optional[np.ndarray] = None
    solar_backend: str = "none"


@dataclass
class SplitPhysicsCoupler:
    """GEM process/tendency split coupler (`Schm_phycpl_S`, `phy_cplm`, `phy_cplt`)."""

    schm_phycpl: str = "split"
    b_a: float = 0.6
    b_a_m: float = 0.6
    physics_operator: ColumnOperator = kessler_warm_rain_column
    chemistry_operator: Optional[ColumnOperator] = simple_so2_so4_column
    lat: Optional[np.ndarray] = None
    lon: Optional[np.ndarray] = None
    valid_time: Any = None
    surface_fields: dict[str, np.ndarray] = field(default_factory=dict)

    def weights(self) -> tuple[float, float]:
        return coupling_coefficients(self.schm_phycpl, b_a=self.b_a, b_a_m=self.b_a_m)

    def inject_solar(self) -> tuple[Optional[np.ndarray], Optional[np.ndarray], str]:
        if self.lat is None or self.lon is None or self.valid_time is None:
            return None, None, "none"
        lat = _c64(self.lat)
        lon = _c64(self.lon)
        if lat.ndim == 1 and lon.ndim == 1:
            lon2, lat2 = np.meshgrid(lon, lat)
        else:
            lat2, lon2 = lat, lon
        return compute_cos_sza(lat2, lon2, self.valid_time)

    def _apply_operator_sequence(self, bus: Any, dt: float) -> Any:
        ColumnBusState, ColumnBusTendencies = _ensure_column_bus()
        tend_phy = self.physics_operator(bus, dt)
        hu1 = bus.hu + dt * tend_phy.dhu_dt
        t1 = bus.t + dt * tend_phy.dt_dt
        u1 = bus.u + dt * tend_phy.du_dt
        v1 = bus.v + dt * tend_phy.dv_dt
        tracers1 = {}
        for name, q0 in bus.tracers.items():
            dq = tend_phy.dtracers_dt.get(name, np.zeros_like(q0))
            tracers1[name] = q0 + dt * dq
        for name, dq in tend_phy.dtracers_dt.items():
            if name not in tracers1:
                tracers1[name] = dt * dq
        if self.chemistry_operator is None:
            return tend_phy
        mid = ColumnBusState(
            u=u1, v=v1, t=t1, hu=hu1, p_m=bus.p_m, dp=bus.dp, tracers=tracers1
        )
        tend_chm = self.chemistry_operator(mid, dt)
        inv_dt = 1.0 / dt
        dtracers = {}
        names = set(tend_phy.dtracers_dt) | set(tend_chm.dtracers_dt) | set(bus.tracers)
        for name in names:
            q0 = bus.tracers.get(name, np.zeros_like(bus.hu))
            q1 = tracers1.get(name, q0)
            q2 = q1 + dt * tend_chm.dtracers_dt.get(name, np.zeros_like(q1))
            dtracers[name] = (q2 - q0) * inv_dt
        precip = tend_phy.surface_precip_flux
        if tend_chm.surface_precip_flux is not None:
            precip = (
                tend_chm.surface_precip_flux
                if precip is None
                else precip + tend_chm.surface_precip_flux
            )
        dep = dict(tend_phy.surface_dep_flux)
        dep.update(tend_chm.surface_dep_flux)
        return ColumnBusTendencies(
            du_dt=tend_phy.du_dt + tend_chm.du_dt,
            dv_dt=tend_phy.dv_dt + tend_chm.dv_dt,
            dt_dt=(t1 + dt * tend_chm.dt_dt - bus.t) * inv_dt,
            dhu_dt=(hu1 + dt * tend_chm.dhu_dt - bus.hu) * inv_dt,
            dtracers_dt=dtracers,
            surface_precip_flux=precip,
            surface_dep_flux=dep,
        )

    def apply(
        self,
        state: DynState,
        dt: float,
        p_m: np.ndarray,
        dp: np.ndarray,
        hu: Optional[np.ndarray] = None,
    ) -> SplitCouplingResult:
        adapter = ColumnBusAdapter.from_state(state)
        bus = adapter.pack(state, p_m=p_m, dp=dp, hu=hu)
        tend = self._apply_operator_sequence(bus, dt)
        phy_cplm, phy_cplt = self.weights()
        tend3 = adapter.tendencies_to_3d(tend)

        u_new = state.u + phy_cplm * dt * tend3["du_dt"]
        v_new = state.v + phy_cplm * dt * tend3["dv_dt"]
        t_new = state.t + phy_cplt * dt * tend3["dt_dt"]
        hu_old = hu if hu is not None else state.tracers.get("HU", np.zeros_like(state.t))
        hu_new = hu_old + dt * tend3["dhu_dt"]
        tracers_new = {k: v.copy() for k, v in state.tracers.items()}
        tracers_new["HU"] = hu_new
        for name in list(tend.dtracers_dt):
            key = f"d{name}_dt"
            q0 = tracers_new.get(name, np.zeros_like(state.t))
            tracers_new[name] = q0 + dt * tend3[key]

        new_state = DynState(
            u=_c64(u_new),
            v=_c64(v_new),
            w=state.w.copy(),
            t=_c64(t_new),
            zd=state.zd.copy(),
            s=state.s.copy(),
            sl=state.sl.copy(),
            q=state.q.copy(),
            fis0=state.fis0.copy(),
            tracers=tracers_new,
        )
        rhs_uu = ((1.0 - phy_cplm) / self.b_a_m) * tend3["du_dt"]
        rhs_vv = ((1.0 - phy_cplm) / self.b_a_m) * tend3["dv_dt"]
        rhs_t = ((1.0 - phy_cplt) / self.b_a) * tend3["dt_dt"] / np.maximum(state.t, 1.0)
        cx, jn, backend = self.inject_solar()
        return SplitCouplingResult(
            state=new_state,
            phy_uu_tend=tend3["du_dt"],
            phy_vv_tend=tend3["dv_dt"],
            phy_tv_tend=tend3["dt_dt"],
            phy_cplm=phy_cplm,
            phy_cplt=phy_cplt,
            rhs_uu=rhs_uu,
            rhs_vv=rhs_vv,
            rhs_t=rhs_t,
            tendencies_3d=tend3,
            cos_sza=cx,
            is_daylight=jn,
            solar_backend=backend,
        )
