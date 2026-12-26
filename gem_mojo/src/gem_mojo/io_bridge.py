"""Phase 6.3 forecast I/O bridge: boreal-io FST + genphysx surface -> DynState.

FST decode stays in ``boreal.io.open_fst``. Surface orography, SLEVE, and
land fields stay in a ``genphysx`` Dataset (``ME``, ``MEL``, ``MG``, ``VF``,
``J1``, ``J2``). Optional horizontal remapping delegates to ``aether``.
This module only maps those products onto GEM ``DynState`` layout and writes
``gem_val`` NPZ fixtures.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping, Optional, Sequence

import numpy as np

from .state import DynState

GRAV: float = 9.80616
PREF: float = 100000.0

DEFAULT_FST_VARS: tuple[str, ...] = (
    "TT",
    "UU",
    "VV",
    "WW",
    "ZD",
    "HU",
    "QC",
    "QR",
    "P0",
    "PN",
    "S",
    "Q",
    "QQ",
    "FIS0",
    "ME",
    "SLS",
    "MEL",
    "GZ",
)

SURFACE_GENPHYSX_FIELDS: tuple[str, ...] = (
    "ME",
    "MEL",
    "MG",
    "VF",
    "J1",
    "J2",
    "Z0",
    "ZP",
    "Y7",
    "Y8",
    "Y9",
)

OpenFstFn = Callable[..., Any]


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[3]


def _ensure_validation_on_path() -> None:
    validation = str(_repo_root() / "validation")
    if validation not in sys.path:
        sys.path.insert(0, validation)


def _c64(arr: Any) -> np.ndarray:
    return np.ascontiguousarray(np.asarray(arr, dtype=np.float64))


def _ds_has(ds: Any, name: str) -> bool:
    if ds is None:
        return False
    try:
        return name in ds
    except Exception:
        data_vars = getattr(ds, "data_vars", None)
        return bool(data_vars is not None and name in data_vars)


def _ds_values(ds: Any, name: str) -> np.ndarray:
    item = ds[name]
    values = item.values if hasattr(item, "values") else item
    return _c64(values)


def _first_present(ds: Any, names: Sequence[str]) -> Optional[np.ndarray]:
    for name in names:
        if _ds_has(ds, name):
            return _ds_values(ds, name)
    return None


def _as_dataset_list(opened: Any) -> list[Any]:
    if opened is None:
        raise ValueError("open_fst returned no datasets")
    if isinstance(opened, (list, tuple)):
        datasets = list(opened)
    else:
        datasets = [opened]
    if not datasets:
        raise ValueError("open_fst returned an empty dataset list")
    return datasets


def try_import_open_fst() -> Optional[OpenFstFn]:
    """Return ``boreal.io.open_fst`` when the ecosystem package imports."""
    try:
        from boreal.io import open_fst  # type: ignore[import-not-found]
    except ImportError:
        return None
    return open_fst


def try_import_aether_regridder() -> Optional[Any]:
    """Return ``aether.Regridder`` when aether imports; otherwise ``None``."""
    try:
        from aether import Regridder  # type: ignore[import-not-found]
    except ImportError:
        try:
            from aether.regrid import Regridder  # type: ignore[import-not-found]
        except ImportError:
            return None
    return Regridder


def extract_genphysx_surface(genphysx_ds: Any) -> dict[str, np.ndarray]:
    """Copy static surface fields already produced by genphysx."""
    out: dict[str, np.ndarray] = {}
    if genphysx_ds is None:
        return out
    for name in SURFACE_GENPHYSX_FIELDS:
        if _ds_has(genphysx_ds, name):
            out[name] = _ds_values(genphysx_ds, name)
    return out


def map_orography_to_fis0_sls(
    *,
    fis0: Optional[np.ndarray] = None,
    sls: Optional[np.ndarray] = None,
    me: Optional[np.ndarray] = None,
    mel: Optional[np.ndarray] = None,
    gz: Optional[np.ndarray] = None,
    grav: float = GRAV,
) -> tuple[np.ndarray, np.ndarray]:
    """Map genphysx / FST orography onto GEM ``fis0`` (m^2/s^2) and ``sl`` (m)."""
    if fis0 is not None:
        fis0_out = _c64(fis0)
    elif gz is not None:
        fis0_out = _c64(gz)
    elif me is not None:
        fis0_out = grav * _c64(me)
    else:
        raise ValueError("Need FIS0, GZ, or genphysx/FST ME to build fis0")

    if sls is not None:
        sl_out = _c64(sls)
    elif mel is not None:
        sl_out = _c64(mel)
    elif me is not None:
        sl_out = _c64(me)
    else:
        sl_out = fis0_out / grav
    if sl_out.shape != fis0_out.shape:
        raise ValueError(f"sl shape {sl_out.shape} != fis0 shape {fis0_out.shape}")
    return fis0_out, sl_out


def _maybe_regrid_array(
    arr: np.ndarray,
    regridder: Any,
) -> np.ndarray:
    if regridder is None:
        return arr
    apply = getattr(regridder, "apply", None) or getattr(regridder, "__call__", None)
    if apply is None:
        raise TypeError("aether regridder must provide apply() or be callable")
    remapped = apply(arr)
    values = remapped.values if hasattr(remapped, "values") else remapped
    return _c64(values)


def _surface_pressure_to_s(p0: np.ndarray, pref: float = PREF) -> np.ndarray:
    p0_64 = np.maximum(_c64(p0), 1.0)
    return np.log(p0_64 / pref)


def dynstate_from_datasets(
    fst_ds: Any,
    genphysx_ds: Any = None,
    *,
    regridder: Any = None,
    grav: float = GRAV,
    pref: float = PREF,
) -> tuple[DynState, dict[str, Any]]:
    """Build DynState from a boreal-io Dataset plus optional genphysx surface."""
    t_arr = _first_present(fst_ds, ("TT", "t", "TT1"))
    if t_arr is None:
        raise KeyError("FST dataset must contain TT (or t)")
    if t_arr.ndim == 2:
        t_arr = t_arr[None, ...]
    if t_arr.ndim != 3:
        raise ValueError(f"TT must be 3D (nk, nj, ni); got shape {t_arr.shape}")
    nk, nj, ni = (int(t_arr.shape[0]), int(t_arr.shape[1]), int(t_arr.shape[2]))
    z3 = np.zeros((nk, nj, ni), dtype=np.float64)
    z2 = np.zeros((nj, ni), dtype=np.float64)

    def _get3(names: Sequence[str], fallback: np.ndarray) -> np.ndarray:
        arr = _first_present(fst_ds, names)
        if arr is None:
            return fallback.copy()
        arr = _maybe_regrid_array(arr, regridder)
        if arr.ndim == 2:
            arr = np.broadcast_to(arr, (nk, nj, ni)).copy()
        if arr.shape != (nk, nj, ni):
            raise ValueError(f"{names[0]} shape {arr.shape} != {(nk, nj, ni)}")
        return arr

    def _get2_fst(names: Sequence[str]) -> Optional[np.ndarray]:
        arr = _first_present(fst_ds, names)
        if arr is None:
            return None
        arr = _maybe_regrid_array(arr, regridder)
        if arr.shape != (nj, ni):
            raise ValueError(f"{names[0]} shape {arr.shape} != {(nj, ni)}")
        return arr

    surface = extract_genphysx_surface(genphysx_ds)
    me = surface.get("ME")
    if me is None:
        me = _get2_fst(("ME",))
    elif regridder is not None:
        me = _maybe_regrid_array(me, regridder)
    mel = surface.get("MEL")
    if mel is None:
        mel = _get2_fst(("MEL",))
    elif regridder is not None:
        mel = _maybe_regrid_array(mel, regridder)

    fis0_in = _get2_fst(("FIS0", "fis0"))
    gz = _get2_fst(("GZ",))
    sls_in = _get2_fst(("SLS", "sl", "SL"))
    if fis0_in is None and me is None and gz is None:
        fis0_in = z2
        if mel is None:
            mel = z2
    fis0, sl = map_orography_to_fis0_sls(
        fis0=fis0_in, sls=sls_in, me=me, mel=mel, gz=gz, grav=grav
    )

    s_in = _get2_fst(("S", "s"))
    if s_in is None:
        p0 = _get2_fst(("P0", "PN", "ps"))
        s_in = _surface_pressure_to_s(p0, pref=pref) if p0 is not None else z2.copy()

    q_in = _first_present(fst_ds, ("Q", "QQ", "q"))
    if q_in is None:
        q_arr = np.zeros((nk + 1, nj, ni), dtype=np.float64)
    else:
        q_arr = _maybe_regrid_array(q_in, regridder)
        if q_arr.shape == (nk, nj, ni):
            q_full = np.zeros((nk + 1, nj, ni), dtype=np.float64)
            q_full[:nk] = q_arr
            q_arr = q_full
        if q_arr.shape != (nk + 1, nj, ni):
            raise ValueError(f"Q shape {q_arr.shape} != {(nk + 1, nj, ni)}")

    tracers: dict[str, np.ndarray] = {}
    for nomvar in ("HU", "QC", "QR", "SO2", "SO4", "O3"):
        arr = _first_present(fst_ds, (nomvar,))
        if arr is None:
            continue
        arr = _maybe_regrid_array(arr, regridder)
        if arr.ndim == 2:
            arr = np.broadcast_to(arr, (nk, nj, ni)).copy()
        tracers[nomvar] = arr

    state = DynState(
        u=_get3(("UU", "u"), z3),
        v=_get3(("VV", "v"), z3),
        w=_get3(("WW", "w"), z3),
        t=_c64(t_arr),
        zd=_get3(("ZD", "zd"), z3),
        s=s_in,
        sl=sl,
        q=q_arr,
        fis0=fis0,
        tracers=tracers,
    )
    meta = {
        "nk": nk,
        "nj": nj,
        "ni": ni,
        "source": "boreal-io+genphysx",
        "surface_fields": sorted(surface),
        "tracers": sorted(tracers),
        "fis0_from_me": fis0_in is None and me is not None,
        "sl_from_mel": sls_in is None and mel is not None,
    }
    return state, meta


@dataclass
class InitialStateBundle:
    """DynState plus ingest metadata from FST / genphysx."""

    state: DynState
    metadata: dict[str, Any] = field(default_factory=dict)


def load_initial_state_from_fst(
    fst_path: str | Path,
    genphysx_ds: Any = None,
    vars: Optional[Sequence[str]] = None,
    *,
    open_fst_fn: Optional[OpenFstFn] = None,
    grid_index: int = 0,
    regridder: Any = None,
    chunks: bool = False,
) -> InitialStateBundle:
    """Load a GEM DynState from an FST file via ``boreal.io.open_fst``.

    ``open_fst_fn`` is a mockable loader with the same signature as
    ``boreal.io.open_fst``. When omitted, the real ecosystem entry point is
    imported. genphysx ``ME`` / ``MEL`` fill ``fis0`` / ``sl`` when the FST
    file does not already carry ``FIS0`` / ``SLS``.
    """
    loader = open_fst_fn if open_fst_fn is not None else try_import_open_fst()
    if loader is None:
        raise ImportError(
            "load_initial_state_from_fst requires boreal-io "
            "(`from boreal.io import open_fst`) or an explicit open_fst_fn mock."
        )
    vars_to_load = list(vars) if vars is not None else list(DEFAULT_FST_VARS)
    opened = loader(str(fst_path), vars=vars_to_load, chunks=chunks)
    datasets = _as_dataset_list(opened)
    if grid_index < 0 or grid_index >= len(datasets):
        raise IndexError(f"grid_index={grid_index} out of range for {len(datasets)} datasets")
    fst_ds = datasets[grid_index]
    state, meta = dynstate_from_datasets(
        fst_ds, genphysx_ds=genphysx_ds, regridder=regridder
    )
    meta.update(
        {
            "fst_path": str(fst_path),
            "grid_index": int(grid_index),
            "vars": vars_to_load,
            "n_datasets": len(datasets),
            "backend": "boreal-io",
        }
    )
    if genphysx_ds is not None:
        meta["genphysx"] = True
        coords = {}
        for coord_name in ("lat", "lon", "latitude", "longitude"):
            if _ds_has(genphysx_ds, coord_name) or hasattr(genphysx_ds, coord_name):
                try:
                    coords[coord_name] = _ds_values(genphysx_ds, coord_name)
                except Exception:
                    coord_obj = getattr(genphysx_ds, coord_name, None)
                    if coord_obj is not None:
                        values = coord_obj.values if hasattr(coord_obj, "values") else coord_obj
                        coords[coord_name] = _c64(values)
        if coords:
            meta["coords"] = {k: v.shape for k, v in coords.items()}
            meta["lat"] = coords.get("lat", coords.get("latitude"))
            meta["lon"] = coords.get("lon", coords.get("longitude"))
        surface = extract_genphysx_surface(genphysx_ds)
        meta["surface"] = surface
    return InitialStateBundle(state=state, metadata=meta)


def _state_arrays(state: DynState) -> dict[str, np.ndarray]:
    arrays = {
        "UU": _c64(state.u),
        "VV": _c64(state.v),
        "WW": _c64(state.w),
        "TT": _c64(state.t),
        "ZD": _c64(state.zd),
        "S": _c64(state.s),
        "SLS": _c64(state.sl),
        "Q": _c64(state.q),
        "FIS0": _c64(state.fis0),
    }
    for name, arr in state.tracers.items():
        arrays[str(name)] = _c64(arr)
    return arrays


def export_state_to_fixture(
    state: DynState,
    manifest_meta: Optional[Mapping[str, Any]],
    out_dir: str | Path,
) -> Path:
    """Write DynState tensors through ``gem_val.schema.NpzAdapter``.

    The resulting directory is a drop-in fixture for ``gem-val verify``.
    """
    _ensure_validation_on_path()
    from gem_val.schema import (  # type: ignore[import-not-found]
        FixtureBundle,
        FixtureManifest,
        NpzAdapter,
        StageName,
        Staggering,
        TensorSpec,
    )

    meta = dict(manifest_meta or {})
    arrays = _state_arrays(state)
    nk, nj, ni = (int(state.t.shape[0]), int(state.t.shape[1]), int(state.t.shape[2]))
    staggering = {
        "UU": Staggering.U_GRID.value,
        "VV": Staggering.V_GRID.value,
        "TT": Staggering.THERMO_T.value,
        "WW": Staggering.MASS_M.value,
        "ZD": Staggering.MASS_M.value,
        "Q": Staggering.VERTICAL_1D.value,
        "S": Staggering.SURFACE.value,
        "SLS": Staggering.SURFACE.value,
        "FIS0": Staggering.SURFACE.value,
    }
    units = {
        "UU": "m/s",
        "VV": "m/s",
        "WW": "m/s",
        "TT": "K",
        "ZD": "1/s",
        "Q": "1",
        "S": "1",
        "SLS": "m",
        "FIS0": "m^2/s^2",
        "HU": "kg/kg",
        "QC": "kg/kg",
        "QR": "kg/kg",
    }
    tensors = {
        name: TensorSpec(
            name=name,
            shape=tuple(int(s) for s in arr.shape),
            dtype=str(arr.dtype),
            staggering=staggering.get(name, Staggering.MASS_M.value),
            units=units.get(name, ""),
        )
        for name, arr in arrays.items()
    }
    extra = dict(meta.get("extra", {}))
    extra.setdefault("source", "gem_mojo.io_bridge")
    manifest = FixtureManifest(
        schema_version=str(meta.get("schema_version", "1.0.0")),
        gem_commit=str(meta.get("gem_commit", "ea21c260")),
        kernel=str(meta.get("kernel", "DYNAMICS_FISL_P")),
        hydrostatic=bool(meta.get("hydrostatic", False)),
        is_yinyang=bool(meta.get("is_yinyang", False)),
        ni=int(meta.get("ni", ni)),
        nj=int(meta.get("nj", nj)),
        nk=int(meta.get("nk", nk)),
        halox=int(meta.get("halox", 0)),
        haloy=int(meta.get("haloy", 0)),
        dt=float(meta.get("dt", 0.0)),
        step=int(meta.get("step", 0)),
        stage=str(meta.get("stage", StageName.CANONICAL.value)),
        backend=str(meta.get("backend", "gem_mojo-io_bridge")),
        precision_mode=str(meta.get("precision_mode", "float64")),
        tensors=tensors,
        extra=extra,
    )
    out_path = Path(out_dir)
    NpzAdapter().save(out_path, FixtureBundle(manifest=manifest, arrays=arrays))
    return out_path
