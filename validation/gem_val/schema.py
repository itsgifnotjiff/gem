"""Self-describing fixture manifest, tensor contracts, and pluggable I/O adapters.

All canonical tensors inside gem_val use C-order (row-major) layout:
  - 3D LAM fields:      (nk, nj, ni)
  - 3D Yin-Yang fields: (2, nk, nj, ni)  [axis 0: 0=Yin, 1=Yang]
  - 2D LAM fields:      (nj, ni)
  - 2D Yin-Yang fields: (2, nj, ni)
  - 1D vertical arrays: (nk,) or (nk+1,)

Fortran column-major (i, j, k) arrays map to C-order (k, j, i) with zero copy
when read in reverse axis order.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Mapping, Optional, Protocol, runtime_checkable

import numpy as np


class StageName(str, Enum):
    GRID = "GRID"
    RHS = "RHS"
    ADZ = "ADZ"
    PRE = "PRE"
    NLI = "NLI"
    SOL = "SOL"
    BAC = "BAC"
    HZD = "HZD"
    YYG = "YYG"
    PSADJ = "PSADJ"
    TRACERS = "TRACERS"
    PHY_BUS = "PHY_BUS"
    MACH_BUS = "MACH_BUS"
    CANONICAL = "CANONICAL"


class Staggering(str, Enum):
    MASS_M = "M"      # Momentum vertical, Mass (Q) horizontal
    THERMO_T = "T"    # Thermodynamic vertical, Mass (Q) horizontal
    U_GRID = "U"      # Momentum vertical, U staggered horizontal
    V_GRID = "V"      # Momentum vertical, V staggered horizontal
    SURFACE = "S"     # 2D surface field at Mass (Q) horizontal
    VERTICAL_1D = "Z" # 1D vertical coordinate/weight array
    SOLVER = "SOL"    # Interior Helmholtz solver domain (float64)


@dataclass(frozen=True)
class TensorSpec:
    name: str
    shape: tuple[int, ...]
    dtype: str
    staggering: str = Staggering.MASS_M.value
    units: str = ""
    sha256: str = ""
    filename: str = ""


@dataclass(frozen=True)
class FixtureManifest:
    """Metadata and integrity checksums for a golden or candidate snapshot."""

    schema_version: str = "1.0.0"
    gem_commit: str = "ea21c260"
    kernel: str = "DYNAMICS_FISL_P"  # DYNAMICS_FISL_P | DYNAMICS_FISL_H
    hydrostatic: bool = False
    is_yinyang: bool = False
    ni: int = 0
    nj: int = 0
    nk: int = 0
    halox: int = 0
    haloy: int = 0
    dt: float = 0.0
    step: int = 0
    stage: str = StageName.RHS.value
    backend: str = "fortran-gem-5.2"
    precision_mode: str = "mixed-f32-f64"
    tensors: dict[str, TensorSpec] = field(default_factory=dict)
    extra: dict[str, Any] = field(default_factory=dict)

    def to_json(self) -> str:
        raw = asdict(self)
        return json.dumps(raw, indent=2, sort_keys=True)

    @classmethod
    def from_json(cls, text: str) -> "FixtureManifest":
        raw = json.loads(text)
        tensors = {
            k: TensorSpec(
                name=v["name"],
                shape=tuple(v["shape"]),
                dtype=v["dtype"],
                staggering=v.get("staggering", Staggering.MASS_M.value),
                units=v.get("units", ""),
                sha256=v.get("sha256", ""),
                filename=v.get("filename", ""),
            )
            for k, v in raw.get("tensors", {}).items()
        }
        raw["tensors"] = tensors
        return cls(**raw)


@dataclass
class FixtureBundle:
    manifest: FixtureManifest
    arrays: dict[str, np.ndarray]

    def verify_integrity(self) -> list[str]:
        """Verify shapes, dtypes, finiteness, and SHA256 checksums."""
        errors: list[str] = []
        for name, spec in self.manifest.tensors.items():
            if name not in self.arrays:
                errors.append(f"Missing tensor '{name}' declared in manifest.")
                continue
            arr = self.arrays[name]
            if tuple(arr.shape) != tuple(spec.shape):
                errors.append(
                    f"Tensor '{name}' shape mismatch: got {arr.shape}, expected {spec.shape}."
                )
            if str(arr.dtype) != spec.dtype:
                errors.append(
                    f"Tensor '{name}' dtype mismatch: got {arr.dtype}, expected {spec.dtype}."
                )
            if not np.all(np.isfinite(arr)):
                n_bad = int(np.size(arr) - np.sum(np.isfinite(arr)))
                errors.append(f"Tensor '{name}' contains {n_bad} NaN/Inf values.")
            if spec.sha256:
                actual = compute_array_sha256(arr)
                if actual != spec.sha256:
                    errors.append(
                        f"Tensor '{name}' SHA256 mismatch: got {actual[:12]}..., "
                        f"expected {spec.sha256[:12]}..."
                    )
        return errors


@dataclass(frozen=True)
class TensorContract:
    """Validates that a tensor matches expected rank, staggering, and dtype rules."""

    name: str
    expected_ndim: int
    staggering: Staggering
    allowed_dtypes: tuple[str, ...] = ("float32", "float64")
    require_finite: bool = True

    def validate(self, arr: np.ndarray) -> list[str]:
        issues: list[str] = []
        if arr.ndim != self.expected_ndim:
            issues.append(
                f"{self.name}: expected ndim={self.expected_ndim}, got {arr.ndim} (shape={arr.shape})"
            )
        if str(arr.dtype) not in self.allowed_dtypes:
            issues.append(
                f"{self.name}: dtype {arr.dtype} not in allowed {self.allowed_dtypes}"
            )
        if self.require_finite and not np.all(np.isfinite(arr)):
            issues.append(f"{self.name}: contains NaN or Inf")
        return issues


def compute_array_sha256(arr: np.ndarray) -> str:
    """Deterministic SHA256 over C-contiguous little-endian bytes of an array."""
    c_arr = np.ascontiguousarray(arr)
    if c_arr.dtype.byteorder == ">":
        c_arr = c_arr.byteswap().view(c_arr.dtype.newbyteorder("<"))
    return hashlib.sha256(c_arr.tobytes()).hexdigest()


@runtime_checkable
class IOAdapter(Protocol):
    """Pluggable storage backend (NPZ/raw binary today, boreal-io FST/Xarray tomorrow)."""

    def save(self, directory: Path, bundle: FixtureBundle) -> Path: ...
    def load(self, directory: Path) -> FixtureBundle: ...


class NpzAdapter:
    """Zero-dependency NumPy .npz + manifest.json adapter."""

    MANIFEST_NAME = "manifest.json"
    DATA_NAME = "tensors.npz"

    def save(self, directory: Path, bundle: FixtureBundle) -> Path:
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        updated_specs: dict[str, TensorSpec] = {}
        clean_arrays: dict[str, np.ndarray] = {}
        for name, arr in bundle.arrays.items():
            c_arr = np.ascontiguousarray(arr)
            clean_arrays[name] = c_arr
            prev = bundle.manifest.tensors.get(name)
            updated_specs[name] = TensorSpec(
                name=name,
                shape=tuple(int(s) for s in c_arr.shape),
                dtype=str(c_arr.dtype),
                staggering=prev.staggering if prev else Staggering.MASS_M.value,
                units=prev.units if prev else "",
                sha256=compute_array_sha256(c_arr),
                filename=self.DATA_NAME,
            )
        manifest_dict = asdict(bundle.manifest)
        manifest_dict["tensors"] = {k: asdict(v) for k, v in updated_specs.items()}
        manifest_path = directory / self.MANIFEST_NAME
        manifest_path.write_text(
            json.dumps(manifest_dict, indent=2, sort_keys=True), encoding="utf-8"
        )
        np.savez(directory / self.DATA_NAME, **clean_arrays)
        return manifest_path

    def load(self, directory: Path) -> FixtureBundle:
        directory = Path(directory)
        manifest = FixtureManifest.from_json(
            (directory / self.MANIFEST_NAME).read_text(encoding="utf-8")
        )
        with np.load(directory / self.DATA_NAME, allow_pickle=False) as data:
            arrays = {k: np.array(data[k], copy=True) for k in data.files}
        return FixtureBundle(manifest=manifest, arrays=arrays)


class RawFortranBinaryAdapter:
    """Reads raw IEEE-754 little-endian binary files dumped by gem_val_dump.F90.

    Fortran writes column-major (ni, nj, nk) as contiguous bytes; reshaping directly
    to C-order (nk, nj, ni) performs a zero-copy axis reversal matching gem_val's
    canonical layout.
    """

    MANIFEST_NAME = "manifest.json"

    def save(self, directory: Path, bundle: FixtureBundle) -> Path:
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        updated_specs: dict[str, TensorSpec] = {}
        for name, arr in bundle.arrays.items():
            c_arr = np.ascontiguousarray(arr)
            fname = f"{name}.bin"
            c_arr.tofile(directory / fname)
            prev = bundle.manifest.tensors.get(name)
            updated_specs[name] = TensorSpec(
                name=name,
                shape=tuple(int(s) for s in c_arr.shape),
                dtype=str(c_arr.dtype),
                staggering=prev.staggering if prev else Staggering.MASS_M.value,
                units=prev.units if prev else "",
                sha256=compute_array_sha256(c_arr),
                filename=fname,
            )
        manifest_dict = asdict(bundle.manifest)
        manifest_dict["tensors"] = {k: asdict(v) for k, v in updated_specs.items()}
        manifest_path = directory / self.MANIFEST_NAME
        manifest_path.write_text(
            json.dumps(manifest_dict, indent=2, sort_keys=True), encoding="utf-8"
        )
        return manifest_path

    def load(self, directory: Path) -> FixtureBundle:
        directory = Path(directory)
        manifest = FixtureManifest.from_json(
            (directory / self.MANIFEST_NAME).read_text(encoding="utf-8")
        )
        arrays: dict[str, np.ndarray] = {}
        for name, spec in manifest.tensors.items():
            fpath = directory / (spec.filename or f"{name}.bin")
            dtype = np.dtype(spec.dtype).newbyteorder("<")
            arr = np.fromfile(fpath, dtype=dtype).reshape(spec.shape)
            arrays[name] = arr
        return FixtureBundle(manifest=manifest, arrays=arrays)


class BorealIOAdapter:
    """Zero-copy FST <-> xarray.Dataset adapter powered by ECCC-MSC `boreal-io`.

    Uses `boreal.io.open_fst(path, vars=..., chunks=False)` which returns
    `list[xarray.Dataset]` (one Dataset per grid in the FST file).
    """

    def __init__(
        self,
        vars_to_load: Optional[list[str]] = None,
        grid_index: int = 0,
        stage: str = StageName.CANONICAL.value,
        backend: str = "boreal-io-fst",
    ) -> None:
        self.vars_to_load = vars_to_load
        self.grid_index = grid_index
        self.stage = stage
        self.backend = backend

    def save(self, directory: Path, bundle: FixtureBundle) -> Path:
        raise NotImplementedError(
            "BorealIOAdapter.save for FST export is not yet wired; use NpzAdapter "
            "or boreal.io.write directly for FST output."
        )

    def load(self, directory: Path) -> FixtureBundle:
        """Load an FST file (or directory containing a single .fst/.std) via boreal.io."""
        try:
            from boreal.io import open_fst  # type: ignore[import-not-found]
        except ImportError as exc:
            raise ImportError(
                "BorealIOAdapter requires `boreal-io` (`from boreal.io import open_fst`). "
                "Enable the `ecosystem` feature in validation/pixi.toml or use NpzAdapter / "
                "RawFortranBinaryAdapter."
            ) from exc

        path = Path(directory)
        fst_path = path
        if path.is_dir():
            candidates = sorted(
                list(path.glob("*.fst")) + list(path.glob("*.fstd")) + list(path.glob("*.std"))
            )
            if not candidates:
                raise FileNotFoundError(f"No .fst/.fstd/.std files found in {path}")
            fst_path = candidates[0]

        datasets = open_fst(str(fst_path), vars=self.vars_to_load, chunks=False)
        if not datasets:
            raise ValueError(f"boreal.io.open_fst returned no datasets for {fst_path}")
        ds = datasets[self.grid_index]

        arrays: dict[str, np.ndarray] = {}
        specs: dict[str, TensorSpec] = {}
        ni = nj = nk = 0
        for vname, da in ds.data_vars.items():
            arr = np.ascontiguousarray(da.values)
            arrays[str(vname)] = arr
            specs[str(vname)] = TensorSpec(
                name=str(vname),
                shape=tuple(int(s) for s in arr.shape),
                dtype=str(arr.dtype),
                staggering=Staggering.MASS_M.value,
                units=str(da.attrs.get("units", "")),
                sha256=compute_array_sha256(arr),
                filename=fst_path.name,
            )
            if arr.ndim == 3:
                nk, nj, ni = arr.shape
            elif arr.ndim == 2 and nj == 0:
                nj, ni = arr.shape

        manifest = FixtureManifest(
            ni=int(ni),
            nj=int(nj),
            nk=int(nk),
            stage=self.stage,
            backend=self.backend,
            tensors=specs,
            extra={"source_fst": str(fst_path), "grid_index": self.grid_index},
        )
        return FixtureBundle(manifest=manifest, arrays=arrays)


def auto_load_fixture(directory: Path | str) -> FixtureBundle:
    """Automatically detect NPZ vs raw Fortran binary fixture directory."""
    d = Path(directory)
    if (d / NpzAdapter.DATA_NAME).exists():
        return NpzAdapter().load(d)
    return RawFortranBinaryAdapter().load(d)
